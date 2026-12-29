//! Two-tier zero-allocation structural planner cache ([`StageCacheResolver`]).
//!
//! Resolves a [`Composable`] problem + [`Hardware`] + [`ScopeSettings`] + [`WorkspacePolicy`] +
//! optional [`SinkContract`] into a shared [`PreparedLaunch`] handle without heap allocation on
//! cache hit.

use core::cell::RefCell;
use std::sync::{Arc, RwLock};

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::sink::SinkContract;

use crate::digest::DigestHasher;
use crate::launch::prepared::PreparedLaunch;
use crate::plan::ExecutionPlan;
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::WorkspacePolicy;
use crate::problem::{Composable, CompositionRecorder};
use crate::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings, ScopeSettings,
    UnitCompositionSettings,
};

const L1_SLOTS: usize = 64;
const L2_SHARDS: usize = 16;
const L2_BUCKETS_PER_SHARD: usize = 16;
const L2_WAYS: usize = 4;

const UNEXPECTED_STAGE_COUNT: &str =
    "cached single-stage preparation requires a composition that plans to one stage";

#[derive(Clone, Copy)]
struct CacheLookupKey<'a> {
    digest: u128,
    word_count: u32,
    hw: &'a Hardware,
    settings: &'a ScopeSettings,
    workspace: WorkspacePolicy,
    contract: Option<&'a SinkContract>,
    include_estimate: bool,
}

#[derive(Clone)]
struct CacheEntry {
    digest: u128,
    word_count: u32,
    hw: Hardware,
    settings: ScopeSettings,
    workspace: WorkspacePolicy,
    contract: Option<SinkContract>,
    include_estimate: bool,
    result: Result<PreparedLaunch, Decline>,
}

impl CacheEntry {
    #[inline(always)]
    fn matches(&self, key: &CacheLookupKey<'_>) -> bool {
        self.digest == key.digest
            && self.word_count == key.word_count
            && Arc::ptr_eq(&self.hw.properties, &key.hw.properties)
            && self.hw.accumulator_as_a == key.hw.accumulator_as_a
            && self.include_estimate == key.include_estimate
            && (Arc::ptr_eq(&self.hw.target, &key.hw.target) || *self.hw.target == *key.hw.target)
            && self.settings == *key.settings
            && self.workspace == key.workspace
            && self.contract.as_ref() == key.contract
    }
}

struct L2Bucket {
    ways: [Option<CacheEntry>; L2_WAYS],
    next_victim: usize,
}

impl L2Bucket {
    const fn new() -> Self {
        Self {
            ways: [const { None }; L2_WAYS],
            next_victim: 0,
        }
    }

    fn lookup(&self, key: &CacheLookupKey<'_>) -> Option<CacheEntry> {
        self.ways
            .iter()
            .flatten()
            .find(|entry| entry.matches(key))
            .cloned()
    }

    fn insert(&mut self, entry: CacheEntry) {
        if let Some(slot) = self.ways.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(entry);
            return;
        }
        let victim = self.next_victim;
        self.next_victim = (victim + 1) & (L2_WAYS - 1);
        self.ways[victim] = Some(entry);
    }
}

type L1Slots = [Option<CacheEntry>; L1_SLOTS];
type L2ShardBuckets = [L2Bucket; L2_BUCKETS_PER_SHARD];

thread_local! {
    static L1: RefCell<L1Slots> = const { RefCell::new([const { None }; L1_SLOTS]) };
}

static L2: [RwLock<L2ShardBuckets>; L2_SHARDS] =
    [const { RwLock::new([const { L2Bucket::new() }; L2_BUCKETS_PER_SHARD]) }; L2_SHARDS];

/// Resolves a [`Composable`] problem through the two-tier structural cache into a shared
/// [`PreparedLaunch`].
#[derive(Debug, Default, Clone, Copy)]
pub struct StageCacheResolver {}

impl StageCacheResolver {
    /// Creates a stage cache resolver.
    #[inline(always)]
    pub const fn new() -> Self {
        Self {}
    }

    /// Resolves `problem` on `hw` under `settings`, `workspace`, `contract`, and
    /// `include_estimate`.
    ///
    /// On a cache hit, this executes zero heap allocations and returns a cheap [`Arc`]-shared
    /// [`PreparedLaunch`] handle. On a miss, `problem` is materialized through
    /// [`Composable::describe`], validated, rewritten, fused, and prepared by the owning scope
    /// routine.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when description, planning, or scope-routine preparation declines.
    #[inline]
    pub fn resolve<P: Composable + ?Sized>(
        &self,
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedLaunch, Decline> {
        let mut recorder = CompositionRecorder::new_encoder();
        problem.describe(&mut recorder);
        let encoded = recorder.finish_encoded();
        if let Some(decline) = encoded.early_decline {
            return Err(decline);
        }
        if encoded.uncacheable {
            return prepare_uncached(hw, problem, settings, workspace, contract, include_estimate);
        }

        let mut hasher = DigestHasher::from_state(encoded.state_lo, encoded.state_hi);
        let digest = finish_cache_digest(
            &mut hasher,
            encoded.word_count,
            hw,
            settings,
            workspace,
            contract,
            include_estimate,
        );
        let l1_index = (digest as usize) & (L1_SLOTS - 1);
        let key = CacheLookupKey {
            digest,
            word_count: encoded.word_count,
            hw,
            settings,
            workspace,
            contract,
            include_estimate,
        };

        if let Some(hit) = L1.with(|cell| {
            let slots = cell.borrow();
            slots[l1_index]
                .as_ref()
                .filter(|entry| entry.matches(&key))
                .map(|entry| entry.result.clone())
        }) {
            return hit;
        }

        resolve_l1_miss(l1_index, &key, problem)
    }
}

#[cold]
#[inline(never)]
fn resolve_l1_miss<P: Composable + ?Sized>(
    l1_index: usize,
    key: &CacheLookupKey<'_>,
    problem: &P,
) -> Result<PreparedLaunch, Decline> {
    let shard_index = ((key.digest >> 6) as usize) & (L2_SHARDS - 1);
    let bucket_index = ((key.digest >> 10) as usize) & (L2_BUCKETS_PER_SHARD - 1);
    if let Ok(guard) = L2[shard_index].read()
        && let Some(entry) = guard[bucket_index].lookup(key)
    {
        let result = entry.result.clone();
        L1.with(|cell| cell.borrow_mut()[l1_index] = Some(entry));
        return result;
    }

    let result = prepare_uncached(
        key.hw,
        problem,
        key.settings,
        key.workspace,
        key.contract,
        key.include_estimate,
    );
    let entry = CacheEntry {
        digest: key.digest,
        word_count: key.word_count,
        hw: key.hw.clone(),
        settings: *key.settings,
        workspace: key.workspace,
        contract: key.contract.copied(),
        include_estimate: key.include_estimate,
        result: result.clone(),
    };
    if let Ok(mut guard) = L2[shard_index].write() {
        guard[bucket_index].insert(entry.clone());
    }
    L1.with(|cell| cell.borrow_mut()[l1_index] = Some(entry));
    result
}

#[inline(always)]
fn finish_cache_digest(
    hasher: &mut DigestHasher,
    word_count: u32,
    hw: &Hardware,
    settings: &ScopeSettings,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> u128 {
    let hw_flags = (Arc::as_ptr(&hw.properties) as usize as u64)
        ^ (u64::from(word_count) << 32)
        ^ (u64::from(hw.accumulator_as_a) << 62)
        ^ (u64::from(include_estimate) << 63);
    hasher.hash_u64(hw_flags);
    let target_flags = u64::from(hw.target.mma.const_plane_lane_count)
        ^ ((hw.target.mma.register_size_bits as u64) << 32);
    hasher.hash_u64(target_flags);
    match settings {
        ScopeSettings::Unit(u) => hash_unit_settings(hasher, u),
        ScopeSettings::Plane(p) => hash_plane_settings(hasher, p),
        ScopeSettings::Cube(c) => hash_cube_settings(hasher, c),
        ScopeSettings::Hypercube(h) => hash_hypercube_settings(hasher, h),
    }
    hash_workspace(hasher, workspace);
    if let Some(contract) = contract {
        hasher.hash_value(contract);
    }
    hasher.finish_u128()
}

#[inline(always)]
fn hash_unit_settings(hasher: &mut DigestHasher, u: &UnitCompositionSettings) {
    let form_code = u.transcendental_form.map_or(0u64, |f| (f as u64) + 1);
    let has_contract = u64::from(u.contract.is_some());
    let has_dual_contract = u64::from(u.dual_contract.is_some());
    let has_dual_grad = u64::from(u.dual_contract_grad.is_some());
    hasher.hash_u64(
        1 | (form_code << 4)
            | (has_contract << 7)
            | (has_dual_contract << 8)
            | (has_dual_grad << 9)
            | (u64::from(u.units_per_cube_count) << 16),
    );
    if let Some(draws) = u.draws_per_unit_count {
        hasher.hash_u64(draws.get() as u64);
    }
    if let Some(contract) = &u.contract {
        hasher.hash_value(contract);
    }
    if let Some(dual_contract) = &u.dual_contract {
        hasher.hash_value(dual_contract);
    }
    if let Some(dual_grad) = &u.dual_contract_grad {
        hasher.hash_value(dual_grad);
    }
}

#[inline(always)]
fn hash_plane_settings(hasher: &mut DigestHasher, p: &PlaneCompositionSettings) {
    let form_code = p.transcendental_form.map_or(0u64, |f| (f as u64) + 1);
    let has_stage = u64::from(p.stage.is_some());
    hasher.hash_u64(
        2 | (form_code << 4) | (has_stage << 8) | (u64::from(p.planes_per_cube_count) << 16),
    );
    if let Some(steps) = p.steps_per_plane_count {
        hasher.hash_u64(steps.get() as u64);
    }
    if let Some(stage) = &p.stage {
        hasher.hash_value(stage);
    }
}

#[inline(always)]
fn hash_hypercube_settings(hasher: &mut DigestHasher, h: &HypercubeCompositionSettings) {
    hasher.hash_u64(
        4 | ((h.reduce_mode as u64) << 4)
            | ((h.top_k_method as u64) << 6)
            | ((h.top_k_order as u64) << 8)
            | ((h.top_k_nan_order as u64) << 9)
            | (u64::from(h.contract.is_some()) << 10)
            | (u64::from(h.dual_contract.is_some()) << 11)
            | (u64::from(h.dual_contract_grad.is_some()) << 12)
            | (u64::from(h.planes_per_cube_count) << 16),
    );
    hasher.hash_u64(h.unit_line_count as u64);
    if let Some(contract) = &h.contract {
        hasher.hash_value(contract);
    }
    if let Some(dual_contract) = &h.dual_contract {
        hasher.hash_value(dual_contract);
    }
    if let Some(dual_grad) = &h.dual_contract_grad {
        hasher.hash_value(dual_grad);
    }
}

#[inline(always)]
fn hash_pair(hasher: &mut DigestHasher, first: u64, second: u64) {
    hasher.hash_u64(first);
    hasher.hash_u64(second);
}

#[inline(always)]
fn hash_cube_settings(hasher: &mut DigestHasher, c: &CubeCompositionSettings) {
    hasher.hash_u64(
        3 | ((c.row_reduce as u64) << 4)
            | ((c.top_k_method as u64) << 6)
            | (u64::from(c.stage_input) << 8)
            | (u64::from(c.contract.is_some()) << 9)
            | (u64::from(c.channel_block_count.is_some()) << 10)
            | ((c.top_k_order as u64) << 11)
            | ((c.top_k_nan_order as u64) << 12)
            | (u64::from(c.tiled_contract.is_some()) << 13)
            | (u64::from(c.dual_contract.is_some()) << 14)
            | (u64::from(c.dual_contract_grad.is_some()) << 15)
            | (u64::from(c.planes_per_cube_count) << 16),
    );
    let lo = c.units_per_group_count.map_or(0, |n| n.get() as u64)
        | (c.lines_per_unit_count.map_or(0, |n| n.get() as u64) << 32);
    let hi = c.rows_per_plane_count.map_or(0, |n| (n as u64) + 1)
        | (c.cols_per_unit_count.map_or(0, |n| (n as u64) + 1) << 32);
    if (lo | hi) != 0 {
        hash_pair(hasher, lo, hi);
    }
    if let Some(channel_block) = c.channel_block_count {
        hasher.hash_u64(channel_block as u64);
    }
    if let Some(contract) = &c.contract {
        hasher.hash_value(contract);
    }
    if let Some(tiled_contract) = &c.tiled_contract {
        hasher.hash_value(tiled_contract);
    }
    if let Some(dual_contract) = &c.dual_contract {
        hasher.hash_value(dual_contract);
    }
    if let Some(dual_grad) = &c.dual_contract_grad {
        hasher.hash_value(dual_grad);
    }
}

#[inline(always)]
fn hash_workspace(hasher: &mut DigestHasher, workspace: WorkspacePolicy) {
    match workspace {
        WorkspacePolicy::Absent => hasher.hash_u64(0),
        WorkspacePolicy::Unbounded => hasher.hash_u64(1),
        WorkspacePolicy::Bounded(b) => {
            for word in [
                2,
                b.value_count as u64,
                b.index_count as u64,
                b.arrival_count as u64,
                b.partials_start_bytes,
                b.partial_indices_start_bytes,
                b.arrivals_start_bytes,
            ] {
                hasher.hash_u64(word);
            }
        }
    }
}

fn prepare_uncached<P: Composable + ?Sized>(
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedLaunch, Decline> {
    let mut recorder = CompositionRecorder::new_materializer();
    problem.describe(&mut recorder);
    let (composition, bindings) = recorder.into_materialized()?;
    let plan = ExecutionPlan::plan(hw, composition, &bindings)?;
    let [stage] = plan.stages() else {
        return Err(Decline::Unserved {
            why: UNEXPECTED_STAGE_COUNT,
        });
    };
    let prepared =
        PreparedStage::prepare(hw, stage, settings, workspace, contract, include_estimate)?;
    Ok(PreparedLaunch::from_stage(prepared))
}

#[cfg(test)]
mod tests {
    use super::StageCacheResolver;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{Composable, CompositionRecorder, MapOp};
    use crate::settings::{CubeCompositionSettings, PlaneCompositionSettings, ScopeSettings};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid};
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::{Hardware, devices};
    use std::sync::Arc;

    const R: Dimension = Dimension(0);
    const D: Dimension = Dimension(1);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    struct RmsFixture {
        rows: usize,
        dim: usize,
    }

    impl Composable for RmsFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[(R, self.rows), (D, self.dim)]);
            let x = recorder.input(&[R, D]);
            let w = recorder.input(&[D]);
            let eps = recorder.scalar();
            let sq = recorder.map(MapOp::Mul, &[x, x]);
            let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
            let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
            let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
            let norm = recorder.map(MapOp::Mul, &[x, rsqrt]);
            let out = recorder.map(MapOp::Mul, &[norm, w]);
            recorder.output(out).dynamic(&[R]);
            recorder.bind(OperandBindingSpec::plain(x, F16));
            recorder.bind(OperandBindingSpec::plain(w, F16));
            recorder.bind(OperandBindingSpec::plain(out, F16));
        }
    }

    #[test]
    fn cache_reuses_same_prepared_launch_and_invalidates_on_hardware_mutation() {
        let resolver = StageCacheResolver::new();
        let problem = RmsFixture { rows: 8, dim: 256 };
        let settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);

        let hw = devices::h100();
        let first = resolver
            .resolve(
                &hw,
                &problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("h100 prepares plane row reduce");
        let second = resolver
            .resolve(
                &hw,
                &problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("second lookup hits cache");
        assert!(first.ptr_eq(&second));

        // Mutating a cloned Hardware via Arc::make_mut allocates a fresh DeviceProperties pointer
        // because the cache retains a strong Arc to the original properties.
        let mut mutated = hw.clone();
        devices::features(&mut mutated).plane.clear();
        let declined = resolver.resolve(
            &mutated,
            &problem,
            &settings,
            WorkspacePolicy::Absent,
            None,
            false,
        );
        assert!(
            declined.is_err(),
            "mutated hardware without plane ops must decline"
        );

        // Original unmutated hardware still hits.
        let third = resolver
            .resolve(
                &hw,
                &problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("original hardware remains valid");
        assert!(first.ptr_eq(&third));
    }

    #[test]
    fn cache_separates_include_estimate_flag_and_different_extents() {
        let resolver = StageCacheResolver::new();
        let hw = devices::h100();
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);

        let a = RmsFixture { rows: 4, dim: 256 };
        let b = RmsFixture { rows: 64, dim: 256 };
        let without_est = resolver
            .resolve(&hw, &a, &settings, WorkspacePolicy::Absent, None, false)
            .expect("prepares without estimate");
        let with_est = resolver
            .resolve(&hw, &a, &settings, WorkspacePolicy::Absent, None, true)
            .expect("prepares with estimate");
        assert!(without_est.estimate().is_none());
        assert!(with_est.estimate().is_some());

        let launch_b = resolver
            .resolve(&hw, &b, &settings, WorkspacePolicy::Absent, None, false)
            .expect("prepares b");
        assert!(!without_est.ptr_eq(&launch_b));
        assert_eq!(without_est.blueprint(), launch_b.blueprint());
        assert_ne!(without_est.grid().cubes(), launch_b.grid().cubes());
    }

    #[test]
    fn cache_does_not_collide_nvfp4_with_row_factored_nvfp4() {
        use cubecl::ir::UIntKind;
        use cubecl::quant::scheme::{BlockScale, BlockSize, QuantScheme, ScaleDtype};

        struct QuantRmsFixture {
            scheme: QuantScheme,
        }
        impl Composable for QuantRmsFixture {
            fn describe(&self, recorder: &mut CompositionRecorder) {
                recorder.dims(&[(R, 8), (D, 256)]);
                let x = recorder.input(&[R, D]);
                let w = recorder.input(&[D]);
                let eps = recorder.scalar();
                let sq = recorder.map(MapOp::Mul, &[x, x]);
                let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
                let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
                let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
                let norm = recorder.map(MapOp::Mul, &[x, rsqrt]);
                let out = recorder.map(MapOp::Mul, &[norm, w]);
                recorder.output(out).dynamic(&[R]);
                recorder.bind(OperandBindingSpec::plain(x, F16));
                recorder.bind(OperandBindingSpec::plain(w, F16));
                recorder.bind(OperandBindingSpec::stored(
                    out,
                    ElemType::UInt(UIntKind::U32),
                    self.scheme,
                ));
            }
        }

        let resolver = StageCacheResolver::new();
        let hw = devices::h100();
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let nvfp4 = QuantRmsFixture {
            scheme: QuantScheme::nvfp4(),
        };
        let nvfp4_row = QuantRmsFixture {
            scheme: QuantScheme::nvfp4().with_levels([
                BlockScale::per_block([16], ScaleDtype::UE4M3),
                BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
            ]),
        };

        assert!(
            resolver
                .resolve(&hw, &nvfp4, &settings, WorkspacePolicy::Absent, None, false)
                .is_ok(),
            "nvfp4 prepares on h100"
        );
        assert!(
            resolver
                .resolve(
                    &hw,
                    &nvfp4_row,
                    &settings,
                    WorkspacePolicy::Absent,
                    None,
                    false
                )
                .is_err(),
            "row-factored nvfp4 must decline rather than hitting nvfp4's cache entry"
        );
    }

    #[test]
    fn cache_hits_across_fresh_target_arcs_with_equal_target_properties() {
        let resolver = StageCacheResolver::new();
        let hw_a = devices::h100();
        let hw_b = Hardware::new(Arc::clone(&hw_a.properties), &hw_a.target);
        assert!(!Arc::ptr_eq(&hw_a.target, &hw_b.target));

        let problem = RmsFixture { rows: 8, dim: 256 };
        let settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        let first = resolver
            .resolve(
                &hw_a,
                &problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("prepares on hw_a");
        let second = resolver
            .resolve(
                &hw_b,
                &problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("hits cache on hw_b despite fresh target Arc");
        assert!(first.ptr_eq(&second));
    }

    #[test]
    fn cache_digest_distinguishes_all_extended_scope_settings_fields() {
        use super::finish_cache_digest;
        use crate::digest::DigestHasher;
        use crate::settings::{
            CubeContractSettings, CubeFillEngineKind, CubeShuffleStoreKind,
            CubeTiledContractSettings, CubeTiledStoreKind, CubeTopKMethod,
            CubeUnitsContractSettings, CubeWindowedContractSettings, HypercubeCompositionSettings,
            HypercubeTiledContractSettings, PlaneContractSettings, PlaneShuffleContractSettings,
            PlaneStageSettings, PlaneTileCastSettings, UnitCompositionSettings,
            UnitContractSettings,
        };
        use core::num::NonZeroUsize;
        use cubecl::tile::space::CubeOrder;
        use cubek_microkernel::map::TranscendentalForm;
        use cubek_microkernel::matmul::cube::{
            CubeShuffleMatmulMicrokernelSettings, CubeStagedMatmulMicrokernelSettings,
            MatmulPlaneLayout, MatmulUnitLayout,
        };
        use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
        use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernelSettings;
        use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;

        let hw = devices::h100();
        let digest_of = |settings: &ScopeSettings| {
            let mut hasher = DigestHasher::new();
            finish_cache_digest(
                &mut hasher,
                1,
                &hw,
                settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
        };

        // Unit settings: draws_per_unit_count & transcendental_form
        let u0 = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);
        let u1 = ScopeSettings::Unit(UnitCompositionSettings {
            draws_per_unit_count: NonZeroUsize::new(4),
            ..UnitCompositionSettings::DEFAULT
        });
        let u2 = ScopeSettings::Unit(UnitCompositionSettings {
            transcendental_form: Some(TranscendentalForm::Polynomial),
            ..UnitCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&u0), digest_of(&u1));
        assert_ne!(digest_of(&u0), digest_of(&u2));

        // Plane settings: steps_per_plane_count, transcendental_form, contract
        let p0 = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        let p1 = ScopeSettings::Plane(PlaneCompositionSettings {
            steps_per_plane_count: NonZeroUsize::new(8),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p2 = ScopeSettings::Plane(PlaneCompositionSettings {
            transcendental_form: Some(TranscendentalForm::Polynomial),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p3 = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::Contract(PlaneContractSettings {
                one_cell_block: false,
                planes: MatmulPlaneLayout::new(2, 2),
                blocks_per_plane_count: NonZeroUsize::new(4).unwrap(),
                cube_order: CubeOrder::RowMajor,
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&p0), digest_of(&p1));
        assert_ne!(digest_of(&p0), digest_of(&p2));
        assert_ne!(digest_of(&p0), digest_of(&p3));

        // Cube settings: stage_input, top_k_method, contract
        let c0 = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let c1 = ScopeSettings::Cube(CubeCompositionSettings {
            stage_input: true,
            ..CubeCompositionSettings::DEFAULT
        });
        let c2 = ScopeSettings::Cube(CubeCompositionSettings {
            top_k_method: CubeTopKMethod::Radix,
            ..CubeCompositionSettings::DEFAULT
        });
        let c3 = ScopeSettings::Cube(CubeCompositionSettings {
            contract: Some(CubeWindowedContractSettings::Staged(CubeContractSettings {
                microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
                instruction_row_count: NonZeroUsize::new(16).unwrap(),
                across_plane_count: NonZeroUsize::MIN,
                stage_step_count: NonZeroUsize::new(4).unwrap(),
                vector_width_one: false,
                flatten_spatial: false,
            })),
            ..CubeCompositionSettings::DEFAULT
        });
        let c4 = ScopeSettings::Cube(CubeCompositionSettings {
            channel_block_count: Some(4),
            ..CubeCompositionSettings::DEFAULT
        });
        let c5 = ScopeSettings::Cube(CubeCompositionSettings {
            top_k_order: cubek_std::algebra::TopKOrder::Index,
            ..CubeCompositionSettings::DEFAULT
        });
        let c6 = ScopeSettings::Cube(CubeCompositionSettings {
            top_k_nan_order: cubek_std::algebra::NanOrder::Lowest,
            ..CubeCompositionSettings::DEFAULT
        });
        let units_contract = |stage_step_count| {
            ScopeSettings::Cube(CubeCompositionSettings {
                contract: Some(CubeWindowedContractSettings::Units(
                    CubeUnitsContractSettings {
                        block: UnitRegistersMatmulMicrokernelSettings::DOUBLE_ROWS,
                        units: MatmulUnitLayout::new(8, 4),
                        planes: MatmulPlaneLayout::new(1, 2),
                        stage_step_count: NonZeroUsize::new(stage_step_count).unwrap(),
                    },
                )),
                ..CubeCompositionSettings::DEFAULT
            })
        };
        assert_ne!(digest_of(&c0), digest_of(&units_contract(4)));
        assert_ne!(digest_of(&c3), digest_of(&units_contract(4)));
        assert_ne!(digest_of(&units_contract(2)), digest_of(&units_contract(4)));
        assert_ne!(digest_of(&c0), digest_of(&c1));
        assert_ne!(digest_of(&c0), digest_of(&c2));
        assert_ne!(digest_of(&c0), digest_of(&c3));
        assert_ne!(digest_of(&c0), digest_of(&c4));
        assert_ne!(digest_of(&c0), digest_of(&c5));
        assert_ne!(digest_of(&c0), digest_of(&c6));

        // Hypercube settings: top_k_method, top_k_order, top_k_nan_order
        let h0 = ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT);
        let h1 = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            top_k_method: CubeTopKMethod::Radix,
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h2 = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            top_k_order: cubek_std::algebra::TopKOrder::Index,
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h3 = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            top_k_nan_order: cubek_std::algebra::NanOrder::Lowest,
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&h0), digest_of(&h1));
        assert_ne!(digest_of(&h0), digest_of(&h2));
        assert_ne!(digest_of(&h0), digest_of(&h3));

        // Unit tiled contraction settings: Registers vs WholeK and field variations.
        let u_reg_a = ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::Registers {
                microkernel: UnitRegistersMatmulMicrokernelSettings::DEFAULT,
                planes: MatmulPlaneLayout::new(4, 1),
                blocks_per_plane_count: NonZeroUsize::new(32).unwrap(),
                cube_order: CubeOrder::RowMajor,
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_reg_b = ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::Registers {
                microkernel: UnitRegistersMatmulMicrokernelSettings::DEFAULT,
                planes: MatmulPlaneLayout::new(4, 1),
                blocks_per_plane_count: NonZeroUsize::new(16).unwrap(),
                cube_order: CubeOrder::SwizzleRow(4),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_whole_a = ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::WholeK {
                block_col_count: NonZeroUsize::MIN,
                block_depth_count: NonZeroUsize::new(8).unwrap(),
                plane_count: NonZeroUsize::new(4).unwrap(),
                blocks_per_plane_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_whole_b = ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::WholeK {
                block_col_count: NonZeroUsize::MIN,
                block_depth_count: NonZeroUsize::new(4).unwrap(),
                plane_count: NonZeroUsize::new(4).unwrap(),
                blocks_per_plane_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&u0), digest_of(&u_reg_a));
        assert_ne!(digest_of(&u_reg_a), digest_of(&u_reg_b));
        assert_ne!(digest_of(&u_reg_a), digest_of(&u_whole_a));
        assert_ne!(digest_of(&u_whole_a), digest_of(&u_whole_b));

        // Plane shuffle contraction & plane tile cast settings.
        let p_shuf_a = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::ShuffleContract(
                PlaneShuffleContractSettings {
                    microkernel: PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
                    plane_count: NonZeroUsize::new(4).unwrap(),
                    planes_per_worker_count: None,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_shuf_b = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::ShuffleContract(
                PlaneShuffleContractSettings {
                    microkernel: PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
                    plane_count: NonZeroUsize::new(4).unwrap(),
                    planes_per_worker_count: NonZeroUsize::new(32),
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_cast_a = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::TileCast(PlaneTileCastSettings {
                microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
                plane_count: NonZeroUsize::new(4).unwrap(),
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_cast_b = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::TileCast(PlaneTileCastSettings {
                microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
                plane_count: NonZeroUsize::new(8).unwrap(),
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&p0), digest_of(&p_shuf_a));
        assert_ne!(digest_of(&p_shuf_a), digest_of(&p_shuf_b));
        assert_ne!(digest_of(&p0), digest_of(&p_cast_a));
        assert_ne!(digest_of(&p_cast_a), digest_of(&p_cast_b));
        assert_ne!(digest_of(&p_shuf_a), digest_of(&p_cast_a));

        // Cube tiled contraction settings: Staged, StagedWgmma, Shuffle, and every field.
        let c_staged_a = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
                fill_engine: CubeFillEngineKind::Auto,
                filling_planes_count: 0,
                store: CubeTiledStoreKind::Fragments,
                cube_order: CubeOrder::RowMajor,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_staged_tma = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
                fill_engine: CubeFillEngineKind::Tma,
                filling_planes_count: 1,
                store: CubeTiledStoreKind::Tma,
                cube_order: CubeOrder::RowMajor,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_staged_region = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
                fill_engine: CubeFillEngineKind::Auto,
                filling_planes_count: 1,
                store: CubeTiledStoreKind::Region,
                cube_order: CubeOrder::SwizzleRow(4),
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_wgmma = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::StagedWgmma {
                microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
                cube_order: CubeOrder::RowMajor,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_shuf_direct = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Shuffle {
                microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: None,
                store: CubeShuffleStoreKind::Direct,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_shuf_region = ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Shuffle {
                microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: NonZeroUsize::new(2),
                store: CubeShuffleStoreKind::Region,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&c0), digest_of(&c_staged_a));
        assert_ne!(digest_of(&c_staged_a), digest_of(&c_staged_tma));
        assert_ne!(digest_of(&c_staged_tma), digest_of(&c_staged_region));
        assert_ne!(digest_of(&c_staged_a), digest_of(&c_wgmma));
        assert_ne!(digest_of(&c_wgmma), digest_of(&c_shuf_direct));
        assert_ne!(digest_of(&c_shuf_direct), digest_of(&c_shuf_region));

        // Hypercube tiled contraction settings: Staged vs Shuffle and cubes_per_worker_count.
        let h_staged_a = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            contract: Some(HypercubeTiledContractSettings::Staged {
                microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
                cubes_per_worker_count: NonZeroUsize::new(4).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_staged_b = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            contract: Some(HypercubeTiledContractSettings::Staged {
                microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
                cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_shuf = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            contract: Some(HypercubeTiledContractSettings::Shuffle {
                microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&h0), digest_of(&h_staged_a));
        assert_ne!(digest_of(&h_staged_a), digest_of(&h_staged_b));
        assert_ne!(digest_of(&h_staged_b), digest_of(&h_shuf));

        // Dual-contract, dual-contract-grad, online-softmax-merge, row-dot, and copy-cast settings.
        use crate::settings::{
            CubeDualContractGradSettings, CubeDualContractSettings, DualContractRowOrder,
            HypercubeDualContractGradSettings, HypercubeDualContractSettings,
            OnlineSoftmaxMergeSettings, PlaneCopyCastSettings, PlaneDualContractGradSettings,
            RowDotSettings, UnitDualContractGradSettings, UnitDualContractSettings,
        };
        use cubecl::tile::stage::Pipelining;
        use cubek_microkernel::dual_contract::cube::{
            CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings,
        };
        use cubek_microkernel::dual_contract::hypercube::{
            HypercubeStagedDualContractMicrokernelSettings,
            HypercubeUnstagedDualContractMicrokernelSettings,
        };
        use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernelSettings;
        use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernelSettings;
        use cubek_microkernel::map::plane::PlaneCopyCastMicrokernelSettings;
        use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernelSettings;

        let u_dc_a = ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract: Some(UnitDualContractSettings {
                microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
                plane_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_dc_b = ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract: Some(UnitDualContractSettings {
                microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
                plane_count: NonZeroUsize::new(4).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_dg_row = ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract_grad: Some(UnitDualContractGradSettings::Row {
                microkernel: UnitRowGradMicrokernelSettings::DEFAULT,
                plane_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        let u_dg_col = ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract_grad: Some(UnitDualContractGradSettings::Col {
                microkernel: UnitColGradMicrokernelSettings::DEFAULT,
                plane_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..UnitCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&u0), digest_of(&u_dc_a));
        assert_ne!(digest_of(&u_dc_a), digest_of(&u_dc_b));
        assert_ne!(digest_of(&u0), digest_of(&u_dg_row));
        assert_ne!(digest_of(&u_dg_row), digest_of(&u_dg_col));

        let p_dg_row = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::DualContractGrad(
                PlaneDualContractGradSettings::Row {
                    microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                    plane_count: NonZeroUsize::new(2).unwrap(),
                    pipelining: Pipelining::SINGLE,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_dg_col = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::DualContractGrad(
                PlaneDualContractGradSettings::Col {
                    microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                    plane_count: NonZeroUsize::new(2).unwrap(),
                    pipelining: Pipelining::SINGLE,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_osm = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::OnlineSoftmaxMerge(
                OnlineSoftmaxMergeSettings::DEFAULT,
            )),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_dot = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::RowDot(RowDotSettings {
                microkernel: PlaneRowDotMicrokernelSettings::DEFAULT,
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_cc_a = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::CopyCast(PlaneCopyCastSettings {
                microkernel: PlaneCopyCastMicrokernelSettings::DEFAULT,
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        let p_cc_b = ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::CopyCast(PlaneCopyCastSettings {
                microkernel: PlaneCopyCastMicrokernelSettings {
                    row_count: NonZeroUsize::new(8).unwrap(),
                },
            })),
            ..PlaneCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&p0), digest_of(&p_dg_row));
        assert_ne!(digest_of(&p_dg_row), digest_of(&p_dg_col));
        assert_ne!(digest_of(&p0), digest_of(&p_osm));
        assert_ne!(digest_of(&p0), digest_of(&p_dot));
        assert_ne!(digest_of(&p0), digest_of(&p_cc_a));
        assert_ne!(digest_of(&p_cc_a), digest_of(&p_cc_b));

        let c_dc_staged_in = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_dc_staged_rev = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::LastFirst,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_dc_unstaged = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Unstaged {
                microkernel: CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_dg_row = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract_grad: Some(CubeDualContractGradSettings::Row {
                microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_dg_col_a = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
                heads_apart: false,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        let c_dg_col_b = ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
                heads_apart: true,
            }),
            ..CubeCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&c0), digest_of(&c_dc_staged_in));
        assert_ne!(digest_of(&c_dc_staged_in), digest_of(&c_dc_staged_rev));
        assert_ne!(digest_of(&c_dc_staged_in), digest_of(&c_dc_unstaged));
        assert_ne!(digest_of(&c0), digest_of(&c_dg_row));
        assert_ne!(digest_of(&c_dg_row), digest_of(&c_dg_col_a));
        assert_ne!(digest_of(&c_dg_col_a), digest_of(&c_dg_col_b));

        let h_dc_la = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_dc_part = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_dc_st_la = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_dc_stream = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::StreamStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: NonZeroUsize::MIN,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_dg_a = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract_grad: Some(HypercubeDualContractGradSettings {
                microkernel: HypercubeColGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
                heads_apart: false,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let h_dg_b = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract_grad: Some(HypercubeDualContractGradSettings {
                microkernel: HypercubeColGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
                heads_apart: true,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert_ne!(digest_of(&h0), digest_of(&h_dc_la));
        assert_ne!(digest_of(&h_dc_la), digest_of(&h_dc_part));
        assert_ne!(digest_of(&h_dc_la), digest_of(&h_dc_st_la));
        assert_ne!(digest_of(&h_dc_st_la), digest_of(&h_dc_stream));
        assert_ne!(digest_of(&h0), digest_of(&h_dg_a));
        assert_ne!(digest_of(&h_dg_a), digest_of(&h_dg_b));
    }
}
