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
use crate::settings::{CubeCompositionSettings, ScopeSettings};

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
        ScopeSettings::Unit(u) => hasher.hash_u64(1 | (u64::from(u.units_per_cube_count) << 8)),
        ScopeSettings::Plane(p) => hasher.hash_u64(2 | (u64::from(p.planes_per_cube_count) << 8)),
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
fn hash_hypercube_settings(
    hasher: &mut DigestHasher,
    h: &crate::settings::HypercubeCompositionSettings,
) {
    hasher.hash_u64(4 | ((h.reduce_mode as u64) << 4) | (u64::from(h.planes_per_cube_count) << 8));
    hasher.hash_u64(h.unit_line_count as u64);
}

#[inline(always)]
fn hash_pair(hasher: &mut DigestHasher, first: u64, second: u64) {
    hasher.hash_u64(first);
    hasher.hash_u64(second);
}

#[inline(always)]
fn hash_cube_settings(hasher: &mut DigestHasher, c: &CubeCompositionSettings) {
    hasher.hash_u64(3 | ((c.row_reduce as u64) << 4) | (u64::from(c.planes_per_cube_count) << 8));
    let lo = c.units_per_group_count.map_or(0, |n| n.get() as u64)
        | (c.lines_per_unit_count.map_or(0, |n| n.get() as u64) << 32);
    let hi = c.rows_per_plane_count.map_or(0, |n| (n as u64) + 1)
        | (c.cols_per_unit_count.map_or(0, |n| (n as u64) + 1) << 32);
    if (lo | hi) != 0 {
        hash_pair(hasher, lo, hi);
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
}
