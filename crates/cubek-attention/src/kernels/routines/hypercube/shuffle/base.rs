use crate::kernels::{
    AttentionBinding, AttentionBlueprint, AttentionCacheBinding, AttentionPartitioning,
    AttentionRoutineProblem, AttentionSlotsShape, AttentionTensors, AttentionWorkspaceView,
    HYPERCUBE_ONE_CUBE, HypercubeMerge, HypercubeShuffleMerge, PACKED_QUERIES_UNREAD, QueryLayout,
    QueryOrder, ScoreTablesLaunch,
};
use core::marker::PhantomData;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{CubeCount, CubeDim, TensorArg};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_microkernel::attention::cube::CubeUnstagedAttentionMicrokernelSettings;
use cubek_microkernel::attention::hypercube::{
    HypercubeUnstagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::plane::PlaneShuffleAttentionMicrokernelSettings;
use cubek_microkernel::attention::{AttentionOperand, AttentionVisibility};
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Attention with several cubes owning every box of queries, every cube walking its own run of the
/// keys: the hypercube microkernel runs a cube of plane shuffles over a cube's run, its planes
/// along the run, and each plane leaves its queries' partial in a slot of its own. Where `M` says
/// ([`HypercubeShuffleMerge`]), the last cube of a box merges the slots into the output, or the
/// routine stops at the slots, for the split-keys merge launched after it. The cubes cover the
/// queries, the heads and the runs, one batch and key head each.
///
/// What few queries against many keys want, a decode step's above all: a box's queries leave the
/// device idle where only one cube walks their keys, and the cubes sharing the box read no key
/// twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HypercubeShuffleAttentionRoutine<M> {
    merge: PhantomData<M>,
}

/// What a hypercube shuffle's kernel takes alike whether it reads its keys and values as tiles or
/// decodes a packed cache, each built once: the launch's grid, the operands bound beside the cache
/// under their launcher, the slots, and the problem's scalars.
pub struct HypercubeShuffleLaunch<'a> {
    pub client: &'a Client,
    pub cube_count: CubeCount,
    pub cube_dim: CubeDim,
    /// Scalars a vector of every operand holds: the plane shuffle lines every one alike.
    pub width_scalars: usize,
    pub launcher: Launcher,
    pub query: TileTensorLaunch,
    pub tables: ScoreTablesLaunch,
    pub lengths: TensorArg,
    pub query_ends: Option<TensorArg>,
    pub slots: [TensorArg; 3],
    pub query_count: u32,
    pub key_count: u32,
    pub scale: f32,
    pub microkernel: HypercubeUnstagedAttentionMicrokernel,
    pub shape: HypercubeSplitKeysMergeMicrokernel,
    pub visibility: AttentionVisibility,
    /// The elements a kernel over tiles reads each operand in.
    pub operand_elements: [ElemType; 5],
    /// The elements a kernel over a packed cache computes in.
    pub kernel_elements: [ElemType; 2],
}

impl<'a> HypercubeShuffleLaunch<'a> {
    /// The launch `blueprint` prepared on `grid` over `tensors`, bound as `binding`, its cubes
    /// leaving their partials in `slots` laid out as `shape`; and the cache, which each kernel
    /// reads its own way.
    pub fn new(
        tensors: &'a AttentionTensors,
        binding: AttentionBinding,
        blueprint: &HypercubeShuffleAttentionRoutineBlueprint,
        grid: Grid,
        shape: HypercubeSplitKeysMergeMicrokernel,
        slots: [TensorArg; 3],
    ) -> (Self, AttentionCacheBinding) {
        let problem = tensors.problem();
        let launch = Self {
            client: tensors.client(),
            cube_count: grid.launch.cube_count,
            cube_dim: grid.launch.cube_dim,
            width_scalars: blueprint.widths.query,
            launcher: binding.launcher,
            query: binding.query,
            tables: binding.tables,
            lengths: binding.lengths,
            query_ends: binding.query_ends,
            slots,
            query_count: binding.query_count,
            key_count: problem.key_count as u32,
            scale: binding.scale,
            microkernel: blueprint.microkernel,
            shape,
            visibility: problem.visibility,
            operand_elements: problem.work_item().operand_elements(),
            kernel_elements: problem.work_item().kernel_elements(),
        };
        (launch, binding.cache)
    }
}

pub type HypercubeShuffleAttentionRoutineBlueprint =
    AttentionBlueprint<HypercubeUnstagedAttentionMicrokernel>;

/// The settings of either hypercube shuffle: they differ only in where the partials meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeShuffleAttentionRoutineSettings {
    pub microkernel: HypercubeUnstagedAttentionMicrokernelSettings,
    /// Cubes sharing one box, each on its own run of the keys: part of the partitioning, which
    /// distributes it whatever the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl<M> HypercubeShuffleAttentionRoutine<M> {
    pub const fn new() -> Self {
        Self { merge: PhantomData }
    }
}

impl<M> Default for HypercubeShuffleAttentionRoutine<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl HypercubeShuffleAttentionRoutineSettings {
    /// The plane shuffle's default on thirty-two cubes a box: a decode step's group of four over a
    /// cache of thousands of keys, on a device of a few dozen cores.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeUnstagedAttentionMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(32).unwrap(),
    };
}

impl core::fmt::Display for HypercubeShuffleAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

impl<M: HypercubeShuffleMerge> Routine for HypercubeShuffleAttentionRoutine<M> {
    type Problem = AttentionRoutineProblem;
    type Microkernel = HypercubeUnstagedAttentionMicrokernel;
    type Settings = HypercubeShuffleAttentionRoutineSettings;
    type Blueprint = HypercubeShuffleAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// The default first, then every one of eight, sixteen and thirty-two cubes on a box, by every
    /// setting its microkernel lists: queries a plane, units on a key, keys in flight, and planes
    /// along a cube's run of the keys. A product, not a star: more cubes shorten each run but leave
    /// more slots to merge, more planes put more reads in flight on each cube, and fewer units on a
    /// key put more keys in flight, so the best of any alone is not where they meet.
    ///
    /// Then what the product leaves out, off the default: two and four cubes on a box; one and
    /// eight keys in flight; four units on a key at one to eight keys in flight, and eight at one
    /// and eight, crossed because both size the step and the registers; and thirty-two units on a
    /// key — crossed with cube splits, planes along keys and keys in flight on tight-register
    /// (`<= 128`) devices, plus wide-head (`seq_q ∈ {4, 8}`, `cubes_along_keys ∈ {16, 32, 64}`,
    /// `planes_along_keys ∈ {1, 2, 4}`, and `keys_in_flight = 4`) full-plane settings on devices
    /// whose unit register budget is at most the 256-register wide-head half-plane threshold (or
    /// unknown), or a single full-plane entry off the default on wider-register (`> 256`) devices.
    /// A step spans one key a team to thirty-two a plane.
    ///
    /// Nothing where the device cannot merge this way, where every one of them declines.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if M::MERGE.admits(hw).is_err() {
            return Vec::new();
        }
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let lead = Self::Settings::DEFAULT;
        let mut settings: Vec<Self::Settings> = [8, 16, 32]
            .into_iter()
            .flat_map(|cubes| {
                HypercubeUnstagedAttentionMicrokernelSettings::DEFAULT
                    .listed()
                    .into_iter()
                    .map(move |microkernel| Self::Settings {
                        microkernel,
                        cubes_along_keys: count(cubes),
                    })
            })
            .collect();
        // The default first: a stable sort keeps the rest in order.
        settings.sort_by_key(|settings| *settings != lead);
        let with_plane = |plane| Self::Settings {
            microkernel: HypercubeUnstagedAttentionMicrokernelSettings {
                cube: CubeUnstagedAttentionMicrokernelSettings {
                    plane,
                    ..lead.microkernel.cube
                },
            },
            ..lead
        };
        let lead_plane = PlaneShuffleAttentionMicrokernelSettings::DEFAULT;
        settings.extend([2, 4].map(|cubes| Self::Settings {
            cubes_along_keys: count(cubes),
            ..lead
        }));
        settings.extend([1, 8].map(|keys_in_flight| {
            with_plane(PlaneShuffleAttentionMicrokernelSettings {
                keys_in_flight: count(keys_in_flight),
                ..lead_plane
            })
        }));
        for (units_per_key, keys_in_flight) in [(4, 1), (4, 2), (4, 4), (4, 8), (8, 1), (8, 8)] {
            settings.push(with_plane(PlaneShuffleAttentionMicrokernelSettings {
                units_per_key: count(units_per_key),
                keys_in_flight: count(keys_in_flight),
                ..lead_plane
            }));
        }
        append_full_plane_settings(
            &mut settings,
            hw.properties.hardware.unit_register_count(),
            lead,
            lead_plane,
        );
        settings
    }

    /// Nothing of its own: it only distributes the cubes, and their microkernel makes every
    /// access.
    fn vectorize(
        microkernel: &HypercubeUnstagedAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
    }

    /// Its cubes' microkernel walks each cube's run of the keys and counts each cube's partial
    /// write; when the routine merges in the same launch ([`HypercubeMerge::LastArrival`]), also
    /// counts the merge reading those partials back.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeShuffleAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = problem.work_item();
        let cube_space = blueprint.partitioning.cube_space();
        blueprint
            .microkernel
            .estimate(&item, cube_space, grid.planes(), estimate);
        if M::MERGE == HypercubeMerge::LastArrival
            && let Some(staging) = estimate.staging.as_mut()
        {
            staging.reads.push(item.partial_stream(cube_space));
        }
    }

    /// A cube holds its planes along the keys, and the shared memory its microkernel and its merge
    /// ask for. The cubes sharing a box are its settings' count, whatever the keys
    /// ([`AttentionPartitioning::new`]). Declines where the device cannot merge this way, and
    /// serves a cache of any length, at any device fill: neither is a call's to decline, since an
    /// autotune key prepares its candidates at one representative for every call of its bucket.
    /// A second launch's merge is prepared by the strategy that launches it.
    fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admit_extents()?;
        problem.admit_on(hw)?;
        if let QueryLayout::EndToEnd { .. } = problem.queries {
            // Partial slots are indexed densely as `[batch, kv_head, group, query, split]`, so
            // multi-sequence packed runs with more than one query per sequence cannot use
            // `EndToEnd` per-sequence lengths and multiply scratch by `batch_count`.
            let multi_query_batch = problem.batch_count > 1 && problem.query_count > 1;
            if M::MERGE != HypercubeMerge::LastArrival || multi_query_batch {
                return Err(PACKED_QUERIES_UNREAD);
            }
        }
        if settings.cubes_along_keys.get() < 2 {
            return Err(HYPERCUBE_ONE_CUBE);
        }
        M::MERGE.admits(hw)?;
        let item = problem.work_item();
        let microkernel =
            HypercubeUnstagedAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        let partitioning = match problem.queries {
            QueryLayout::EndToEnd { .. } => AttentionPartitioning::split_keys_packed_queries(
                problem.space(),
                microkernel.cube().tiling(),
                microkernel.cube().page_steps(),
                settings.cubes_along_keys,
                QueryOrder::InOrder,
            ),
            QueryLayout::Dense { .. } => AttentionPartitioning::new(
                problem.space(),
                microkernel.cube().tiling(),
                microkernel.cube().page_steps(),
                settings.cubes_along_keys,
                QueryOrder::InOrder,
            ),
        };
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(&item) + M::MERGE.shared_memory(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint =
            AttentionBlueprint::new(hw, problem, microkernel, partitioning, vectorization, ());
        problem.admit_workspace_on(hw, M::Kept::bytes(problem, Self::slots(&blueprint)))?;
        Ok((blueprint, grid))
    }
}

impl<M: HypercubeShuffleMerge> HypercubeShuffleAttentionRoutine<M> {
    /// How `blueprint` lays out the slots its cubes leave for `problem`, as its merge reads them.
    pub fn slots_shape(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeShuffleAttentionRoutineBlueprint,
    ) -> HypercubeSplitKeysMergeMicrokernel {
        blueprint.microkernel.cubes_merge(
            &problem.work_item(),
            blueprint.partitioning.cubes_along_keys(),
            M::MERGE.plane_queries_of_box(blueprint.microkernel.cube().seq_q()),
        )
    }

    /// What a launch of `blueprint` keeps in the workspace is counted from: a slot for each cube
    /// sharing a box, for every query, and the boxes of the cube's queries, which the last arrival
    /// counts its cubes in at.
    pub fn slots(blueprint: &HypercubeShuffleAttentionRoutineBlueprint) -> AttentionSlotsShape {
        AttentionSlotsShape {
            split_count: blueprint.partitioning.cubes_along_keys().get(),
            box_query_count: blueprint.microkernel.cube().seq_q(),
        }
    }
}

/// Unit register threshold at or below which half-plane teams spill at `head_dim = 256`.
const COMPACT_UNIT_REGISTER_COUNT: usize = 128;
/// Half-plane team width (`units_per_key`) used by the default shuffle setting.
const HALF_PLANE_UNITS_PER_KEY_COUNT: usize = 16;
/// Wide head dimension used to compute the half-plane register-pressure threshold.
const WIDE_HEAD_DIM_COUNT: usize = 512;
/// Query rows per plane in the default shuffle setting.
const WIDE_HEAD_QUERY_COUNT: usize = 4;
/// Registers a half-plane team holds across query and accumulator vectors for `WIDE_HEAD_QUERY_COUNT`
/// rows at `WIDE_HEAD_DIM_COUNT` (`4 * (2 * 512) / 16 = 256`): devices at or below this register
/// budget (or without a reported register limit) need full-plane teams to avoid spilling.
const WIDE_HEAD_HALF_PLANE_REGISTER_COUNT: usize =
    WIDE_HEAD_QUERY_COUNT * (2 * WIDE_HEAD_DIM_COUNT) / HALF_PLANE_UNITS_PER_KEY_COUNT;
/// Full-plane team width (`units_per_key`) that halves per-unit register pressure compared to the
/// 16-lane default.
const FULL_PLANE_UNITS_PER_KEY_COUNT: usize = 32;

/// Append `item` to `listed` unless an equal entry is already present.
fn push_unique<T: PartialEq>(listed: &mut Vec<T>, item: T) {
    if !listed.contains(&item) {
        listed.push(item);
    }
}

/// Construct a full-plane (`units_per_key = 32`) hypercube shuffle setting off `lead`.
fn full_plane_setting(
    lead: HypercubeShuffleAttentionRoutineSettings,
    seq_q: usize,
    keys_in_flight: usize,
    planes_along_keys: usize,
    cubes_along_keys: usize,
) -> HypercubeShuffleAttentionRoutineSettings {
    let count = |value: usize| {
        NonZeroUsize::new(value).expect("full-plane setting counts must be positive")
    };
    HypercubeShuffleAttentionRoutineSettings {
        microkernel: HypercubeUnstagedAttentionMicrokernelSettings {
            cube: CubeUnstagedAttentionMicrokernelSettings {
                plane: PlaneShuffleAttentionMicrokernelSettings {
                    seq_q: count(seq_q),
                    units_per_key: count(FULL_PLANE_UNITS_PER_KEY_COUNT),
                    keys_in_flight: count(keys_in_flight),
                },
                planes_along_keys: count(planes_along_keys),
                ..lead.microkernel.cube
            },
        },
        cubes_along_keys: count(cubes_along_keys),
    }
}

/// Append full-plane (`units_per_key = 32`) settings appropriate for `register_budget`: compact
/// sweeps when `<= 128`, wide-head sweeps when `<= 256` or unknown, or a single lead-derived
/// full-plane entry when strictly above `256`.
fn append_full_plane_settings(
    settings: &mut Vec<HypercubeShuffleAttentionRoutineSettings>,
    register_budget: Option<usize>,
    lead: HypercubeShuffleAttentionRoutineSettings,
    lead_plane: PlaneShuffleAttentionMicrokernelSettings,
) {
    if register_budget.is_some_and(|regs| regs <= COMPACT_UNIT_REGISTER_COUNT) {
        append_compact_register_settings(settings, lead, lead_plane);
    }
    match register_budget {
        Some(regs) if regs > WIDE_HEAD_HALF_PLANE_REGISTER_COUNT => push_unique(
            settings,
            full_plane_setting(
                lead,
                lead_plane.seq_q.get(),
                lead_plane.keys_in_flight.get(),
                lead.microkernel.cube.planes_along_keys.get(),
                lead.cubes_along_keys.get(),
            ),
        ),
        _ => append_wide_head_settings(settings, lead, lead_plane),
    }
}

/// Full-plane (`units_per_key = 32`) sweep for tight-register (`<= 128`) devices, avoiding spills
/// at `head_dim = 256` across cube splits, multi-plane cubes, and keys in flight.
fn append_compact_register_settings(
    settings: &mut Vec<HypercubeShuffleAttentionRoutineSettings>,
    lead: HypercubeShuffleAttentionRoutineSettings,
    lead_plane: PlaneShuffleAttentionMicrokernelSettings,
) {
    for cubes in [4, 8, 16, 32] {
        for planes in [1, 2, 4] {
            for keys_in_flight in [1, 2, 4] {
                // Four planes with one key in flight adds sync/merge overhead without pipelining
                // reads; `planes = 4` is covered at `keys_in_flight = 2, 4`.
                if planes == 4 && keys_in_flight == 1 {
                    continue;
                }
                push_unique(
                    settings,
                    full_plane_setting(lead, lead_plane.seq_q.get(), keys_in_flight, planes, cubes),
                );
            }
        }
    }
    for seq_q in [2, 4, 8] {
        for cubes in [4, 8] {
            for planes in [1, 2] {
                push_unique(settings, full_plane_setting(lead, seq_q, 2, planes, cubes));
            }
        }
    }
}

/// Tight full-plane (`units_per_key = 32`) sweep for wide heads (`head_dim = 512`) on `<= 256`
/// register devices: lets `seq_q = 4` (and `seq_q = 8` at `head_dim = 256..384`) fit without
/// spilling across high cube splits (`16, 32, 64`) and multi-plane cubes (`1, 2, 4`), plus
/// `keys_in_flight = 4` to double memory-level parallelism per wave.
fn append_wide_head_settings(
    settings: &mut Vec<HypercubeShuffleAttentionRoutineSettings>,
    lead: HypercubeShuffleAttentionRoutineSettings,
    lead_plane: PlaneShuffleAttentionMicrokernelSettings,
) {
    for seq_q in [4, 8] {
        for cubes in [16, 32, 64] {
            for planes in [1, 2, 4] {
                push_unique(settings, full_plane_setting(lead, seq_q, 2, planes, cubes));
            }
        }
    }
    for cubes in [16, 32, 64] {
        for planes in [1, 2] {
            push_unique(
                settings,
                full_plane_setting(lead, lead_plane.seq_q.get(), 4, planes, cubes),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{
        FP8_CACHES, cached, featureless, offering, offering_fp8, prepares, qwen, reach,
    };
    use crate::kernels::{
        ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_PAST_DEVICE, AttentionCacheLayout,
        HYPERCUBE_CUBES_UNMET, HypercubeLastArrivalShuffleAttentionRoutine,
        HypercubeShufflePartialAttentionRoutine, LastArrivalHypercubeShuffleMerge,
        PartialHypercubeShuffleMerge,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::attention::{Q, S};
    use cubek_std::devices;
    use std::collections::BTreeSet;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A decode step over a long cache, and a short chunk of a prompt against one whose keys do
    /// not fill the last step: each long enough for every cube of every setting to walk some.
    fn problems() -> [AttentionRoutineProblem; 2] {
        [
            AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 128), F16).unbounded(),
            AttentionRoutineProblem::dense((1, 8, 2), (16, 4000), (64, 64), F32).unbounded(),
        ]
    }

    /// `hw` where one cube's stores do not reach another within a launch.
    fn unmet(mut hw: Hardware) -> Hardware {
        devices::features(&mut hw).device_memory_scope = false;
        hw
    }

    /// Every setting `R` lists on each of `devices` prepares.
    fn assert_every_setting_prepares<R: Routine<Problem = AttentionRoutineProblem>>(
        devices: &[Hardware],
    ) {
        for hw in devices {
            let settings = R::settings(hw);
            assert!(!settings.is_empty());
            for settings in settings {
                for problem in problems() {
                    let prepared = R::prepare(hw, &problem, &settings);
                    assert!(prepared.is_ok(), "{settings} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    /// Every setting of either routine prepares, the partial one on a device whose cubes cannot
    /// meet within a launch too.
    #[test]
    fn every_setting_prepares() {
        let devices = [devices::m2_pro(), devices::h100()];
        assert_every_setting_prepares::<HypercubeLastArrivalShuffleAttentionRoutine>(&devices);
        assert_every_setting_prepares::<HypercubeShufflePartialAttentionRoutine>(&[
            devices::m2_pro(),
            devices::h100(),
            unmet(devices::m2_pro()),
        ]);
    }

    /// Every setting of either routine lines the query, the keys and the values at one width:
    /// the plane shuffle binds its tiles at the query's.
    #[test]
    fn every_setting_lines_its_tiles_at_one_width() {
        fn assert_one_width<M: HypercubeShuffleMerge>() {
            for hw in [devices::m2_pro(), devices::h100()] {
                for settings in HypercubeShuffleAttentionRoutine::<M>::settings(&hw) {
                    for problem in problems() {
                        let (blueprint, _) = HypercubeShuffleAttentionRoutine::<M>::prepare(
                            &hw, &problem, &settings,
                        )
                        .expect("every setting should prepare");
                        let widths = &blueprint.widths;
                        assert_eq!(
                            [widths.key, widths.value],
                            [widths.query; 2],
                            "{settings} on {hw:?}"
                        );
                    }
                }
            }
        }
        assert_one_width::<PartialHypercubeShuffleMerge>();
        assert_one_width::<LastArrivalHypercubeShuffleMerge>();
    }

    /// Every setting serves a cache of any length, down to one key, and a prompt whose boxes of
    /// queries already fill the device: a call inside an autotune key's bucket must run what the
    /// key elected at its representative.
    #[test]
    fn every_setting_serves_any_cache_length_and_fill() {
        let hw = devices::h100();
        let decode = |keys| {
            AttentionRoutineProblem::dense((1, 32, 8), (1, keys), (128, 128), F16).unbounded()
        };
        let prompt =
            AttentionRoutineProblem::dense((1, 32, 32), (4096, 4096), (128, 128), F16).unbounded();
        for settings in HypercubeShufflePartialAttentionRoutine::settings(&hw) {
            for problem in [
                decode(1),
                decode(5),
                decode(100),
                decode(1500),
                prompt.clone(),
            ] {
                let prepared =
                    HypercubeShufflePartialAttentionRoutine::prepare(&hw, &problem, &settings);
                assert!(prepared.is_ok(), "{settings}: {:?}", prepared.err());
            }
        }
    }

    /// Every setting declines where the device commits to no one plane width, rather than
    /// launching on lanes it would misread: its microkernel serves nothing there.
    #[test]
    fn every_setting_declines_without_a_plane_width() {
        fn declines<M: HypercubeShuffleMerge>() {
            let hw = devices::rdna_range();
            for settings in HypercubeShuffleAttentionRoutine::<M>::settings(&devices::m2_pro()) {
                let unserved = Decline::Unserved {
                    why: HypercubeUnstagedAttentionMicrokernel::decline(&settings.microkernel),
                };
                for problem in problems() {
                    let declined =
                        HypercubeShuffleAttentionRoutine::<M>::prepare(&hw, &problem, &settings);
                    assert_eq!(declined.err(), Some(unserved.clone()), "{settings}");
                }
            }
        }
        declines::<LastArrivalHypercubeShuffleMerge>();
        declines::<PartialHypercubeShuffleMerge>();
    }

    /// The last arrival's last cube reads the others' slots within the launch, so where one cube's
    /// stores do not reach another it lists nothing, and its default declines saying why.
    #[test]
    fn the_last_arrival_declines_where_cubes_cannot_meet() {
        let hw = unmet(devices::m2_pro());
        assert!(HypercubeLastArrivalShuffleAttentionRoutine::settings(&hw).is_empty());
        let [problem, _] = problems();
        let declined = HypercubeLastArrivalShuffleAttentionRoutine::prepare(
            &hw,
            &problem,
            &HypercubeShuffleAttentionRoutineSettings::DEFAULT,
        );
        assert_eq!(declined.err(), Some(HYPERCUBE_CUBES_UNMET));
    }

    /// The cubes sharing a box each walk a run of the keys: thirty-two on a decode step's box of
    /// 4096 keys walk 128 each, a step being two teams' two keys, and the grid holds thirty-two
    /// cubes for every head of the group, one plane each.
    #[test]
    fn the_cubes_share_a_box_along_the_keys() {
        let [problem, _] = problems();
        let (blueprint, grid) = HypercubeLastArrivalShuffleAttentionRoutine::prepare(
            &devices::m2_pro(),
            &problem,
            &HypercubeShuffleAttentionRoutineSettings::DEFAULT,
        )
        .expect("the default prepares on the M2");
        let partitioning = &blueprint.partitioning;
        assert_eq!(partitioning.cubes_along_keys().get(), 32);
        assert_eq!(partitioning.stage().extent(S), 4);
        assert_eq!(partitioning.cube_space().extent(S), 128);
        assert_eq!(partitioning.cube_space().extent(Q), 4);
        // One head a box, the group's four by eight key heads.
        assert_eq!(partitioning.cubes(), 4 * 32);
        assert_eq!(grid.cubes(), Some(8 * 4 * 32));
    }

    /// Over pages of 64 positions the cubes take pages in turns rather than steps, sixteen steps
    /// of four keys a page.
    #[test]
    fn the_cubes_share_a_box_a_page_at_a_time() {
        let [decode, _] = problems();
        let paged = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 64 },
            ..decode
        };
        let (blueprint, _) = HypercubeLastArrivalShuffleAttentionRoutine::prepare(
            &devices::m2_pro(),
            &paged,
            &HypercubeShuffleAttentionRoutineSettings::DEFAULT,
        )
        .expect("the default prepares on the M2");
        assert_eq!(
            blueprint
                .microkernel
                .cube()
                .page_steps()
                .map(|steps| steps.get()),
            Some(16)
        );
    }

    /// A few positions of a prompt reach a box of as few queries: the narrowest a prompt table
    /// needs to race.
    #[test]
    fn a_few_queries_reach_a_box_of_as_few() {
        let hw = offering(devices::h100(), 16);
        let few_queries = qwen(4, 512).unbounded();
        let (_, boxes) =
            reach::<_, _, HypercubeLastArrivalShuffleAttentionRoutine>(&hw, &few_queries);
        assert!(
            boxes.iter().any(|&queries| queries <= 4),
            "hypercube boxes {boxes:?}"
        );
    }

    /// A decode step's cache is cut across two to thirty-two cubes, and each cube's planes into
    /// one, four or eight runs of it.
    #[test]
    fn a_decode_step_reaches_every_split_of_its_keys() {
        let hw = offering(devices::m2_pro(), 8);
        let settings = HypercubeLastArrivalShuffleAttentionRoutine::settings(&hw);
        let cubes: BTreeSet<usize> = settings.iter().map(|s| s.cubes_along_keys.get()).collect();
        for count in [2, 4, 8, 16, 32] {
            assert!(cubes.contains(&count), "cubes along keys {cubes:?}");
        }
        let planes: BTreeSet<usize> = settings
            .iter()
            .map(|s| s.microkernel.cube.planes_along_keys.get())
            .collect();
        for count in [1, 4, 8] {
            assert!(planes.contains(&count), "planes along keys {planes:?}");
        }
    }

    /// A decode step's step spans from two keys or fewer, a key a team, to thirty-two or more, a
    /// plane's.
    #[test]
    fn a_decode_step_reaches_steps_of_two_to_thirty_two_keys() {
        let hw = offering(devices::m2_pro(), 8);
        let decode = qwen(1, 4096).unbounded();
        let (steps, _) = reach::<_, _, HypercubeLastArrivalShuffleAttentionRoutine>(&hw, &decode);
        assert!(
            steps.first() <= Some(&2) && steps.last() >= Some(&32),
            "hypercube steps {steps:?}"
        );
    }

    /// The planes of `R` widen every FP8 cache's `e4m3` keys or values into the sum as they read
    /// them, at a prompt and at a decode step.
    fn assert_every_fp8_cache_read<R: Routine<Problem = AttentionRoutineProblem>>() {
        let hw = offering_fp8();
        for (key, value) in FP8_CACHES {
            for queries in [512, 1] {
                let problem = cached(queries, 4096, key, value).unbounded();
                assert!(
                    prepares::<R>(&hw, &problem),
                    "{key:?} keys beside {value:?} values at {queries} queries"
                );
            }
        }
    }

    /// The split-keys partial prepares over every FP8 cache.
    #[test]
    fn the_partial_reads_every_fp8_cache() {
        assert_every_fp8_cache_read::<HypercubeShufflePartialAttentionRoutine>();
    }

    /// The last arrival prepares over every FP8 cache.
    #[test]
    fn the_last_arrival_reads_every_fp8_cache() {
        assert_every_fp8_cache_read::<HypercubeLastArrivalShuffleAttentionRoutine>();
    }

    /// The last arrival's cubes meet within the launch: lacking every feature, its default
    /// declines for that before anything else.
    #[test]
    fn the_last_arrival_declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());
        let [decode, _] = problems();
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;

        let declined =
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(&hw, &decode, &settings);

        assert_eq!(declined.err(), Some(HYPERCUBE_CUBES_UNMET));
    }

    /// The partial's cubes meet only in the merge launched after it, and its planes shuffle
    /// across a plane width the device commits to: lacking every feature, its default's
    /// microkernel serves nothing.
    #[test]
    fn the_partial_declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());
        let [decode, _] = problems();
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;

        let declined = HypercubeShufflePartialAttentionRoutine::prepare(&hw, &decode, &settings);

        let unserved = Decline::Unserved {
            why: HypercubeUnstagedAttentionMicrokernel::decline(&settings.microkernel),
        };
        assert_eq!(declined.err(), Some(unserved));
    }

    /// The last arrival keeps its slots and counters in the workspace: without one, it declines.
    #[test]
    fn the_last_arrival_declines_without_a_workspace() {
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;

        let declined = HypercubeLastArrivalShuffleAttentionRoutine::prepare(
            &devices::m2_pro(),
            &qwen(1, 4096),
            &settings,
        );

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// The partial leaves its slots in the workspace: without one, it declines.
    #[test]
    fn the_partial_declines_without_a_workspace() {
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;

        let declined = HypercubeShufflePartialAttentionRoutine::prepare(
            &devices::m2_pro(),
            &qwen(1, 4096),
            &settings,
        );

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// Splitting a box's keys across cubes requires at least two cubes along the keys.
    #[test]
    fn one_cube_along_keys_declines() {
        let settings = HypercubeShuffleAttentionRoutineSettings {
            cubes_along_keys: NonZeroUsize::MIN,
            ..HypercubeShuffleAttentionRoutineSettings::DEFAULT
        };
        let [decode, _] = problems();

        let last_arrival = HypercubeLastArrivalShuffleAttentionRoutine::prepare(
            &devices::m2_pro(),
            &decode,
            &settings,
        );
        let partial = HypercubeShufflePartialAttentionRoutine::prepare(
            &devices::m2_pro(),
            &decode,
            &settings,
        );

        assert_eq!(last_arrival.err(), Some(HYPERCUBE_ONE_CUBE));
        assert_eq!(partial.err(), Some(HYPERCUBE_ONE_CUBE));
    }

    /// Packed multi-sequence queries spanning more than one query box multiply dense partial slots
    /// by `batch_count`, so the last-arrival shuffle declines them while still serving single-sequence
    /// packed prompts and single-box multi-sequence batches.
    #[test]
    fn packed_multi_box_multi_sequence_declines_while_single_sequence_and_single_box_prepare() {
        let hw = devices::h100();
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
        let single_seq_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 16 },
            ..AttentionRoutineProblem::dense((1, 32, 8), (16, 4096), (128, 128), F16).unbounded()
        };
        let single_box_batch_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 4 },
            ..AttentionRoutineProblem::dense((4, 32, 8), (1, 4096), (128, 128), F16).unbounded()
        };
        let multi_box_batch_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            ..AttentionRoutineProblem::dense((65, 32, 8), (1024, 4096), (128, 128), F16).unbounded()
        };

        assert!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(
                &hw,
                &single_seq_packed,
                &settings
            )
            .is_ok()
        );
        assert!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(
                &hw,
                &single_box_batch_packed,
                &settings,
            )
            .is_ok()
        );
        assert_eq!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(
                &hw,
                &multi_box_batch_packed,
                &settings,
            )
            .err(),
            Some(PACKED_QUERIES_UNREAD)
        );

        let rtx = devices::rtx_pro_6000();
        let multi_seq_runs = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 8 },
            ..AttentionRoutineProblem::dense((3, 2, 2), (4, 300), (32, 32), F16).unbounded()
        };
        for settings in HypercubeLastArrivalShuffleAttentionRoutine::settings(&rtx) {
            assert_eq!(
                HypercubeLastArrivalShuffleAttentionRoutine::prepare(
                    &rtx,
                    &multi_seq_runs,
                    &settings,
                )
                .err(),
                Some(PACKED_QUERIES_UNREAD),
                "multi-sequence EndToEnd runs must decline under {settings}"
            );
        }
    }

    /// A workspace whose partials exceed the device's largest single allocation declines at
    /// preparation time even when the caller sizes its workspace unbounded.
    #[test]
    fn workspace_past_device_allocation_limit_declines() {
        let mut hw = devices::h100();
        std::sync::Arc::make_mut(&mut hw.properties)
            .memory
            .max_page_size = 1024;
        let settings = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
        let [decode, _] = problems();

        assert_eq!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(&hw, &decode, &settings).err(),
            Some(ATTENTION_WORKSPACE_PAST_DEVICE)
        );
        assert_eq!(
            HypercubeShufflePartialAttentionRoutine::prepare(&hw, &decode, &settings).err(),
            Some(ATTENTION_WORKSPACE_PAST_DEVICE)
        );
    }

    fn wide_head_512_decode_problem() -> AttentionRoutineProblem {
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);
        const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
        let mut decode =
            AttentionRoutineProblem::dense((1, 16, 2), (1, 8192), (512, 512), BF16).unbounded();
        decode.elements.key = E4M3;
        decode.elements.value = E4M3;
        decode.cache = AttentionCacheLayout::Pages { page_size: 64 };
        decode
    }

    fn rdna4_fp8() -> Hardware {
        use crate::kernels::test_support::storing_fp8;
        storing_fp8(devices::rdna4())
    }

    /// On a 256-register device, `settings` lists every candidate at most once.
    #[test]
    fn settings_on_256_register_device_have_no_duplicates() {
        let hw = rdna4_fp8();
        assert_eq!(hw.properties.hardware.unit_register_count(), Some(256));
        let listed = HypercubeLastArrivalShuffleAttentionRoutine::settings(&hw);
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }

    /// On a 256-register device, `settings` includes full-plane (`units_per_key = 32`) wide-head
    /// candidates across `seq_q ∈ {4, 8}`, `cubes_along_keys ∈ {16, 32, 64}`, and
    /// `planes_along_keys ∈ {1, 2, 4}`.
    #[test]
    fn settings_on_256_register_device_include_wide_head_full_plane_sweep() {
        let hw = rdna4_fp8();
        let listed = HypercubeLastArrivalShuffleAttentionRoutine::settings(&hw);
        for seq_q in [4usize, 8] {
            for cubes in [16usize, 32, 64] {
                for planes in [1usize, 2, 4] {
                    assert!(
                        listed.iter().any(|s| {
                            s.microkernel.cube.plane.units_per_key.get() == 32
                                && s.microkernel.cube.plane.seq_q.get() == seq_q
                                && s.microkernel.cube.planes_along_keys.get() == planes
                                && s.cubes_along_keys.get() == cubes
                        }),
                        "missing units_per_key=32 seq_q={seq_q} planes={planes} cubes={cubes}"
                    );
                }
            }
        }
    }

    /// On a wide-register (`> 256`) device, `settings` adds only the single lead-derived
    /// full-plane (`units_per_key = 32`) entry without the wide-head sweep.
    #[test]
    fn settings_above_256_registers_add_only_single_full_plane_entry() {
        let mut hw = rdna4_fp8();
        std::sync::Arc::make_mut(&mut hw.properties)
            .hardware
            .max_unit_register_count = Some(512);
        let listed = HypercubeLastArrivalShuffleAttentionRoutine::settings(&hw);
        let full_plane: Vec<_> = listed
            .iter()
            .filter(|s| s.microkernel.cube.plane.units_per_key.get() == 32)
            .copied()
            .collect();
        let lead = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
        assert_eq!(
            full_plane,
            vec![full_plane_setting(
                lead,
                lead.microkernel.cube.plane.seq_q.get(),
                lead.microkernel.cube.plane.keys_in_flight.get(),
                lead.microkernel.cube.planes_along_keys.get(),
                lead.cubes_along_keys.get(),
            )]
        );
    }

    /// At `head_dim = val_dim = 512`, full-plane (`units_per_key = 32, seq_q = 4`) shuffle decode
    /// stays within `256` estimated registers while half-plane (`units_per_key = 16, seq_q = 4`)
    /// exceeds `256`.
    #[test]
    fn full_plane_wide_head_decode_stays_within_256_register_budget() {
        let hw = rdna4_fp8();
        let decode = wide_head_512_decode_problem();
        let estimate_regs = |settings: &HypercubeShuffleAttentionRoutineSettings| {
            let (bp, grid) =
                HypercubeLastArrivalShuffleAttentionRoutine::prepare(&hw, &decode, settings)
                    .expect("setting prepares");
            let mut estimate = KernelEstimate::from(&grid);
            HypercubeLastArrivalShuffleAttentionRoutine::estimate(
                &decode,
                &bp,
                &grid,
                &mut estimate,
            );
            estimate.work.expect("work estimated").registers
        };

        let half_plane_q4 = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
        let full_plane_q4 = full_plane_setting(half_plane_q4, 4, 2, 2, 32);
        let full_plane_q4_kif4 = full_plane_setting(half_plane_q4, 4, 4, 2, 32);
        assert!(estimate_regs(&half_plane_q4) > 256);
        assert!(estimate_regs(&full_plane_q4) <= 256);
        assert!(estimate_regs(&full_plane_q4_kif4) <= 256);
    }

    /// At `head_dim = val_dim = 512` on 64 KiB LDS, full-plane `seq_q = 8, planes = 2` prepares.
    #[test]
    fn full_plane_wide_head_eight_queries_prepares_on_two_planes() {
        let hw = rdna4_fp8();
        let decode = wide_head_512_decode_problem();
        let setting = full_plane_setting(
            HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            8,
            2,
            2,
            32,
        );
        assert!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(&hw, &decode, &setting).is_ok()
        );
    }

    /// At `head_dim = val_dim = 512` on 64 KiB LDS, full-plane `seq_q = 8, planes = 4` declines
    /// cleanly for shared memory.
    #[test]
    fn full_plane_wide_head_eight_queries_declines_on_four_planes_for_shared_memory() {
        let hw = rdna4_fp8();
        let decode = wide_head_512_decode_problem();
        let setting = full_plane_setting(
            HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            8,
            2,
            4,
            32,
        );
        assert!(matches!(
            HypercubeLastArrivalShuffleAttentionRoutine::prepare(&hw, &decode, &setting),
            Err(Decline::SharedMemoryPastDevice { .. })
        ));
    }
}
