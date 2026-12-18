use crate::kernels::{
    AttentionBinder, AttentionCacheBinding, AttentionPartialSlots, AttentionRoutine,
    AttentionRoutineProblem, AttentionSlotsShape, AttentionWorkspaceArgs, HypercubeMerge,
    HypercubeShuffleAttentionRoutine, HypercubeShuffleAttentionRoutineBlueprint,
    HypercubeShuffleAttentionRoutineSettings, HypercubeShuffleLaunch, HypercubeShuffleMerge,
    PackedCacheBinding, PartialAttentionRoutine, PartialSlotsAttentionWorkspaceView,
    PlaneSplitKeysMergeAttentionProblem,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::StoredTileOperand;
use cubek_compose::{
    AttentionMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    RawOutputsLaunch, RawTensorLaunch, VoidDestination, hypercube_composition_kernel,
};
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;

/// The hypercube shuffle stopped at its partials: every cube leaves its run's partial in its slot,
/// and the split-keys merge launched after it makes the output, a plane a query
/// ([`HypercubeMerge::SecondLaunch`]). Every query is merged at once rather than one plane a box,
/// and no cube reads another's stores, so it runs on every device that has a plane width.
pub type HypercubeShufflePartialAttentionRoutine =
    HypercubeShuffleAttentionRoutine<PartialHypercubeShuffleMerge>;

/// The settings of the hypercube shuffle that leaves its partials to the split-keys merge.
pub type HypercubeShufflePartialAttentionRoutineSettings = HypercubeShuffleAttentionRoutineSettings;

/// What [`HypercubeShufflePartialAttentionRoutine`] compiles.
pub type HypercubeShufflePartialAttentionRoutineBlueprint =
    HypercubeShuffleAttentionRoutineBlueprint;

/// The merge of [`HypercubeShufflePartialAttentionRoutine`]: none of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartialHypercubeShuffleMerge;

impl HypercubeShuffleMerge for PartialHypercubeShuffleMerge {
    const MERGE: HypercubeMerge = HypercubeMerge::SecondLaunch;
    type Kept = PartialSlotsAttentionWorkspaceView;
}

impl PartialAttentionRoutine<HypercubeUnstagedAttentionMicrokernel>
    for HypercubeShufflePartialAttentionRoutine
{
    fn merge_problem(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeShufflePartialAttentionRoutineBlueprint,
    ) -> PlaneSplitKeysMergeAttentionProblem {
        PlaneSplitKeysMergeAttentionProblem::of_partials(
            problem,
            Self::slots_shape(problem, blueprint).plane().splits(),
            Self::slot_width(blueprint),
        )
    }

    /// The query's: the plane shuffle lines every operand alike.
    fn slot_width(blueprint: &HypercubeShufflePartialAttentionRoutineBlueprint) -> usize {
        blueprint.widths.query
    }
}

impl AttentionRoutine<HypercubeUnstagedAttentionMicrokernel>
    for HypercubeShufflePartialAttentionRoutine
{
    type Kept = <PartialHypercubeShuffleMerge as HypercubeShuffleMerge>::Kept;

    /// A slot for each cube sharing a box, for every query.
    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        blueprint: &HypercubeShufflePartialAttentionRoutineBlueprint,
    ) -> AttentionSlotsShape {
        Self::slots(blueprint)
    }

    /// Every cube leaving its partial in its slot. The keys and values are tiles, or a packed
    /// cache decoded as the planes read it.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<AttentionPartialSlots>,
        blueprint: HypercubeShufflePartialAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let shape = Self::slots_shape(tensors.problem(), &blueprint);
        let slots = args.kept.to_args();
        let (launch, cache) =
            HypercubeShuffleLaunch::new(tensors, binding, &blueprint, grid, shape, slots);
        Ok(move || match cache {
            AttentionCacheBinding::Tiles { key, value } => leave_over_tiles(launch, key, value),
            AttentionCacheBinding::Packed(cache) => leave_over_packed(launch, cache),
        })
    }
}

/// `launch` over keys and values bound as tiles.
fn leave_over_tiles(
    launch: HypercubeShuffleLaunch,
    key: TileTensorLaunch,
    value: TileTensorLaunch,
) {
    let [slot_out, slot_max, slot_sum] = launch.slots;
    let composed = CompositionBlueprint::single(
        Scope::Hypercube,
        launch.partitioning,
        MicrokernelNode::Attention(AttentionMicrokernel::HypercubeShufflePartial {
            microkernel: launch.microkernel,
            cube_count: launch.shape.plane().splits(),
            value_dim_count: launch.shape.plane().val_dim(),
            visibility: launch.visibility,
            packed: false,
        }),
    );
    let [sum, eq, ek, _ev, eo] = launch.operand_elements;
    let operands = KernelOperandsLaunch::attention(
        launch.query,
        key,
        value,
        None,
        launch.tables.mask,
        launch.tables.distance_bias,
        RawTensorLaunch::u32(launch.lengths),
        None,
        &[launch.query_count, launch.key_count],
        launch.scale,
    );
    let raw_out = RawOutputsLaunch::attention_slots(
        RawTensorLaunch::vectorized(slot_out, sum, launch.width_scalars),
        RawTensorLaunch::scalar(slot_max, sum),
        RawTensorLaunch::scalar(slot_sum, sum),
        None,
        None,
    );
    // SAFETY: the query, keys and values are bound through the launcher, which masks the reads of a
    // tile the problem's edge cuts short, and the keys and values are read no further than the
    // attended length, which is capped at the keys the launch is given, the problem's positions the
    // buffers or their table reach. A cube writes no slot but its own, for the queries of its box
    // the problem holds.
    unsafe {
        hypercube_composition_kernel::launch_unchecked::<VoidDestination, StoredTileOperand>(
            launch.client,
            launch.cube_count,
            launch.cube_dim,
            launch.width_scalars,
            operands,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::Some(raw_out),
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            launch.launcher.partitioning_arg(),
            composed,
            [sum, eq, ek, eo],
        );
    }
}

/// `launch` over a packed cache, which the planes decode as they read it.
fn leave_over_packed(launch: HypercubeShuffleLaunch, cache: PackedCacheBinding) {
    let [slot_out, slot_max, slot_sum] = launch.slots;
    let composed = CompositionBlueprint::single(
        Scope::Hypercube,
        launch.partitioning,
        MicrokernelNode::Attention(AttentionMicrokernel::HypercubeShufflePartial {
            microkernel: launch.microkernel,
            cube_count: launch.shape.plane().splits(),
            value_dim_count: launch.shape.plane().val_dim(),
            visibility: launch.visibility,
            packed: true,
        }),
    );
    let [sum, e] = launch.kernel_elements;
    let operands = KernelOperandsLaunch::attention(
        launch.query,
        cache.key,
        cache.value,
        cache.fixup,
        launch.tables.mask,
        launch.tables.distance_bias,
        RawTensorLaunch::u32(launch.lengths),
        None,
        &[launch.query_count, launch.key_count],
        launch.scale,
    );
    let raw_out = RawOutputsLaunch::attention_slots(
        RawTensorLaunch::vectorized(slot_out, sum, launch.width_scalars),
        RawTensorLaunch::scalar(slot_max, sum),
        RawTensorLaunch::scalar(slot_sum, sum),
        None,
        None,
    );
    // SAFETY: as the tiles' launch; a field indexes its codebook, which holds an entry for every
    // index (`PackedAttentionCache::admit`).
    unsafe {
        hypercube_composition_kernel::launch_unchecked::<VoidDestination, StoredTileOperand>(
            launch.client,
            launch.cube_count,
            launch.cube_dim,
            launch.width_scalars,
            operands,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::Some(raw_out),
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            launch.launcher.partitioning_arg(),
            composed,
            [sum, e, e, e],
        );
    }
}
