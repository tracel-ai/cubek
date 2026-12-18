use crate::kernels::{
    ArrivingSlotsAttentionWorkspaceView, AttentionArrivingSlots, AttentionBinder,
    AttentionCacheBinding, AttentionMergeArgs, AttentionRoutine, AttentionRoutineProblem,
    AttentionSlotsShape, AttentionWorkspaceArgs, HypercubeMerge, HypercubeShuffleAttentionRoutine,
    HypercubeShuffleAttentionRoutineBlueprint, HypercubeShuffleAttentionRoutineSettings,
    HypercubeShuffleLaunch, HypercubeShuffleMerge, PackedCacheBinding,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::prelude::{BufferArg, TensorArg};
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

/// The hypercube shuffle merged in its own launch: every cube counts itself in at its box, and
/// the last to arrive merges the box's slots into the output ([`HypercubeMerge::LastArrival`]).
/// One launch, where a partial routine and its merge take two, but one plane merges a whole box.
pub type HypercubeLastArrivalShuffleAttentionRoutine =
    HypercubeShuffleAttentionRoutine<LastArrivalHypercubeShuffleMerge>;

/// The settings of the hypercube shuffle whose last cube to arrive at a box merges it.
pub type HypercubeLastArrivalShuffleAttentionRoutineSettings =
    HypercubeShuffleAttentionRoutineSettings;

/// What [`HypercubeLastArrivalShuffleAttentionRoutine`] compiles.
pub type HypercubeLastArrivalShuffleAttentionRoutineBlueprint =
    HypercubeShuffleAttentionRoutineBlueprint;

/// The merge of [`HypercubeLastArrivalShuffleAttentionRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LastArrivalHypercubeShuffleMerge;

impl HypercubeShuffleMerge for LastArrivalHypercubeShuffleMerge {
    const MERGE: HypercubeMerge = HypercubeMerge::LastArrival;
    type Kept = ArrivingSlotsAttentionWorkspaceView;
}

impl AttentionRoutine<HypercubeUnstagedAttentionMicrokernel>
    for HypercubeLastArrivalShuffleAttentionRoutine
{
    type Kept = <LastArrivalHypercubeShuffleMerge as HypercubeShuffleMerge>::Kept;

    /// A slot for each cube sharing a box, for every query, and a counter for every box of the
    /// cube's queries.
    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        blueprint: &HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
    ) -> AttentionSlotsShape {
        Self::slots(blueprint)
    }

    /// Every cube leaving its partial in its slot and counting itself in at its box, the last of a
    /// box's cubes merging the box. The keys and values are tiles, or a packed cache decoded as
    /// the planes read it.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<AttentionArrivingSlots>,
        blueprint: HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let shape = Self::slots_shape(tensors.problem(), &blueprint);
        let AttentionMergeArgs {
            out,
            logsumexp,
            slots,
        } = binder.merge_args(&args.kept.partials);
        let arrivals = args.kept.to_arrivals_arg();
        let (launch, cache) =
            HypercubeShuffleLaunch::new(tensors, binding, &blueprint, grid, shape, slots);
        Ok(move || match cache {
            AttentionCacheBinding::Tiles { key, value } => {
                arrive_over_tiles(launch, key, value, out, logsumexp, arrivals)
            }
            AttentionCacheBinding::Packed(cache) => {
                arrive_over_packed(launch, cache, out, arrivals)
            }
        })
    }
}

/// `launch` over keys and values bound as tiles, its cubes counting themselves in at `arrivals`,
/// the last of a box's merging it into `out`, the output bound as a plain tensor, and into
/// `logsumexp` where the attention writes it.
fn arrive_over_tiles(
    launch: HypercubeShuffleLaunch,
    key: TileTensorLaunch,
    value: TileTensorLaunch,
    out: TensorArg,
    logsumexp: Option<TensorArg>,
    arrivals: BufferArg,
) {
    let [slot_out, slot_max, slot_sum] = launch.slots;
    // SAFETY: the query, keys and values are bound through the launcher, which masks the reads of a
    // tile the problem's edge cuts short, and the keys and values are read no further than the
    // attended length, which is capped at the keys the launch is given, the problem's positions the
    // buffers or their table reach. A cube writes no slot but its own, for the queries of its box
    // the problem holds; the last cube of a box writes the box's queries of the output, at its own
    // strides, and reads no slot but its box's, acquired after every cube of the box stored its own
    // where the counters start at zero, as every launch leaves them. A box whose counter does not
    // is merged early or never, which costs its answer: no access leaves its buffer.
    let composed = CompositionBlueprint::single(
        Scope::Hypercube,
        launch.partitioning,
        MicrokernelNode::Attention(AttentionMicrokernel::HypercubeLastArrivalShuffle {
            microkernel: launch.microkernel,
            merge: launch.shape,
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
        launch.query_ends.map(RawTensorLaunch::u32),
        &[launch.query_count, launch.key_count],
        launch.scale,
    );
    let raw_out = RawOutputsLaunch::attention_slots(
        RawTensorLaunch::vectorized(slot_out, sum, launch.width_scalars),
        RawTensorLaunch::scalar(slot_max, sum),
        RawTensorLaunch::scalar(slot_sum, sum),
        Some(RawTensorLaunch::scalar(out, eo)),
        logsumexp.map(|t| RawTensorLaunch::scalar(t, sum)),
    );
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
            ComptimeOptionArgs::Some(arrivals),
            launch.launcher.partitioning_arg(),
            composed,
            [sum, eq, ek, eo],
        );
    }
}

/// `launch` over a packed cache, which the planes decode as they read it, its cubes counting
/// themselves in at `arrivals`, the last of a box's merging it into `out`, the output bound as a
/// plain tensor.
fn arrive_over_packed(
    launch: HypercubeShuffleLaunch,
    cache: PackedCacheBinding,
    out: TensorArg,
    arrivals: BufferArg,
) {
    let [slot_out, slot_max, slot_sum] = launch.slots;
    let composed = CompositionBlueprint::single(
        Scope::Hypercube,
        launch.partitioning,
        MicrokernelNode::Attention(AttentionMicrokernel::HypercubeLastArrivalShuffle {
            microkernel: launch.microkernel,
            merge: launch.shape,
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
        launch.query_ends.map(RawTensorLaunch::u32),
        &[launch.query_count, launch.key_count],
        launch.scale,
    );
    let raw_out = RawOutputsLaunch::attention_slots(
        RawTensorLaunch::vectorized(slot_out, sum, launch.width_scalars),
        RawTensorLaunch::scalar(slot_max, sum),
        RawTensorLaunch::scalar(slot_sum, sum),
        Some(RawTensorLaunch::scalar(out, e)),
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
            ComptimeOptionArgs::Some(arrivals),
            launch.launcher.partitioning_arg(),
            composed,
            [sum, e, e, e],
        );
    }
}
