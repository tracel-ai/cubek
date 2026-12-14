use super::kernel::{
    hypercube_last_arrival_shuffle_attention_kernel,
    hypercube_last_arrival_shuffle_attention_packed_kernel,
};
use crate::kernels::{
    ArrivingSlotsAttentionWorkspaceView, AttentionArrivingSlots, AttentionBinder,
    AttentionCacheBinding, AttentionMergeArgs, AttentionRoutine, AttentionRoutineProblem,
    AttentionSlotsShape, AttentionWorkspaceArgs, HypercubeMerge, HypercubeShuffleAttentionRoutine,
    HypercubeShuffleAttentionRoutineBlueprint, HypercubeShuffleAttentionRoutineSettings,
    HypercubeShuffleLaunch, HypercubeShuffleMerge, PackedCacheBinding,
};
use cubecl::prelude::{BufferArg, TensorArg};
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_std::routine::Grid;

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
            sinks,
            slots,
        } = binder.merge_args(&args.kept.partials);
        let arrivals = args.kept.to_arrivals_arg();
        let (launch, cache) =
            HypercubeShuffleLaunch::new(tensors, binding, &blueprint, grid, shape, slots);
        Ok(move || match cache {
            AttentionCacheBinding::Tiles { key, value } => {
                arrive_over_tiles(launch, key, value, out, logsumexp, sinks, arrivals)
            }
            AttentionCacheBinding::Packed(cache) => {
                arrive_over_packed(launch, cache, out, sinks, arrivals)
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
    sinks: Option<TensorArg>,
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
    unsafe {
        hypercube_last_arrival_shuffle_attention_kernel::launch_unchecked(
            launch.client,
            launch.cube_count,
            launch.cube_dim,
            launch.width_scalars,
            launch.query,
            key,
            value,
            out,
            logsumexp.into(),
            sinks.into(),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            launch.mask.into(),
            launch.distance_bias.into(),
            launch.lengths,
            launch.query_count,
            launch.key_count,
            launch.scale,
            launch.launcher.partitioning_arg(),
            launch.microkernel,
            launch.shape,
            launch.visibility,
            launch.operand_elements,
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
    sinks: Option<TensorArg>,
    arrivals: BufferArg,
) {
    let [slot_out, slot_max, slot_sum] = launch.slots;
    // SAFETY: as the tiles' launch; a field indexes its codebook, which holds an entry for every
    // index (`PackedAttentionCache::admit`).
    unsafe {
        hypercube_last_arrival_shuffle_attention_packed_kernel::launch_unchecked(
            launch.client,
            launch.cube_count,
            launch.cube_dim,
            launch.width_scalars,
            launch.query,
            cache.key,
            cache.value,
            cache.fixup.into(),
            out,
            sinks.into(),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            launch.mask.into(),
            launch.distance_bias.into(),
            launch.lengths,
            launch.query_count,
            launch.key_count,
            launch.scale,
            launch.launcher.partitioning_arg(),
            launch.microkernel,
            launch.shape,
            launch.visibility,
            launch.kernel_elements,
        );
    }
}
