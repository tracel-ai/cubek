use super::kernel::{
    hypercube_last_arrival_shuffle_attention_kernel,
    hypercube_last_arrival_shuffle_attention_packed_kernel,
};
use crate::kernels::{
    AttentionArrivingSlots, AttentionBinder, AttentionCacheBinding, AttentionRoutine,
    AttentionRoutineProblem, AttentionTensors, AttentionWorkspaceArgs, AttentionWorkspaceSlots,
    HypercubeMerge, HypercubeShuffleAttentionRoutine, HypercubeShuffleAttentionRoutineBlueprint,
    HypercubeShuffleAttentionRoutineSettings, HypercubeShuffleLaunch, HypercubeShuffleMerge,
    PackedCacheBinding,
};
use cubecl::prelude::BufferArg;
use cubecl::tile::launch::Decline;
use cubecl::tile::{StageStorage, TileTensorLaunch};
use cubek_microkernel::attention::hypercube::HypercubeAttentionMicrokernel;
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
}

impl AttentionRoutine<HypercubeAttentionMicrokernel, StageStorage>
    for HypercubeLastArrivalShuffleAttentionRoutine
{
    type Kept = AttentionArrivingSlots;

    /// A slot for each cube sharing a box, for every query, and a counter for every box of the
    /// cube's queries.
    fn workspace_slots(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
    ) -> AttentionWorkspaceSlots {
        Self::slots(problem, blueprint)
    }

    fn carve(
        binder: &AttentionBinder,
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
    ) -> Result<AttentionArrivingSlots, Decline> {
        binder.arriving(
            Self::slots_shape(problem, blueprint).slots.splits,
            blueprint.microkernel.cube.seq_q(),
        )
    }

    /// Every cube leaving its partial in its slot and counting itself in at its box, the last of a
    /// box's cubes merging the box. The keys and values are tiles, or a packed cache decoded as
    /// the planes read it.
    fn bind<'a>(
        tensors: &'a AttentionTensors,
        args: AttentionWorkspaceArgs<AttentionArrivingSlots>,
        blueprint: HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let binding = AttentionBinder::new(tensors).bind(&blueprint, &grid, &args.query)?;
        let shape = Self::slots_shape(tensors.problem(), &blueprint);
        let slots = args.kept.partials.to_args();
        let arrivals = args.kept.to_arrivals_arg();
        let (launch, cache) =
            HypercubeShuffleLaunch::new(tensors, binding, &blueprint, grid, shape, slots);
        Ok(move || match cache {
            AttentionCacheBinding::Tiles { key, value } => {
                arrive_over_tiles(tensors, launch, key, value, arrivals)
            }
            AttentionCacheBinding::Packed(cache) => {
                arrive_over_packed(tensors, launch, cache, arrivals)
            }
        })
    }
}

/// `launch` over keys and values bound as tiles, its cubes counting themselves in at `arrivals`.
fn arrive_over_tiles(
    tensors: &AttentionTensors,
    launch: HypercubeShuffleLaunch,
    key: TileTensorLaunch,
    value: TileTensorLaunch,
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
            AttentionBinder::new(tensors).out_arg(),
            AttentionBinder::new(tensors).logsumexp_arg().into(),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            launch.mask.into(),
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
/// themselves in at `arrivals`.
fn arrive_over_packed(
    tensors: &AttentionTensors,
    launch: HypercubeShuffleLaunch,
    cache: PackedCacheBinding,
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
            AttentionBinder::new(tensors).out_arg(),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            launch.mask.into(),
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
