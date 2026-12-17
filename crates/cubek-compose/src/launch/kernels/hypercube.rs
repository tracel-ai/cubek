//! Hypercube-scope composition launch function ([`hypercube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::KernelOperands;

/// Runs a hypercube-scope [`CompositionBlueprint`] over `operands`, coordinating split reduction
/// partials through `slots` and `arrivals` and delivering each completed output tile through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes. Cubes
/// whose run touches no tile execute zero iterations and skip incrementing `arrivals`.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand input tile tensor (buffer or TMA descriptor) bound through
///   `partitioning`.
/// - `operands.in1`: right-hand input tile tensor (buffer or TMA descriptor) bound through
///   `partitioning`.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, `slots`, or `arrivals`.
/// - `slots`: caller-owned scratch partial-sum tile tensor sized to at least the partitioning's
///   arrival slots in `EA`.
/// - `arrivals`: caller-owned zero-initialized `Atomic<u32>` slice sized to at least the
///   partitioning's arrival counters; passed directly because atomic slices are `!Sized`.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, and unsized atomic arrivals are passed directly"
)]
#[cube(launch_unchecked)]
pub fn hypercube_composition_kernel<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    O: Destination,
>(
    operands: &KernelOperands,
    dest: &mut O::Arg<E>,
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let node_count = comptime!(blueprint.composition.nodes.len());

    #[unroll]
    for node_index in 0..node_count {
        let maybe_walk = comptime!(blueprint.hypercube_staged_at(node_index));
        let storage = comptime!(blueprint.storage.clone());
        run_optional_hypercube_staged::<EA, VO, O::Served<E>>(
            operands,
            &served,
            slots,
            arrivals,
            &partitioning,
            maybe_walk,
            storage,
        );
    }

    served.finish();
}

#[cube]
fn run_optional_hypercube_staged<EA: Numeric, VO: Size, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] maybe_walk: Option<HypercubeStagedMatmulResolved>,
    #[comptime] storage: StageStorage,
) {
    if comptime!(maybe_walk.is_some()) {
        let walk = comptime!(maybe_walk.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);

        let stages = comptime!(partitioning.levels()[1].clone());
        let portion = partitioning.walk().portion(stages.clone());

        for i in 0..portion.touched() {
            let tile = portion.region(i);
            let (from, steps) = portion.nth_steps(i);

            let merge = slots.last_arrival::<VO>(partitioning, &portion, i, arrivals);
            walk.runtime().matmul::<EA, D>(
                tile.over(&stages).range(from, steps),
                &a.at(&tile),
                &b.at(&tile),
                merge,
                served,
                storage.clone(),
            );
        }
    }
}
