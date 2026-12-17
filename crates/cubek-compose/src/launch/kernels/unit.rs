//! Unit-scope composition launch function ([`unit_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Semiring};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::KernelOperands;

/// Runs a unit-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand input tile tensor bound through `partitioning`; overhanging
///   coordinates are masked by its launcher spec.
/// - `operands.in1`: right-hand input tile tensor (plain or slab-stacked) bound through
///   `partitioning`; overhanging coordinates are masked by its launcher spec.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, with overhanging writes masked by its spec.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn unit_composition_kernel<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    O: Destination,
>(
    operands: &KernelOperands,
    dest: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let node_count = comptime!(blueprint.composition.nodes.len());

    #[unroll]
    for node_index in 0..node_count {
        let maybe_registers = comptime!(blueprint.unit_registers_at(node_index));
        run_optional_unit_registers::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_registers,
        );
        let maybe_whole_k = comptime!(blueprint.unit_whole_k_at(node_index));
        run_optional_unit_whole_k::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_whole_k,
        );
    }

    served.finish();
}

#[cube]
fn run_optional_unit_registers<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<UnitRegistersMatmulMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);
        let c = served.tile();

        for plane in partitioning {
            for unit in plane {
                let (c, a, b) = (c.at(&unit), a.at(&unit), b.at(&unit));
                let mut sum = c.register_accumulator::<EA>(
                    &a,
                    &b,
                    microkernel.drained_software_matmul(),
                    Semiring::SumProd,
                );

                sum.zero();
                for step in unit.walk_within(&b) {
                    microkernel.runtime().matmul(&step, &sum, &a, &b);
                }

                sum.consumed_by::<D>(served, &unit);
            }
        }
    }
}

#[cube]
fn run_optional_unit_whole_k<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<UnitRegistersMatmulMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);
        let c = served.tile();

        for plane in partitioning {
            for unit in plane {
                let (c, a, b) = (c.at(&unit), a.at(&unit), b.at(&unit));
                let mut sum = c.register_accumulator::<EA>(
                    &a,
                    &b,
                    microkernel.software_matmul(),
                    Semiring::SumProd,
                );

                sum.zero();
                for step in &unit {
                    microkernel.runtime().matmul(&step, &sum, &a, &b);
                }

                sum.consumed_by::<D>(served, &unit);
            }
        }
    }
}
