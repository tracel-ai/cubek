//! Unit-scope composition launch function ([`unit_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::{Partitioning, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::map::unit::{UnitMapMicrokernel, UnitMapMode};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::row_reduce::window_optional;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    AttentionMicrokernel, ContractMicrokernel, MapMicrokernel, MicrokernelNode, ReduceMicrokernel,
};
use crate::routines::attention::{
    run_unit_attention, run_unit_block_pages, run_unit_convert_query,
};
use crate::routines::attention_backward::run_unit_attention_backward;
use crate::routines::reduce_input::serve_reduce_input;

/// Runs a unit-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand or primary input tile tensor bound through `partitioning`;
///   overhanging coordinates are masked by its launcher spec.
/// - `operands.in1`: right-hand input tile tensor (plain or slab-stacked) bound through
///   `partitioning`; overhanging coordinates are masked by its launcher spec.
/// - `operands.f32_scalar`, `operands.u32_scalar0`, `operands.u32_scalar1`, `operands.extra`:
///   optional runtime scalar leaves and boxed extended operand bundle (`in2..in5`,
///   `raw_in0..raw_in1`, `u32_scalars`).
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, with overhanging writes masked by its spec.
/// - `aux_out`: optional auxiliary writable output tensor (such as reduction indices).
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::needless_range_loop,
    reason = "each element is defined from its operand at launch, and the cube macro unrolls indexed node loops"
)]
#[cube(launch_unchecked)]
pub fn unit_composition_kernel<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    O: Destination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    dest: &mut O::Arg<E>,
    aux_out: ComptimeOption<&mut BoxedTileTensor>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out.map(|tensor| tensor.tile_mut(&partitioning));
    let node_count = blueprint.step_count();

    #[unroll]
    for node_index in 0..node_count {
        match blueprint.step_at(node_index) {
            MicrokernelNode::Contract(ContractMicrokernel::UnitRegisters(microkernel)) => {
                run_unit_registers::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(microkernel)) => {
                run_unit_whole_k::<EA, O::Served<E>>(operands, &served, &partitioning, microkernel);
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(microkernel)) => {
                run_unit_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::UnitZero(microkernel)) => {
                run_unit_zero::<O::Served<E>>(&served, &partitioning, microkernel);
            }
            MicrokernelNode::Map(MapMicrokernel::Unit(microkernel)) => {
                run_unit_map::<E, O::Served<E>>(operands, &served, &partitioning, *microkernel);
            }
            MicrokernelNode::Attention(attention) => match *attention {
                AttentionMicrokernel::Unit {
                    microkernel,
                    visibility,
                } => {
                    run_unit_attention::<EA, O::Served<E>>(
                        operands,
                        &served,
                        &aux0,
                        &partitioning,
                        microkernel,
                        visibility,
                    );
                }
                AttentionMicrokernel::UnitBlockPages => {
                    run_unit_block_pages(operands, raw_outputs, &partitioning);
                }
                AttentionMicrokernel::UnitConvertQuery => {
                    run_unit_convert_query::<EL, E>(operands, raw_outputs, &partitioning);
                }
                _ => {}
            },
            MicrokernelNode::AttentionBackward(node) => {
                run_unit_attention_backward::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    *node,
                );
            }
            _ => {}
        }
    }

    served.finish();
}

#[cube]
fn run_unit_registers<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitRegistersMatmulMicrokernel,
) {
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

#[cube]
fn run_unit_whole_k<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitRegistersMatmulMicrokernel,
) {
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

#[cube]
fn run_unit_reduce<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    D: ServedDestination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    served: &D,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitDirectReduceMicrokernel,
) {
    let item = microkernel.item();
    let size!(K) = item.operation.written_per_row();
    let carrier = item.operation.carrier();
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();

    match carrier {
        ReduceCarrier::Values => {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::Indexed => {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopK { .. } => {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopValues { .. } => {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, TopValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
    }
}

#[cube]
fn run_unit_reduce_carrier<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    #[comptime] microkernel: UnitDirectReduceMicrokernel,
    x: &Tile,
    o: &Tile,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
) {
    for unit in partitioning {
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, F::Carrier<Acc, N, K>>(
                &x.at(&unit),
                &mut o.at(&unit),
                &window_optional(indices, &unit),
            );
    }
}

#[cube]
fn run_unit_zero<D: ServedDestination>(
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitDirectZeroMicrokernel,
) {
    let o = served.tile();
    for unit in partitioning {
        let mut cells = o.at(&unit);
        microkernel.runtime().zero(&mut cells);
    }
}

#[cube]
fn run_unit_map<E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
) {
    match comptime!(microkernel.mode()) {
        UnitMapMode::Generate(_) => {
            let dim = comptime!(partitioning.space().dimension_at(0));
            let param0 = operands.f32_scalar_at(0usize);
            let param1 = operands.f32_scalar_at(1usize);
            let seed0 = operands.u32_scalar(0usize);
            let seed1 = operands.u32_scalar(1usize);
            let seed2 = operands.u32_scalar(2usize);
            let seed3 = operands.u32_scalar(3usize);
            let o = served.tile();
            for unit in partitioning {
                let mut run = o.at(&unit);
                microkernel.runtime().map_generate::<E>(
                    &unit, &mut run, dim, param0, param1, seed0, seed1, seed2, seed3,
                );
            }
        }
        UnitMapMode::Codec(_) => {}
    }
}
