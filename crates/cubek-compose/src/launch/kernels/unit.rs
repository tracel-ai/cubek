//! Unit-scope composition launch function ([`unit_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::{Partitioning, Semiring, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::attention::{
    run_optional_unit_attention, run_optional_unit_block_pages, run_optional_unit_convert_query,
};
use crate::launch::kernels::attention_backward::run_optional_unit_attention_backward;
use crate::launch::kernels::reduce_input::serve_reduce_input;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;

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
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, with overhanging writes masked by its spec.
/// - `aux_out`: optional auxiliary writable output tensor (such as reduction indices).
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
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
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    dest: &mut O::Arg<E>,
    aux_out: ComptimeOption<&mut TileTensor<'static>>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out.map(|tensor| tensor.tile_mut(&partitioning));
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
        let maybe_reduce = comptime!(blueprint.unit_reduce_at(node_index));
        run_optional_unit_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
            operands,
            unbound_in,
            &served,
            &aux0,
            &partitioning,
            maybe_reduce,
        );
        let maybe_zero = comptime!(blueprint.unit_zero_at(node_index));
        run_optional_unit_zero::<O::Served<E>>(&served, &partitioning, maybe_zero);
        let is_block_pages = comptime!(blueprint.is_unit_block_pages_at(node_index));
        run_optional_unit_block_pages(operands, raw_outputs, &partitioning, is_block_pages);
        let is_convert_query = comptime!(blueprint.is_unit_convert_query_at(node_index));
        run_optional_unit_convert_query::<EL, E>(
            operands,
            raw_outputs,
            &partitioning,
            is_convert_query,
        );
        let maybe_attention = comptime!(blueprint.unit_attention_at(node_index));
        run_optional_unit_attention::<EA, O::Served<E>>(
            operands,
            &served,
            &aux0,
            &partitioning,
            maybe_attention,
        );
        let maybe_bwd = comptime!(blueprint.attention_backward_at(node_index));
        run_optional_unit_attention_backward::<EA, O::Served<E>>(
            operands,
            &served,
            &aux0,
            &partitioning,
            maybe_bwd,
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

#[cube]
fn run_optional_unit_reduce<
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
    #[comptime] maybe_microkernel: Option<UnitDirectReduceMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let item = comptime!(microkernel.item());
        let size!(K) = comptime!(item.operation.written_per_row());
        let carrier = comptime!(item.operation.carrier());
        let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
        let o = served.tile();

        if comptime!(matches!(carrier, ReduceCarrier::Values)) {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::Indexed)) {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopK { .. })) {
            run_unit_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopValues { .. })) {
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
                &indices.clone().map(|idx| idx.at(&unit)),
            );
    }
}

#[cube]
fn run_optional_unit_zero<D: ServedDestination>(
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<UnitDirectZeroMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let o = served.tile();
        for unit in partitioning {
            let mut cells = o.at(&unit);
            microkernel.runtime().zero(&mut cells);
        }
    }
}
