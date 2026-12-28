//! Unit-scope composition launch function ([`unit_composition_kernel`]).

use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Partitioning, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::fft::unit::UnitFftMicrokernel;
use cubek_microkernel::map::QuantCodecKind;
use cubek_microkernel::map::unit::{
    UnitIndexComposeMicrokernel, UnitMapMicrokernel, UnitMapMode, UnitStridedCastMicrokernel,
};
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
    AttentionMicrokernel, ContractMicrokernel, DomainTransformMicrokernel, MapMicrokernel,
    MicrokernelNode, ReduceMicrokernel,
};
use crate::routines::attention::{
    run_unit_attention, run_unit_block_pages, run_unit_convert_query,
};
use crate::routines::attention_backward::run_unit_attention_backward;
use crate::routines::dual_contract::{elem_type_of, execute_unit_dual_contract};
use crate::routines::dual_contract_grad::execute_unit_dual_grad;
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
#[cube(launch_unchecked, address_type = "dynamic")]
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
            MicrokernelNode::Contract(ContractMicrokernel::UnitDual(node)) => {
                execute_unit_dual_contract::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    *node,
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::UnitDualGrad(node)) => {
                execute_unit_dual_grad::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    *node,
                );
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
                let (dim, items_per_unit) = comptime!({
                    let p = blueprint.partitioning();
                    let d = p.space().dimension_at(0);
                    (d, p.box_of(ComputeScope::Unit).extent(d))
                });
                run_unit_map::<E, O::Served<E>>(
                    operands,
                    &served,
                    raw_outputs,
                    &partitioning,
                    *microkernel,
                    dim,
                    items_per_unit,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::UnitStridedCast(_)) => {
                run_unit_strided_cast::<EL, E>(operands, raw_outputs, &partitioning);
            }
            MicrokernelNode::Map(MapMicrokernel::UnitIndexCompose(_)) => {
                run_unit_index_compose(operands, raw_outputs, &partitioning);
            }
            MicrokernelNode::DomainTransform(domain) =>
            {
                #[allow(clippy::single_match)]
                match *domain {
                    DomainTransformMicrokernel::UnitFft(microkernel) => {
                        let (work_dim, items_per_unit) = comptime!({
                            let p = blueprint.partitioning();
                            let d = p.space().dimension_at(0);
                            (d, p.box_of(ComputeScope::Unit).extent(d))
                        });
                        run_unit_fft(
                            operands,
                            raw_outputs,
                            &partitioning,
                            microkernel,
                            work_dim,
                            items_per_unit,
                        );
                    }
                    DomainTransformMicrokernel::CubeFft(_) => {}
                }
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
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
) {
    match microkernel.mode() {
        UnitMapMode::Generate(_) => {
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
        UnitMapMode::Codec(QuantCodecKind::Quantize {
            scheme,
            has_coarser,
        }) => {
            run_unit_quantize(
                operands,
                raw_outputs,
                partitioning,
                microkernel,
                scheme,
                has_coarser,
                dim,
                items_per_unit,
            );
        }
        UnitMapMode::Codec(QuantCodecKind::Dequantize {
            scheme,
            has_coarser,
        }) => {
            run_unit_dequantize(
                operands,
                raw_outputs,
                partitioning,
                microkernel,
                scheme,
                has_coarser,
                dim,
                items_per_unit,
            );
        }
    }
}

#[cube]
fn run_unit_quantize(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
    #[comptime] scheme: QuantScheme,
    #[comptime] has_coarser: bool,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
) {
    let raw_in = operands.raw_input0();
    let raw_scale_in = operands.raw_input1();
    let raw = raw_outputs.as_mut().unwrap();
    let define!(F) = raw_in.element();
    let size!(N) = raw_in.vector_size();
    let in_rank = raw_in.rank();
    let in_contiguous = raw_in.is_contiguous();

    let define!(Q) = raw.raw0.as_ref().unwrap().element();
    let out_rank = raw.raw0.as_ref().unwrap().rank();
    let out_contiguous = raw.raw0.as_ref().unwrap().is_contiguous();
    let define!(FS) = raw.raw1.as_ref().unwrap().element();

    let range_min = operands.f32_scalar_at(0usize);
    let range_max = operands.f32_scalar_at(1usize);

    let input = raw_in.as_tensor::<Vector<F, N>>();
    let scale = raw_scale_in.as_tensor::<F>();
    let mut out_scale = raw.raw1.as_mut().unwrap().as_owned::<FS>();
    let coarser: ComptimeOption<&Tensor<f32>> = if has_coarser {
        ComptimeOption::new_Some(operands.raw_input2().as_tensor::<f32>())
    } else {
        ComptimeOption::new_None()
    };

    match scheme.store {
        QuantStore::Native => {
            let mut output = raw.raw0.as_mut().unwrap().as_owned::<Vector<Q, N>>();
            if has_coarser {
                let mut out_coarser = raw.raw2.as_mut().unwrap().as_owned::<f32>();
                microkernel.runtime().map_quantize_native::<F, N, FS, Q>(
                    partitioning,
                    input,
                    scale,
                    &coarser,
                    &mut output,
                    &mut out_scale,
                    ComptimeOption::new_Some(&mut out_coarser),
                    range_min,
                    range_max,
                    dim,
                    items_per_unit,
                    in_rank,
                    in_contiguous,
                    out_contiguous,
                );
            } else {
                microkernel.runtime().map_quantize_native::<F, N, FS, Q>(
                    partitioning,
                    input,
                    scale,
                    &coarser,
                    &mut output,
                    &mut out_scale,
                    ComptimeOption::new_None(),
                    range_min,
                    range_max,
                    dim,
                    items_per_unit,
                    in_rank,
                    in_contiguous,
                    out_contiguous,
                );
            }
        }
        QuantStore::PackedU32(_) => {
            let mut output = raw.raw0.as_mut().unwrap().as_owned::<Q>();
            if has_coarser {
                let mut out_coarser = raw.raw2.as_mut().unwrap().as_owned::<f32>();
                microkernel.runtime().map_quantize_packed::<F, N, FS, Q>(
                    partitioning,
                    input,
                    scale,
                    &coarser,
                    &mut output,
                    &mut out_scale,
                    ComptimeOption::new_Some(&mut out_coarser),
                    range_min,
                    range_max,
                    dim,
                    items_per_unit,
                    in_rank,
                    in_contiguous,
                    out_rank,
                    out_contiguous,
                );
            } else {
                microkernel.runtime().map_quantize_packed::<F, N, FS, Q>(
                    partitioning,
                    input,
                    scale,
                    &coarser,
                    &mut output,
                    &mut out_scale,
                    ComptimeOption::new_None(),
                    range_min,
                    range_max,
                    dim,
                    items_per_unit,
                    in_rank,
                    in_contiguous,
                    out_rank,
                    out_contiguous,
                );
            }
        }
        QuantStore::PackedNative(_) => {}
    }
}

#[cube]
fn run_unit_dequantize(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
    #[comptime] scheme: QuantScheme,
    #[comptime] has_coarser: bool,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
) {
    let raw_in = operands.raw_input0();
    let raw_scale = operands.raw_input1();
    let raw = raw_outputs.as_mut().unwrap();
    let define!(Q) = raw_in.element();
    let in_vec = raw_in.vector_size();
    let size!(NQ) = in_vec;
    let in_rank = raw_in.rank();
    let in_contiguous = raw_in.is_contiguous();

    let define!(FS) = raw_scale.element();
    let define!(F) = raw.raw0.as_ref().unwrap().element();
    let out_vec = raw.raw0.as_ref().unwrap().vector_size();
    let size!(NF) = out_vec;
    let out_rank = raw.raw0.as_ref().unwrap().rank();
    let out_contiguous = raw.raw0.as_ref().unwrap().is_contiguous();

    let scale = raw_scale.as_tensor::<FS>();
    let coarser: ComptimeOption<&Tensor<f32>> = if has_coarser {
        ComptimeOption::new_Some(operands.raw_input2().as_tensor::<f32>())
    } else {
        ComptimeOption::new_None()
    };

    match scheme.store {
        QuantStore::Native => {
            comptime!(assert_eq!(
                in_vec, out_vec,
                "native unit dequantize requires matching input and output vector widths"
            ));
            let input = raw_in.as_tensor::<Vector<Q, NF>>();
            let mut output = raw.raw0.as_mut().unwrap().as_owned::<Vector<F, NF>>();
            microkernel.runtime().map_dequantize_native::<F, NF, FS, Q>(
                partitioning,
                input,
                scale,
                &coarser,
                &mut output,
                dim,
                items_per_unit,
                out_rank,
                in_contiguous,
                out_contiguous,
            );
        }
        QuantStore::PackedU32(_) => {
            let input = raw_in.as_tensor::<Vector<Q, NQ>>();
            let mut output = raw.raw0.as_mut().unwrap().as_owned::<Vector<F, NF>>();
            microkernel
                .runtime()
                .map_dequantize_packed::<F, NF, FS, Q, NQ>(
                    partitioning,
                    input,
                    scale,
                    &coarser,
                    &mut output,
                    dim,
                    items_per_unit,
                    in_rank,
                    in_contiguous,
                    out_rank,
                    out_contiguous,
                );
        }
        QuantStore::PackedNative(_) => {}
    }
}

#[cube]
fn run_unit_strided_cast<ES: Numeric, ED: Numeric>(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
) {
    let define!(Src) = elem_type_of::<ES>();
    let define!(Dst) = elem_type_of::<ED>();
    let src = operands.raw_input0().as_tensor::<Src>();
    let mut dst = raw_outputs
        .as_mut()
        .unwrap()
        .raw0
        .as_mut()
        .unwrap()
        .as_owned::<Dst>();
    let elements = operands.u32_scalar(0usize) as usize;
    run_unit_strided_cast_loop::<Src, Dst>(src, &mut dst, elements, partitioning);
}

#[cube]
fn run_unit_strided_cast_loop<Src: Float, Dst: Float>(
    src: &Tensor<Src>,
    dst: &mut Tensor<Dst>,
    elements: usize,
    partitioning: &Partitioning,
) {
    let dim = comptime!(Dimension(0));
    for unit in partitioning {
        let element = unit.origin(dim);
        if element < elements {
            UnitStridedCastMicrokernel::strided_cast::<Src, Dst>(src, dst, element);
        }
    }
}

#[cube]
fn run_unit_index_compose(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
) {
    let dim = comptime!(Dimension(0));
    let blocks = operands.raw_input0().as_tensor::<u32>();
    let pages = operands.raw_input1().as_tensor::<u32>();
    let mut out = raw_outputs
        .as_mut()
        .unwrap()
        .raw0
        .as_mut()
        .unwrap()
        .as_owned::<u32>();
    let listed = operands.u32_scalar(0usize);
    let page_blocks = operands.u32_scalar(2usize);
    let last_page = operands.u32_scalar(3usize);
    let total = out.len();

    if operands.has_divmod0() {
        let blocks_per_page = operands.divmod0();
        for unit in partitioning {
            let entry = unit.origin(dim);
            if entry < total {
                let entry_u32 = entry as u32;
                let sequence = (entry_u32 / listed) as usize;
                let slot = (entry_u32 % listed) as usize;
                UnitIndexComposeMicrokernel::index_compose(
                    blocks,
                    pages,
                    &mut out,
                    sequence,
                    slot,
                    blocks_per_page,
                    page_blocks,
                    last_page,
                );
            }
        }
    } else {
        let blocks_per_page = operands.u32_scalar(1usize);
        for unit in partitioning {
            let entry = unit.origin(dim);
            if entry < total {
                let entry_u32 = entry as u32;
                let sequence = (entry_u32 / listed) as usize;
                let slot = (entry_u32 % listed) as usize;
                let block = blocks[sequence * blocks.stride(0) + slot * blocks.stride(1)];
                let column = ((block / blocks_per_page) as usize).min(pages.shape(1) - 1);
                let within = block % blocks_per_page;
                let page =
                    pages[sequence * pages.stride(0) + column * pages.stride(1)].min(last_page);
                let at = sequence * out.stride(0) + slot * out.stride(1);
                out[at] = page * page_blocks + within;
            }
        }
    }
}

#[cube]
fn run_unit_fft(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitFftMicrokernel,
    #[comptime] work_dim: Dimension,
    #[comptime] items_per_unit: usize,
) {
    let raw = raw_outputs.as_mut().unwrap();
    let define!(F) = raw.raw0.as_ref().unwrap().element();
    let rank = raw.raw0.as_ref().unwrap().rank();
    let has_in1 = microkernel.has_input1();
    let has_out1 = microkernel.has_output1();

    let in0 = operands.raw_input0().as_tensor::<F>();
    let in1: ComptimeOption<&Tensor<F>> = if has_in1 {
        ComptimeOption::new_Some(operands.raw_input1().as_tensor::<F>())
    } else {
        ComptimeOption::new_None()
    };
    let total = operands.u32_scalar(0usize);
    let param0 = operands.u32_scalar(1usize);
    let param1 = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar_at(0usize);

    let mut out0 = raw.raw0.as_mut().unwrap().as_owned::<F>();
    if has_out1 {
        let mut out1 = raw.raw1.as_mut().unwrap().as_owned::<F>();
        microkernel.runtime().fft::<F>(
            partitioning,
            in0,
            &in1,
            &mut out0,
            ComptimeOption::new_Some(&mut out1),
            total,
            param0,
            param1,
            scale,
            work_dim,
            items_per_unit,
            rank,
        );
    } else {
        microkernel.runtime().fft::<F>(
            partitioning,
            in0,
            &in1,
            &mut out0,
            ComptimeOption::new_None(),
            total,
            param0,
            param1,
            scale,
            work_dim,
            items_per_unit,
            rank,
        );
    }
}
