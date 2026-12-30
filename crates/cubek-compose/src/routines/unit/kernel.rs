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
use crate::launch::raw0_owned;
use crate::planning::{
    ContractMicrokernel, DomainTransformMicrokernel, MapMicrokernel, MicrokernelNode,
    ReduceMicrokernel,
};
use crate::routines::dual_contract::{elem_type_of, execute_unit_dual_contract};
use crate::routines::dual_contract_grad::execute_unit_dual_grad;
use crate::routines::reduce_input::serve_reduce_input;

/// Sole 1-D work dimension for flat unit-scope helper kernels (`strided_cast`, `index_compose`).
const HELPER_1D_DIM: Dimension = Dimension(0);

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
///   `raw_in0..raw_in2`, `bound`, `divmod0`, `u32_scalars`, `f32_scalars`).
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
                run_unit_matmul::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    false,
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(microkernel)) => {
                run_unit_matmul::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    true,
                );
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
                run_unit_map::<E, O::Served<E>>(
                    operands,
                    &served,
                    raw_outputs,
                    &partitioning,
                    blueprint.clone(),
                    *microkernel,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::UnitStridedCast(_)) => {
                run_unit_strided_cast::<EL, E>(operands, raw_outputs, &partitioning);
            }
            MicrokernelNode::Map(MapMicrokernel::UnitIndexCompose(_)) => {
                run_unit_index_compose(operands, raw_outputs, &partitioning);
            }
            MicrokernelNode::DomainTransform(domain) => {
                run_unit_domain_transform(
                    operands,
                    raw_outputs,
                    &partitioning,
                    blueprint.clone(),
                    *domain,
                );
            }
            _ => {}
        }
    }

    served.finish();
}

fn unit_software_matmul(
    microkernel: UnitRegistersMatmulMicrokernel,
    whole_k: bool,
) -> cubecl::tile::SoftwareMatmul {
    if whole_k {
        microkernel.software_matmul()
    } else {
        microkernel.drained_software_matmul()
    }
}

#[cube]
fn run_unit_matmul<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitRegistersMatmulMicrokernel,
    #[comptime] whole_k: bool,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);
    let c = served.tile();
    let matmul = comptime!(unit_software_matmul(microkernel, whole_k));

    for plane in partitioning {
        for unit in plane {
            let c_unit = c.at(&unit);
            let a_unit = a.at(&unit);
            let b_unit = b.at(&unit);
            let mut sum =
                c_unit.register_accumulator::<EA>(&a_unit, &b_unit, matmul, Semiring::SumProd);

            sum.zero();
            let steps = if whole_k {
                unit.walk()
            } else {
                unit.walk_within(&b_unit)
            };
            for step in steps {
                microkernel.runtime().matmul(&step, &sum, &a_unit, &b_unit);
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

fn unit_work_dim(blueprint: &CompositionBlueprint) -> (Dimension, usize) {
    let partitioning = blueprint.partitioning();
    let dim = partitioning.space().dimension_at(0);
    (dim, partitioning.box_of(ComputeScope::Unit).extent(dim))
}

#[cube]
fn run_unit_domain_transform(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] domain: DomainTransformMicrokernel,
) {
    #[allow(clippy::single_match)]
    match domain {
        DomainTransformMicrokernel::UnitFft(microkernel) => {
            run_unit_fft(operands, raw_outputs, partitioning, blueprint, microkernel);
        }
        DomainTransformMicrokernel::CubeFft(_) => {}
    }
}

#[cube]
fn run_unit_map<E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: UnitMapMicrokernel,
) {
    let (dim, items_per_unit) = comptime!(unit_work_dim(&blueprint));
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

    let raw0 = raw.raw0_ref();
    let define!(Q) = raw0.element();
    let out_rank = raw0.rank();
    let out_contiguous = raw0.is_contiguous();
    let define!(FS) = raw.raw1_ref().element();

    let range_min = operands.f32_scalar_at(0usize);
    let range_max = operands.f32_scalar_at(1usize);
    let input = raw_in.as_tensor::<Vector<F, N>>();
    let scale = raw_scale_in.as_tensor::<F>();
    let mut out_scale = raw.raw1_owned::<FS>();
    let coarser = operands.optional_raw_tensor::<f32>(2usize, has_coarser);

    match scheme.store {
        QuantStore::Native => run_unit_quantize_native::<F, N, FS, Q>(
            partitioning,
            microkernel,
            input,
            scale,
            &coarser,
            raw,
            &mut out_scale,
            has_coarser,
            range_min,
            range_max,
            dim,
            items_per_unit,
            in_rank,
            in_contiguous,
            out_contiguous,
        ),
        QuantStore::PackedU32(_) => run_unit_quantize_packed::<F, N, FS, Q>(
            partitioning,
            microkernel,
            input,
            scale,
            &coarser,
            raw,
            &mut out_scale,
            has_coarser,
            range_min,
            range_max,
            dim,
            items_per_unit,
            in_rank,
            in_contiguous,
            out_rank,
            out_contiguous,
        ),
        QuantStore::PackedNative(_) => {}
    }
}

#[cube]
fn run_unit_quantize_native<F: Float, N: Size, FS: Numeric, Q: Numeric>(
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    raw: &mut RawOutputs,
    out_scale: &mut Tensor<FS>,
    #[comptime] has_coarser: bool,
    range_min: f32,
    range_max: f32,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] in_rank: usize,
    #[comptime] in_contiguous: bool,
    #[comptime] out_contiguous: bool,
) {
    let mut output = raw.raw0_owned::<Vector<Q, N>>();
    let runtime = microkernel.runtime();
    if has_coarser {
        let mut out_coarser = raw.raw2_owned::<f32>();
        runtime.map_quantize_native::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            &mut output,
            out_scale,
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
        runtime.map_quantize_native::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            &mut output,
            out_scale,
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

#[cube]
fn run_unit_quantize_packed<F: Float, N: Size, FS: Numeric, Q: Int>(
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitMapMicrokernel,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    raw: &mut RawOutputs,
    out_scale: &mut Tensor<FS>,
    #[comptime] has_coarser: bool,
    range_min: f32,
    range_max: f32,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] in_rank: usize,
    #[comptime] in_contiguous: bool,
    #[comptime] out_rank: usize,
    #[comptime] out_contiguous: bool,
) {
    let mut output = raw.raw0_owned::<Q>();
    let runtime = microkernel.runtime();
    if has_coarser {
        let mut out_coarser = raw.raw2_owned::<f32>();
        runtime.map_quantize_packed::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            &mut output,
            out_scale,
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
        runtime.map_quantize_packed::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            &mut output,
            out_scale,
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
    let raw0 = raw.raw0_ref();
    let define!(F) = raw0.element();
    let out_vec = raw0.vector_size();
    let size!(NF) = out_vec;
    let out_rank = raw0.rank();
    let out_contiguous = raw0.is_contiguous();

    let scale = raw_scale.as_tensor::<FS>();
    let coarser = operands.optional_raw_tensor::<f32>(2usize, has_coarser);
    let mut output = raw.raw0_owned::<Vector<F, NF>>();

    match scheme.store {
        QuantStore::Native => {
            comptime!(assert_eq!(
                in_vec, out_vec,
                "native unit dequantize requires matching input and output vector widths"
            ));
            let input = raw_in.as_tensor::<Vector<Q, NF>>();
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
    let mut dst = raw0_owned::<Dst>(raw_outputs);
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
    for unit in partitioning {
        let element = unit.origin(HELPER_1D_DIM);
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
    let blocks = operands.raw_input0().as_tensor::<u32>();
    let pages = operands.raw_input1().as_tensor::<u32>();
    let mut out = raw0_owned::<u32>(raw_outputs);
    let listed = operands.u32_scalar(0usize);
    let page_blocks = operands.u32_scalar(2usize);
    let last_page = operands.u32_scalar(3usize);
    let total = out.len();

    for unit in partitioning {
        let entry = unit.origin(HELPER_1D_DIM);
        if entry < total {
            let entry_u32 = entry as u32;
            let sequence = (entry_u32 / listed) as usize;
            let slot = (entry_u32 % listed) as usize;
            index_compose_entry(
                operands,
                blocks,
                pages,
                &mut out,
                sequence,
                slot,
                page_blocks,
                last_page,
            );
        }
    }
}

#[cube]
fn index_compose_entry(
    operands: &KernelOperands,
    blocks: &Tensor<u32>,
    pages: &Tensor<u32>,
    out: &mut Tensor<u32>,
    sequence: usize,
    slot: usize,
    page_blocks: u32,
    last_page: u32,
) {
    if operands.has_divmod0() {
        UnitIndexComposeMicrokernel::index_compose(
            blocks,
            pages,
            out,
            sequence,
            slot,
            operands.divmod0(),
            page_blocks,
            last_page,
        );
    } else {
        UnitIndexComposeMicrokernel::index_compose_plain(
            blocks,
            pages,
            out,
            sequence,
            slot,
            operands.u32_scalar(1usize),
            page_blocks,
            last_page,
        );
    }
}

#[cube]
fn run_unit_fft(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: UnitFftMicrokernel,
) {
    let (work_dim, items_per_unit) = comptime!(unit_work_dim(&blueprint));
    let raw = raw_outputs.as_mut().unwrap();
    let raw0 = raw.raw0_ref();
    let define!(F) = raw0.element();
    let rank = raw0.rank();

    let in0 = operands.raw_input0().as_tensor::<F>();
    let in1 = operands.optional_raw_tensor::<F>(1usize, microkernel.has_input1());
    let total = operands.u32_scalar(0usize);
    let param0 = operands.u32_scalar(1usize);
    let param1 = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar_at(0usize);

    let mut out0 = raw.raw0_owned::<F>();
    let runtime = microkernel.runtime();
    if microkernel.has_output1() {
        let mut out1 = raw.raw1_owned::<F>();
        runtime.fft::<F>(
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
        runtime.fft::<F>(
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
