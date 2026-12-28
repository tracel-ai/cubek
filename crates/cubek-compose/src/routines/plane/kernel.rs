//! Plane-scope composition launch function ([`plane_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::{Dimension, Partitioning, Region, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::map::plane::{PlaneCopyCastMicrokernel, PlaneMapMicrokernel};
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::{BiasEpilogue, ContractEpilogue, MatmulOperands};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::row_reduce::plane::PlaneRowReduceMicrokernel;
use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernel;
use cubek_microkernel::row_reduce::{D, window_optional};
use cubek_microkernel::row_store::OwnerLines;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    AttentionMicrokernel, ContractMicrokernel, MapMicrokernel, MicrokernelNode,
    PlaneWindowContractNode, ReduceMicrokernel,
};
use crate::routines::attention::{elem_of, run_plane_split_keys_merge};
use crate::routines::attention_backward::run_plane_attention_backward;
use crate::routines::dual_contract::{elem_type_of, execute_plane_online_softmax_merge};
use crate::routines::dual_contract_grad::execute_plane_dual_grad;
use crate::routines::reduce_input::serve_reduce_input;

/// Runs a plane-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand or primary input tile tensor (float, scaled 8-bit, or packed
///   block-scaled) bound through `partitioning`.
/// - `operands.in1`: right-hand or optional secondary input tile tensor (such as a row weight
///   vector) bound through `partitioning`.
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
pub fn plane_composition_kernel<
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
            MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(microkernel)) => {
                run_plane_shuffle::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::PlaneWindow(node)) => {
                run_plane_window_contract::<E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *node,
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::PlaneDualGrad(node)) => {
                execute_plane_dual_grad::<EA, EL, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    *node,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::Plane(microkernel)) => {
                run_plane_map::<E, O::Served<E>>(operands, &served, &partitioning, *microkernel);
            }
            MicrokernelNode::Map(MapMicrokernel::PlaneTileCast) => {
                run_plane_tile_cast::<O::Served<E>>(operands, &served, &partitioning);
            }
            MicrokernelNode::Map(MapMicrokernel::PlaneCopyCast(microkernel)) => {
                run_plane_copy_cast::<O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneOnlineSoftmaxMerge(microkernel)) => {
                execute_plane_online_softmax_merge::<EA, E, VO>(
                    raw_outputs,
                    &partitioning,
                    *microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRowDot(_)) => {
                run_plane_row_dot::<EA, O::Served<E>>(operands, &served, &partitioning);
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(microkernel)) => {
                run_plane_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(microkernel)) => {
                run_plane_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Attention(attention) => {
                if let AttentionMicrokernel::PlaneSplitKeysMerge(merge) = *attention {
                    run_plane_split_keys_merge::<EA, E, VO>(raw_outputs, &partitioning, merge);
                }
            }
            MicrokernelNode::AttentionBackward(node) => {
                run_plane_attention_backward::<EA, EL, O::Served<E>>(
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
fn run_plane_map<E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneMapMicrokernel,
) {
    let dim = comptime!(partitioning.space().dimension_at(0));
    let param0 = operands.f32_scalar_at(0usize);
    let param1 = operands.f32_scalar_at(1usize);
    let seed0 = operands.u32_scalar(0usize);
    let seed1 = operands.u32_scalar(1usize);
    let seed2 = operands.u32_scalar(2usize);
    let seed3 = operands.u32_scalar(3usize);
    let o = served.tile();
    for plane in partitioning {
        microkernel.runtime().map_generate::<E>(
            &plane,
            &o.at(&plane),
            dim,
            param0,
            param1,
            seed0,
            seed1,
            seed2,
            seed3,
        );
    }
}

#[cube]
fn run_plane_tile_cast<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
) {
    let packed = operands.input0_tile(partitioning);
    let out = served.tile();
    for plane in partitioning {
        let mut dst = out.at(&plane);
        dst.dequantize_from(&packed.at(&plane));
    }
}

#[cube]
fn run_plane_copy_cast<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    dst1: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneCopyCastMicrokernel,
) {
    let src0 = operands.input0_tile(partitioning);
    let src1 = operands.optional_input1_tile(partitioning);
    let dst0 = served.tile();
    for plane in partitioning {
        microkernel
            .runtime()
            .copy_cast(&plane, &src0, &dst0, &src1, dst1);
    }
}

#[cube]
fn run_plane_row_dot<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
) {
    let define!(Sum) = elem_type_of::<EA>();
    run_plane_row_dot_typed::<Sum, D>(operands, served, partitioning);
}

#[cube]
fn run_plane_row_dot_typed<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs = operands.input1_tile(partitioning);
    let out = served.tile();
    for plane in partitioning {
        PlaneRowDotMicrokernel::row_dot::<Sum>(
            &plane,
            &out.at(&plane),
            &lhs.at(&plane),
            &rhs.at(&plane),
        );
    }
}

#[cube]
fn run_plane_shuffle<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneShuffleMatmulMicrokernel,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);
    let c = served.tile();

    for plane in partitioning {
        let (c, a, b) = (c.at(&plane), a.at(&plane), b.at(&plane));
        let (a, a_scale) = a.factor();
        let (b, b_scale) = b.factor();
        let mut sum =
            c.register_accumulator::<EA>(&a, &b, microkernel.software_matmul(), Semiring::SumProd);

        sum.zero();
        for k_step in plane.walk_within(&b) {
            microkernel
                .runtime()
                .matmul(&k_step, &sum, &a, &b, MatmulOperands::AS_BOUND);
        }

        sum.mul(&a_scale)
            .mul(&b_scale)
            .consumed_by::<D>(served, &plane);
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "each bounded dimension index reads its corresponding runtime extent scalar"
)]
#[cube]
fn plane_in_bounds(
    operands: &KernelOperands,
    plane: &Region,
    #[comptime] bounded_dims: Vec<Dimension>,
) -> bool {
    let mut inside = true;
    #[unroll]
    for i in 0..bounded_dims.len() {
        let dimension = comptime!(bounded_dims[i]);
        let extent = operands.u32_scalar(i) as usize;
        inside = inside && plane.origin(dimension) < extent;
    }
    inside
}

#[cube]
fn run_plane_window_contract<E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] node: PlaneWindowContractNode,
) {
    let define!(EO) = elem_of::<E>();
    let input = operands.input0_tile(partitioning);
    let rhs = operands.input1_tile(partitioning);
    let out = served.tile();
    let bias: ComptimeOption<Tile> = match node.epilogue {
        ContractEpilogue::BiasAdd { dim } => {
            let epilogue = comptime!(BiasEpilogue::new(dim));
            ComptimeOption::new_Some(epilogue.runtime().bias_tile::<EO>(
                operands.input2_tensor(),
                partitioning,
                node.bias_dims.clone(),
            ))
        }
        ContractEpilogue::None => ComptimeOption::new_None(),
    };

    for plane in partitioning {
        let inside = plane_in_bounds(operands, &plane, node.bounded_dims.clone());
        if inside {
            node.microkernel
                .runtime()
                .matmul(&plane, &input, &rhs, &out);
        }
        #[comptime]
        match node.epilogue {
            ContractEpilogue::BiasAdd { dim } => {
                let epilogue = comptime!(BiasEpilogue::new(dim));
                epilogue
                    .runtime()
                    .apply_plane_bias_in_registers::<EO>(&bias, &out, &plane, inside);
            }
            ContractEpilogue::None => {}
        }
    }
}

#[cube]
fn run_plane_row_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneRowReduceMicrokernel,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let aux = operands.optional_input1_tile(partitioning);
    let o = served.tile();
    let scalar0 = operands.optional_f32_scalar();
    let dim_count = comptime!(x.space().extent(D));

    for plane in partitioning {
        let mut row_out = OwnerLines::from_window(o.at(&plane));
        let aux_plane = window_optional(&aux, &plane);
        microkernel.runtime().row_reduce::<EF>(
            &x.at(&plane),
            &aux_plane,
            &mut row_out,
            scalar0,
            dim_count,
        );
    }
}

#[cube]
fn run_plane_reduce<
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
    #[comptime] microkernel: PlaneShuffleReduceMicrokernel,
) {
    let item = microkernel.item();
    let size!(K) = item.operation.written_per_row();
    let carrier = item.operation.carrier();
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();

    match carrier {
        ReduceCarrier::Values => {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::Indexed => {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopK { .. } => {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopValues { .. } => {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, TopValuesReduceCarrierFamily>(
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
fn run_plane_reduce_carrier<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    #[comptime] microkernel: PlaneShuffleReduceMicrokernel,
    x: &Tile,
    o: &Tile,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
) {
    for plane in partitioning {
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, F::Carrier<Acc, N, K>>(&plane, x, o, indices);
    }
}
