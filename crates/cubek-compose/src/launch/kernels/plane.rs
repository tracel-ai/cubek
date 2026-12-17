//! Plane-scope composition launch function ([`plane_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::{Partitioning, Semiring, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::rms_norm::D;
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::OwnerLines;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::attention::run_optional_plane_split_keys_merge;
use crate::launch::kernels::attention_backward::run_optional_plane_attention_backward;
use crate::launch::kernels::reduce_input::serve_reduce_input;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;

/// Runs a plane-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand input tile tensor (float, scaled 8-bit, or packed block-scaled)
///   bound through `partitioning`.
/// - `operands.in1`: right-hand input tile tensor (float or packed block-scaled, plain or
///   slab-stacked) bound through `partitioning`.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, with overhanging writes masked by its spec.
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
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
        let maybe_shuffle = comptime!(blueprint.plane_shuffle_at(node_index));
        run_optional_plane_shuffle::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_shuffle,
        );
        let maybe_rms_norm = comptime!(blueprint.plane_rms_norm_at(node_index));
        run_optional_plane_rms_norm::<O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_rms_norm,
        );
        let maybe_reduce = comptime!(blueprint.plane_shuffle_reduce_at(node_index));
        run_optional_plane_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
            operands,
            unbound_in,
            &served,
            &aux0,
            &partitioning,
            maybe_reduce,
        );
        let maybe_merge = comptime!(blueprint.plane_split_keys_merge_at(node_index));
        run_optional_plane_split_keys_merge::<EA, E, VO>(raw_outputs, &partitioning, maybe_merge);
        let maybe_bwd = comptime!(blueprint.attention_backward_at(node_index));
        run_optional_plane_attention_backward::<EA, EL, O::Served<E>>(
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
fn run_optional_plane_shuffle<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<PlaneShuffleMatmulMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);
        let c = served.tile();

        for plane in partitioning {
            let (c, a, b) = (c.at(&plane), a.at(&plane), b.at(&plane));
            let (a, a_scale) = a.factor();
            let (b, b_scale) = b.factor();
            let mut sum = c.register_accumulator::<EA>(
                &a,
                &b,
                microkernel.software_matmul(),
                Semiring::SumProd,
            );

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
}

#[cube]
fn run_optional_plane_rms_norm<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<PlaneRmsNormMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let define!(EF) = operands.input0_element();
        let x = operands.input0_tile(partitioning);
        let w = operands.input1_tile(partitioning);
        let o = served.tile();
        let epsilon = operands.f32_scalar(0usize);
        let dim = comptime!(x.space().extent(D));

        for plane in partitioning {
            let mut row_out = OwnerLines::from_window(o.at(&plane));
            microkernel.runtime().rms_norm::<EF>(
                &x.at(&plane),
                &w.at(&plane),
                &mut row_out,
                epsilon,
                dim,
            );
        }
    }
}

#[cube]
fn run_optional_plane_reduce<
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
    #[comptime] maybe_microkernel: Option<PlaneShuffleReduceMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let item = comptime!(microkernel.item());
        let size!(K) = comptime!(item.operation.written_per_row());
        let carrier = comptime!(item.operation.carrier());
        let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
        let o = served.tile();

        if comptime!(matches!(carrier, ReduceCarrier::Values)) {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::Indexed)) {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopK { .. })) {
            run_plane_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopValues { .. })) {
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
