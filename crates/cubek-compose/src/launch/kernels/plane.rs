//! Plane-scope composition launch function ([`plane_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Semiring};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::rms_norm::D;
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::OwnerLines;

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::KernelOperands;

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
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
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
