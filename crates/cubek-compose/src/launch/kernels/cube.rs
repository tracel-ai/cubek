//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::KernelOperands;

/// Runs a cube-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand input tile tensor (plain buffer, packed block-scaled tensor, or TMA
///   descriptor) bound through `partitioning`.
/// - `operands.in1`: right-hand input tile tensor (plain buffer, slab stack, packed block-scaled
///   tensor, or TMA descriptor) bound through `partitioning`.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `dest`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, external sink, or
///   region handoff) served at vector width `VO`; must not alias any input operand.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn cube_composition_kernel<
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
        let maybe_walk = comptime!(blueprint.cube_staged_at(node_index));
        let storage = comptime!(blueprint.storage.clone());
        run_optional_cube_staged::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_walk,
            storage,
        );
        let maybe_shuffle = comptime!(blueprint.cube_shuffle_at(node_index));
        run_optional_cube_shuffle::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_shuffle,
        );
    }

    served.finish();
}

#[cube]
fn run_optional_cube_staged<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_walk: Option<CubeStagedMatmulResolved>,
    #[comptime] storage: StageStorage,
) {
    if comptime!(maybe_walk.is_some()) {
        let walk = comptime!(maybe_walk.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);

        for cube in partitioning {
            let b_cube = b.at(&cube);
            walk.runtime().matmul::<EA, D>(
                cube.walk_within(&b_cube),
                &a.at(&cube),
                &b_cube,
                served,
                &cube,
                storage.clone(),
            );
        }
    }
}

#[cube]
fn run_optional_cube_shuffle<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_shuffle: Option<(
        CubeShuffleMatmulResolved,
        MatmulOperands<MatmulRead>,
        bool,
    )>,
) {
    if comptime!(maybe_shuffle.is_some()) {
        let (microkernel, reads, persistent) = comptime!(maybe_shuffle.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);

        let cubes = if comptime!(persistent) {
            partitioning.walk().portion_of(1usize).regions()
        } else {
            partitioning.walk()
        };
        for cube in cubes {
            microkernel
                .runtime()
                .matmul::<EA, D>(&cube, served, &a.at(&cube), &b.at(&cube), reads);
        }
    }
}
