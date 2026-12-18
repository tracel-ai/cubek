//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::pool::cube::CubeMaxPoolMicrokernel;
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::rms_norm::R;
use cubek_microkernel::rms_norm::cube::{CubeGroupsRmsNormMicrokernel, CubeRmsNormMicrokernel};
use cubek_microkernel::row_store::CubeStage;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::reduce_input::serve_reduce_input;
use crate::launch::operands::KernelOperands;
use crate::planning::{
    ContractMicrokernel, MapMicrokernel, MicrokernelNode, ReduceMicrokernel, RowNormMicrokernel,
};

/// Runs a cube-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: primary input tile tensor bound through `partitioning`.
/// - `operands.in1`: secondary input tile tensor (such as normalization weight) bound through
///   `partitioning`.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand.
/// - `aux_out`: optional auxiliary writable output tensor (such as reduction indices).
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
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    dest: &mut O::Arg<E>,
    aux_out: ComptimeOption<&mut TileTensor<'static>>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out.map(|tensor| tensor.tile_mut(&partitioning));
    let node_count = blueprint.composition.steps.len();

    #[unroll]
    for node_index in 0..node_count {
        match comptime!(blueprint.composition.steps[node_index]) {
            MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(walk)) => {
                run_cube_staged::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    walk,
                    comptime!(blueprint.storage.clone()),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
                microkernel,
                reads,
                persistent,
            }) => {
                run_cube_shuffle::<E, EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    reads,
                    persistent,
                );
            }
            MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm { microkernel, store }) => {
                let stage =
                    comptime!(store.cube_stage(&blueprint.partitioning.box_of(ComputeScope::Cube)));
                run_cube_rms_norm::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    stage,
                );
            }
            MicrokernelNode::RowNorm(RowNormMicrokernel::CubeGroupsRmsNorm {
                microkernel,
                store,
            }) => {
                let (groups, stage) = comptime!({
                    let cube_box = blueprint.partitioning.box_of(ComputeScope::Cube);
                    (cube_box.extent(R), store.cube_stage(&cube_box))
                });
                run_cube_groups_rms_norm::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    groups,
                    stage,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::CubeSwiglu { microkernel, store }) => {
                let stage =
                    comptime!(store.cube_stage(&blueprint.partitioning.box_of(ComputeScope::Cube)));
                run_cube_swiglu::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                    stage,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(microkernel)) => {
                run_cube_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeMaxPool(microkernel)) => {
                run_cube_max_pool::<O::Served<E>>(operands, &served, &partitioning, microkernel);
            }
            _ => {}
        }
    }

    served.finish();
}

#[cube]
fn run_cube_staged<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] walk: CubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
) {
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

#[cube]
fn run_cube_shuffle<E: Numeric, EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] persistent: bool,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);

    let cubes = if comptime!(persistent) {
        partitioning.walk().portion_of(1usize).regions()
    } else {
        partitioning.walk()
    };
    for cube in cubes {
        microkernel.runtime().matmul::<E, EA, D>(
            &cube,
            served,
            &a.at(&cube),
            &b.at(&cube),
            reads,
            persistent,
        );
    }
}

#[cube]
fn run_cube_rms_norm<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeRmsNormMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let w = operands.input1_tile(partitioning);
    let o = served.tile();
    let epsilon = operands.f32_scalar(0usize);

    for cube in partitioning {
        microkernel.runtime().rms_norm::<EF>(
            &cube,
            &x.at(&cube),
            &w.at(&cube),
            &o.at(&cube),
            epsilon,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_groups_rms_norm<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeGroupsRmsNormMicrokernel,
    #[comptime] groups: usize,
    #[comptime] stage: CubeStage,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let w = operands.input1_tile(partitioning);
    let o = served.tile();
    let epsilon = operands.f32_scalar(0usize);

    for cube in partitioning {
        microkernel.runtime().rms_norm::<EF>(
            &cube,
            &x.at(&cube),
            &w.at(&cube),
            &o.at(&cube),
            epsilon,
            groups,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_swiglu<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeSwigluMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let o = served.tile();

    for cube in partitioning {
        microkernel
            .runtime()
            .swiglu::<EF>(&cube, &x.at(&cube), &o.at(&cube), stage.clone());
    }
}

#[cube]
fn run_cube_reduce<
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
    #[comptime] microkernel: CubeStagedReduceMicrokernel,
) {
    let item = microkernel.item();
    let size!(K) = item.operation.written_per_row();
    let carrier = item.operation.carrier();
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();

    if comptime!(matches!(carrier, ReduceCarrier::Values)) {
        run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
            microkernel,
            &x,
            &o,
            indices,
            partitioning,
        );
    }
    if comptime!(matches!(carrier, ReduceCarrier::Indexed)) {
        run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
            microkernel,
            &x,
            &o,
            indices,
            partitioning,
        );
    }
    if comptime!(matches!(carrier, ReduceCarrier::TopK { .. })) {
        run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
            microkernel,
            &x,
            &o,
            indices,
            partitioning,
        );
    }
    if comptime!(matches!(carrier, ReduceCarrier::TopValues { .. })) {
        run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopValuesReduceCarrierFamily>(
            microkernel,
            &x,
            &o,
            indices,
            partitioning,
        );
    }
}

#[cube]
fn run_cube_reduce_carrier<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    #[comptime] microkernel: CubeStagedReduceMicrokernel,
    x: &Tile,
    o: &Tile,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
) {
    for cube in partitioning {
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, F::Carrier<Acc, N, K>>(&cube, x, o, indices);
    }
}

#[cube]
fn run_cube_max_pool<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeMaxPoolMicrokernel,
) {
    let input = operands.input0_tile(partitioning);
    let output = served.tile();

    for cube in partitioning {
        for block in cube.walk() {
            microkernel
                .runtime()
                .pool(&block, &output.at(&block), &input.at(&block));
        }
    }
}
