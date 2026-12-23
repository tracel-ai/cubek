//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Partitioning, StageStorage, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::map::cube::CubeMapMicrokernel;
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::row_reduce::R;
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeRowReduceMicrokernel,
};
use cubek_microkernel::row_store::CubeStage;
use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::kernels::attention::{
    elem_of, run_cube_shuffle_attention, run_cube_staged_attention,
};
use crate::launch::kernels::attention_backward::run_cube_attention_backward;
use crate::launch::kernels::reduce_input::{
    optional_aux_tile, optional_f32_scalar, serve_reduce_input, window_optional_tile,
};
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    AttentionMicrokernel, ContractMicrokernel, MapMicrokernel, MicrokernelNode, ReduceMicrokernel,
};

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
/// - `operands.f32_scalar`, `operands.extra`: optional runtime `f32` scalar leaf and boxed
///   extended operand bundle (`in2`..`in5`, `raw_in0`..`raw_in1`, `u32_scalars`).
/// - `dest`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, external sink, or
///   region handoff) served at vector width `VO`; must not alias any input operand.
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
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
        match comptime!(blueprint.step_at(node_index)) {
            MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(walk)) => {
                run_cube_staged::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *walk,
                    comptime!(blueprint.storage().clone()),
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
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, store }) => {
                let stage = comptime!(
                    store.cube_stage(&blueprint.partitioning().box_of(ComputeScope::Cube))
                );
                run_cube_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                    stage,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, store }) => {
                let (groups, stage) = comptime!({
                    let cube_box = blueprint.partitioning().box_of(ComputeScope::Cube);
                    (cube_box.extent(R), store.cube_stage(&cube_box))
                });
                run_cube_groups_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                    groups,
                    stage,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, store }) => {
                let stage = comptime!(
                    store.cube_stage(&blueprint.partitioning().box_of(ComputeScope::Cube))
                );
                run_cube_map::<E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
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
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeWindow(microkernel)) => {
                run_cube_window_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Attention(attention) => match *attention {
                AttentionMicrokernel::CubeStaged {
                    microkernel,
                    visibility,
                    compact,
                } => {
                    run_cube_staged_attention::<EA, ER, O::Served<E>>(
                        operands,
                        &served,
                        &aux0,
                        &partitioning,
                        microkernel,
                        visibility,
                        compact,
                        comptime!(blueprint.storage().clone()),
                    );
                }
                AttentionMicrokernel::CubeShuffle {
                    microkernel,
                    value_dim_count,
                    visibility,
                    compact,
                } => {
                    run_cube_shuffle_attention::<EA, EL, ER, E, VO, O::Served<E>>(
                        operands,
                        &served,
                        &aux0,
                        &partitioning,
                        microkernel,
                        value_dim_count,
                        visibility,
                        compact,
                    );
                }
                _ => {}
            },
            MicrokernelNode::AttentionBackward(node) => {
                run_cube_attention_backward::<EA, EL, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    raw_outputs,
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
fn run_cube_row_reduce<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let program = comptime!(microkernel.program());
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let aux = optional_aux_tile(operands, partitioning, comptime!(program.has_aux_input));
    let o = served.tile();
    let scalar0 = optional_f32_scalar(operands, comptime!(program.has_scalar_input));

    for cube in partitioning {
        let aux_cube = window_optional_tile(&aux, &cube);
        microkernel.runtime().run::<EF>(
            &cube,
            &x.at(&cube),
            &aux_cube,
            &o.at(&cube),
            scalar0,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_groups_row_reduce<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] groups: usize,
    #[comptime] stage: CubeStage,
) {
    let program = comptime!(microkernel.program());
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let aux = optional_aux_tile(operands, partitioning, comptime!(program.has_aux_input));
    let o = served.tile();
    let scalar0 = optional_f32_scalar(operands, comptime!(program.has_scalar_input));

    for cube in partitioning {
        let aux_cube = window_optional_tile(&aux, &cube);
        microkernel.runtime().run::<EF>(
            &cube,
            &x.at(&cube),
            &aux_cube,
            &o.at(&cube),
            scalar0,
            groups,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_map<E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeMapMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let operand_count = comptime!(microkernel.program().distinct_operand_count());
    let define!(EF) = match comptime!(operand_count > 0) {
        true => operands.input0_element(),
        false => elem_of::<E>(),
    };
    let input_tiles = collect_map_input_tiles(operands, partitioning, operand_count);
    let o = served.tile();

    for cube in partitioning {
        let mut cube_inputs = Sequence::<Tile>::new();
        #[unroll]
        for idx in 0..operand_count {
            cube_inputs.push(input_tiles.index(idx).at(&cube));
        }
        microkernel
            .runtime()
            .run::<EF>(&cube, &cube_inputs, &o.at(&cube), stage.clone());
    }
}

#[cube]
fn collect_map_input_tiles(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] operand_count: usize,
) -> Sequence<Tile> {
    let mut tiles = Sequence::<Tile>::new();
    #[unroll]
    for idx in 0..operand_count {
        let tile = match comptime!(idx) {
            0 => operands.input0_tile(partitioning),
            1 => operands.input1_tile(partitioning),
            2 => operands.input2_tile(partitioning),
            _ => operands.input3_tile(partitioning),
        };
        tiles.push(tile);
    }
    tiles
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
fn run_cube_window_reduce<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeWindowReduceMicrokernel,
) {
    let input = operands.input0_tile(partitioning);
    let output = served.tile();

    for cube in partitioning {
        for block in cube.walk() {
            microkernel
                .runtime()
                .reduce(&block, &output.at(&block), &input.at(&block));
        }
    }
}
