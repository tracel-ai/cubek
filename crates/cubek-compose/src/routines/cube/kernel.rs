//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Partitioning, Region, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::fft::cube::CubeFftMicrokernel;
use cubek_microkernel::map::cube::{CubeMapMicrokernel, CubeTileCastMicrokernel};
use cubek_microkernel::map::procedural::separable_weights;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulResolved, CubeStagedDrain, CubeStagedIntegerMatmulResolved,
    CubeStagedMatmulResolved, CubeStagedRegistersMatmulResolved,
};
use cubek_microkernel::matmul::{BiasEpilogue, ContractEpilogue, MatmulOperands, MatmulRead};
use cubek_microkernel::radix_top_k::cube::CubeRadixTopKMicrokernel;
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeRowReduceMicrokernel,
};
use cubek_microkernel::row_reduce::{R, window_optional};
use cubek_microkernel::row_store::CubeStage;
use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    ContractMicrokernel, CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode,
    CubeUnitsContractNode, CubeWindowContractNode, DomainTransformMicrokernel, MapMicrokernel,
    MicrokernelNode, ReduceMicrokernel,
};
use crate::routines::cube::region_destination::RegionMapServedDestination;
use crate::routines::dual_contract::{elem_type_of, execute_cube_dual_contract};
use crate::routines::dual_contract_grad::execute_cube_dual_grad;
use crate::routines::reduce_input::serve_reduce_input;

/// Runs a cube-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand or primary input tile tensor (plain buffer, packed block-scaled
///   tensor, or TMA descriptor) bound through `partitioning`.
/// - `operands.in1`: right-hand or auxiliary input tile tensor bound through `partitioning`.
/// - `operands.f32_scalar`, `operands.u32_scalar0`, `operands.u32_scalar1`, `operands.extra`:
///   optional runtime scalar leaves and boxed extended operand bundle (`in2..in5`,
///   `raw_in0..raw_in1`, `u32_scalars`).
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, external sink, or
///   region handoff) served at vector width `VO`; must not alias any input operand.
/// - `aux_out`: optional auxiliary writable output tensor (such as reduction indices).
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::needless_range_loop,
    reason = "each element is defined from its operand at launch, and the cube macro unrolls indexed node loops"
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
    #[define(EA, EL, ER, E)] elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out.map(|tensor| tensor.tile_mut(&partitioning));
    let node_count = blueprint.step_count();

    #[unroll]
    for node_index in 0..node_count {
        match blueprint.step_at(node_index) {
            MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(walk)) => {
                run_cube_staged::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *walk,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeStagedRegisters(walk)) => {
                run_cube_staged_registers::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    walk,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeStagedInteger(walk)) => {
                run_cube_staged_integer::<EA, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    walk,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(node)) => {
                run_cube_staged_epilogue::<EA, E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *node,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeUnits(node)) => {
                run_cube_units::<EA, E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *node,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeRegionContract(node)) => {
                run_cube_region_contract::<E, EA, VO, O::Served<E>>(
                    operands,
                    &served,
                    raw_outputs,
                    &partitioning,
                    *node,
                    blueprint.storage().clone(),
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
            MicrokernelNode::Contract(ContractMicrokernel::CubeWindow(node)) => {
                run_cube_window_contract::<O::Served<E>>(operands, &served, &partitioning, *node);
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeDual(node)) => {
                execute_cube_dual_contract::<EA, EL, ER, E, VO, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    &partitioning,
                    *node,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(node)) => {
                execute_cube_dual_grad::<EA, EL, O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    raw_outputs,
                    &partitioning,
                    *node,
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
                let (group_count, stage) = comptime!({
                    let cube_box = blueprint.partitioning().box_of(ComputeScope::Cube);
                    (cube_box.extent(R), store.cube_stage(&cube_box))
                });
                run_cube_groups_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                    group_count,
                    stage,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, store }) => {
                let stage = comptime!(
                    store.cube_stage(&blueprint.partitioning().box_of(ComputeScope::Cube))
                );
                run_cube_map::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *microkernel,
                    stage,
                    comptime!(elements[1]),
                );
            }
            MicrokernelNode::Map(MapMicrokernel::CubeTileCast(microkernel)) => {
                run_cube_tile_cast::<O::Served<E>>(operands, &served, &partitioning, microkernel);
            }
            MicrokernelNode::DomainTransform(domain) => {
                if let DomainTransformMicrokernel::CubeFft(microkernel) = *domain {
                    let (work_dim, items_per_cube) = comptime!({
                        let p = blueprint.partitioning();
                        let d = p.space().dimension_at(0);
                        (d, p.box_of(ComputeScope::Cube).extent(d))
                    });
                    run_cube_fft(
                        operands,
                        raw_outputs,
                        &partitioning,
                        microkernel,
                        work_dim,
                        items_per_cube,
                    );
                }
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
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(microkernel)) => {
                run_cube_radix_top_k::<EL, E, ER, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &partitioning,
                    *microkernel,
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
fn run_cube_staged_registers<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] walk: CubeStagedRegistersMatmulResolved,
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
fn run_cube_staged_integer<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] walk: CubeStagedIntegerMatmulResolved,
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
fn run_cube_staged_epilogue<EA: Numeric, E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] node: CubeStagedContractNode,
    #[comptime] storage: StageStorage,
) {
    let define!(EO) = elem_type_of::<E>();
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

    for cube in partitioning {
        node.walk.runtime().matmul::<EA, D>(
            cube.walk(),
            &input.at(&cube),
            &rhs.at(&cube),
            served,
            &cube,
            storage.clone(),
        );
        #[comptime]
        match node.epilogue {
            ContractEpilogue::BiasAdd { dim } => {
                let epilogue = comptime!(BiasEpilogue::new(dim));
                epilogue
                    .runtime()
                    .apply_cube_bias::<EO>(&bias, &out, &cube, node.walk.drain());
            }
            ContractEpilogue::None => {}
        }
    }
}

#[cube]
fn run_cube_units<EA: Numeric, E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] node: CubeUnitsContractNode,
    #[comptime] storage: StageStorage,
) {
    let define!(EO) = elem_type_of::<E>();
    let a = match node.is_transposed {
        true => operands.input1_tile(partitioning),
        false => operands.input0_tile(partitioning),
    };
    let b = match node.is_transposed {
        true => operands.input0_tile(partitioning),
        false => operands.input1_tile(partitioning),
    };
    let out = served.tile();
    let bias = bias_of::<EO>(
        operands,
        partitioning,
        node.epilogue,
        node.bias_dims.clone(),
    );

    for cube in partitioning {
        node.microkernel.runtime().matmul::<EA, D>(
            cube.walk(),
            &a.at(&cube),
            &b.at(&cube),
            served,
            &cube,
            storage.clone(),
        );
        add_bias::<EO>(
            &bias,
            &out,
            &cube,
            node.epilogue,
            CubeStagedDrain::EachPlane,
        );
    }
}

/// The tile of the values `epilogue` adds, one an output channel, where it adds any.
#[cube]
fn bias_of<EO: Float>(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] epilogue: ContractEpilogue,
    #[comptime] bias_dims: Vec<Dimension>,
) -> ComptimeOption<Tile> {
    match epilogue {
        ContractEpilogue::BiasAdd { dim } => {
            ComptimeOption::new_Some(comptime!(BiasEpilogue::new(dim)).runtime().bias_tile::<EO>(
                operands.input2_tensor(),
                partitioning,
                bias_dims,
            ))
        }
        ContractEpilogue::None => ComptimeOption::new_None(),
    }
}

/// Adds `bias` to the cells of `cube` in `out`, once `drain` has written them, where `epilogue`
/// adds one.
#[cube]
fn add_bias<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    cube: &Region,
    #[comptime] epilogue: ContractEpilogue,
    #[comptime] drain: CubeStagedDrain,
) {
    #[comptime]
    match epilogue {
        ContractEpilogue::BiasAdd { dim } => comptime!(BiasEpilogue::new(dim))
            .runtime()
            .apply_cube_bias::<EO>(bias, out, cube, drain),
        ContractEpilogue::None => {}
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

    let cubes = if persistent {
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
fn run_cube_region_contract<E: Numeric, EA: Numeric, VO: Size, S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] node: CubeRegionContractNode,
    #[comptime] storage: StageStorage,
) {
    let region_dest = RegionMapServedDestination::<E>::new::<VO, S>(
        operands,
        served,
        raw_outputs,
        partitioning,
        node.epilogue,
        node.box_row_count,
        node.box_col_count,
    );
    match node.contract {
        CubeRegionContractKind::Staged(walk) => {
            run_cube_staged::<EA, RegionMapServedDestination<E>>(
                operands,
                &region_dest,
                partitioning,
                *walk,
                storage,
            );
        }
        CubeRegionContractKind::Shuffle {
            microkernel,
            reads,
            persistent,
        } => {
            run_cube_shuffle::<E, EA, RegionMapServedDestination<E>>(
                operands,
                &region_dest,
                partitioning,
                microkernel,
                reads,
                persistent,
            );
        }
    }
    region_dest.finish();
}

#[cube]
fn run_cube_window_block(
    block: &Region,
    weights_block: &Tile,
    input_block: &Tile,
    output_block: &Tile,
    #[comptime] microkernel: cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel,
) {
    for plane in block {
        microkernel.runtime().matmul(
            &plane,
            &weights_block.at(&plane),
            &input_block.at(&plane),
            &output_block.at(&plane),
        );
    }
}

#[cube]
fn run_cube_window_contract<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] node: CubeWindowContractNode,
) {
    let define!(EF) = operands.input0_element();
    let input = operands.input0_tile(partitioning);
    let weights = separable_weights::<EF>(
        partitioning,
        node.mode,
        node.fixed_dims.clone(),
        node.axes.clone(),
    );
    let output = served.tile();
    for cube in partitioning {
        if node.stage_input {
            let input_cube = input.at(&cube);
            let blocks = cube.walk();
            let mut stages = Stages::smem_single_at(
                &blocks,
                &input_cube,
                StageStorage::STRIDED,
                node.padded_width_count,
                Pipelining::SINGLE,
                None,
            );
            stages.walk(blocks, |slot, block| {
                let output_block = output.at(block);
                let weights_block = weights.at(block);
                slot.consume(|input_block| {
                    run_cube_window_block(
                        block,
                        &weights_block,
                        input_block,
                        &output_block,
                        node.microkernel,
                    );
                });
            });
        } else {
            for block in cube.walk() {
                run_cube_window_block(
                    &block,
                    &weights.at(&block),
                    &input.at(&block),
                    &output.at(&block),
                    node.microkernel,
                );
            }
        }
    }
}

#[cube]
fn run_cube_row_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let aux = operands.optional_input1_tile(partitioning);
    let o = served.tile();
    let scalar0 = operands.optional_f32_scalar();

    for cube in partitioning {
        let aux_cube = window_optional(&aux, &cube);
        microkernel.runtime().row_reduce::<EF>(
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
fn run_cube_groups_row_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] group_count: usize,
    #[comptime] stage: CubeStage,
) {
    let define!(EF) = operands.input0_element();
    let x = operands.input0_tile(partitioning);
    let aux = operands.optional_input1_tile(partitioning);
    let o = served.tile();
    let scalar0 = operands.optional_f32_scalar();

    for cube in partitioning {
        let aux_cube = window_optional(&aux, &cube);
        microkernel.runtime().row_reduce::<EF>(
            &cube,
            &x.at(&cube),
            &aux_cube,
            &o.at(&cube),
            scalar0,
            group_count,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_map<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeMapMicrokernel,
    #[comptime] stage: CubeStage,
    #[comptime] fallback_elem: ElemType,
) {
    let define!(EF) = operands.input0_element_or(fallback_elem);
    let in0 = operands.optional_input0_tile(partitioning);
    let in1 = operands.optional_input1_tile(partitioning);
    let in2 = operands.optional_input2_tile(partitioning);
    let in3 = operands.optional_input3_tile(partitioning);
    let o = served.tile();
    let scalar0 = operands.optional_f32_scalar();

    for cube in partitioning {
        let cube_in0 = window_optional(&in0, &cube);
        let cube_in1 = window_optional(&in1, &cube);
        let cube_in2 = window_optional(&in2, &cube);
        let cube_in3 = window_optional(&in3, &cube);
        microkernel.runtime().map::<EF>(
            &cube,
            &cube_in0,
            &cube_in1,
            &cube_in2,
            &cube_in3,
            &o.at(&cube),
            scalar0,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_tile_cast<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeTileCastMicrokernel,
) {
    let input = operands.input0_tile(partitioning);
    let mut output = served.tile();
    microkernel.runtime().tile_cast(&input, &mut output);
}

#[cube]
fn run_cube_fft(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeFftMicrokernel,
    #[comptime] work_dim: Dimension,
    #[comptime] items_per_cube: usize,
) {
    let raw = raw_outputs.as_mut().unwrap();
    let out0_raw = raw.raw0.as_mut().unwrap();
    let define!(F) = out0_raw.element();
    let rank = out0_raw.rank();
    let mut out0 = out0_raw.as_owned::<F>();

    let in0: ComptimeOption<&Tensor<F>> = if microkernel.has_separate_input0() {
        ComptimeOption::new_Some(operands.raw_input0().as_tensor::<F>())
    } else {
        ComptimeOption::new_None()
    };
    let in1: ComptimeOption<&Tensor<F>> = if microkernel.has_separate_input1() {
        ComptimeOption::new_Some(operands.raw_input1().as_tensor::<F>())
    } else {
        ComptimeOption::new_None()
    };
    let total_work = operands.u32_scalar(0usize);
    let runtime_param = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar_at(0usize);

    if microkernel.has_output1() {
        let mut out1 = raw.raw1.as_mut().unwrap().as_owned::<F>();
        microkernel.runtime().fft::<F>(
            partitioning,
            &in0,
            &in1,
            &mut out0,
            ComptimeOption::new_Some(&mut out1),
            total_work,
            runtime_param,
            scale,
            work_dim,
            items_per_cube,
            rank,
        );
    } else {
        microkernel.runtime().fft::<F>(
            partitioning,
            &in0,
            &in1,
            &mut out0,
            ComptimeOption::new_None(),
            total_work,
            runtime_param,
            scale,
            work_dim,
            items_per_cube,
            rank,
        );
    }
}

#[cube]
fn run_cube_window_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeWindowReduceMicrokernel,
) {
    let x = operands.input0_tile(partitioning);
    let o = served.tile();

    for cube in partitioning {
        for block in cube.walk() {
            microkernel
                .runtime()
                .window_reduce(&block, &o.at(&block), &x.at(&block));
        }
    }
}

#[cube]
fn run_cube_radix_top_k<
    In: Numeric,
    Out: Numeric,
    Idx: Numeric,
    D: ServedDestination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    served: &D,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeRadixTopKMicrokernel,
) {
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();
    let runtime_k = operands.optional_u32_scalar0();

    for cube in partitioning {
        let mut o_cube = o.at(&cube);
        let k = if comptime!(runtime_k.is_some()) {
            runtime_k.unwrap()
        } else {
            o_cube.flat::<Out, Const<1>>().shape() as u32
        };
        microkernel.runtime().top_k::<In, Out, Idx>(
            &x.at(&cube),
            &mut o_cube,
            &window_optional(indices, &cube),
            k,
        );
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

    match carrier {
        ReduceCarrier::Values => {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::Indexed => {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopK { .. } => {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        ReduceCarrier::TopValues { .. } => {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopValuesReduceCarrierFamily>(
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
