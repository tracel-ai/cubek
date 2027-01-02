//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, Region, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::fft::cube::CubeFftMicrokernel;
use cubek_microkernel::map::cube::{CubeMapMicrokernel, CubeTileCastMicrokernel};
use cubek_microkernel::map::procedural::separable_weights;
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedDrain};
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
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::operands::KernelOperands;
use crate::launch::optional_atomic_u32;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    ContractMicrokernel, CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode,
    CubeUnitsContractNode, CubeWindowContractNode, DomainTransformMicrokernel, MapMicrokernel,
    MicrokernelNode, ReduceMicrokernel,
};
use crate::routines::cube::region_destination::RegionMapServedDestination;
use crate::routines::dual_contract::{elem_type_of, execute_cube_dual_contract};
use crate::routines::dual_contract_grad::execute_cube_dual_grad;
use crate::routines::reduce_input::{
    resolve_top_k, row_reduce_inputs, serve_bias_tile, serve_reduce_input,
};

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
/// - `operands.in1`: right-hand, secondary row-reduce prologue input, or auxiliary input tile
///   tensor bound through `partitioning`.
/// - `operands.f32_scalar`, `operands.u32_scalar0`, `operands.u32_scalar1`, `operands.extra`:
///   optional runtime scalar leaves and boxed extended operand bundle (`in2..in5`,
///   `raw_in0..raw_in2`, `bound`, `divmod0`, `u32_scalars`, `f32_scalars`).
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, external sink, or
///   region handoff) served at vector width `VO`; must not alias any input operand.
/// - `aux_out`: optional auxiliary writable output tensor (such as reduction indices or a live
///   row-reduce side output).
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle (such as fused region
///   or row-reduce `amax`).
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
    let storage = blueprint.storage().clone();

    #[unroll]
    for node_index in 0..node_count {
        match blueprint.step_at(node_index) {
            MicrokernelNode::Contract(
                contract @ (ContractMicrokernel::CubeStaged(_)
                | ContractMicrokernel::CubeStagedRegisters(_)
                | ContractMicrokernel::CubeStagedInteger(_)),
            ) => run_cube_staged_step::<EA, O::Served<E>>(
                operands,
                &served,
                &partitioning,
                contract,
                storage.clone(),
            ),
            MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(node)) => {
                run_cube_staged_epilogue::<EA, E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *node,
                    storage.clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeUnits(node)) => {
                run_cube_units::<EA, E, O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    *node,
                    storage.clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::CubeRegionContract(node)) => {
                run_cube_region_contract::<E, EA, VO, O::Served<E>>(
                    operands,
                    &served,
                    raw_outputs,
                    &partitioning,
                    *node,
                    storage.clone(),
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
                    storage.clone(),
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
                run_cube_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    raw_outputs,
                    &partitioning,
                    blueprint.clone(),
                    *microkernel,
                    store,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, store }) => {
                run_cube_groups_row_reduce::<O::Served<E>>(
                    operands,
                    &served,
                    &aux0,
                    raw_outputs,
                    &partitioning,
                    blueprint.clone(),
                    *microkernel,
                    store,
                );
            }
            MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, store }) => {
                run_cube_map::<O::Served<E>>(
                    operands,
                    &served,
                    &partitioning,
                    blueprint.clone(),
                    *microkernel,
                    store,
                    comptime!(elements[1]),
                );
            }
            MicrokernelNode::Map(MapMicrokernel::CubeTileCast(microkernel)) => {
                run_cube_tile_cast::<O::Served<E>>(operands, &served, &partitioning, microkernel);
            }
            MicrokernelNode::DomainTransform(domain) => {
                run_cube_domain_transform(
                    operands,
                    raw_outputs,
                    &partitioning,
                    blueprint.clone(),
                    *domain,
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
fn run_cube_staged_step<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] contract: ContractMicrokernel,
    #[comptime] storage: StageStorage,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);

    for cube in partitioning {
        let a_cube = a.at(&cube);
        let b_cube = b.at(&cube);
        let steps = cube.walk_within(&b_cube);
        let stage_storage = storage.clone();
        match contract.clone() {
            ContractMicrokernel::CubeStaged(walk) => walk.runtime().matmul::<EA, D>(
                steps,
                &a_cube,
                &b_cube,
                served,
                &cube,
                stage_storage,
            ),
            ContractMicrokernel::CubeStagedRegisters(walk) => walk.runtime().matmul::<EA, D>(
                steps,
                &a_cube,
                &b_cube,
                served,
                &cube,
                stage_storage,
            ),
            ContractMicrokernel::CubeStagedInteger(walk) => walk.runtime().matmul::<EA, D>(
                steps,
                &a_cube,
                &b_cube,
                served,
                &cube,
                stage_storage,
            ),
            _ => {}
        }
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
    let bias = serve_bias_tile::<EO>(operands, partitioning, node.epilogue, node.bias_dims);

    for cube in partitioning {
        node.walk.runtime().matmul::<EA, D>(
            cube.walk(),
            &input.at(&cube),
            &rhs.at(&cube),
            served,
            &cube,
            storage.clone(),
        );
        apply_cube_epilogue::<EO>(&bias, &out, &cube, node.epilogue, node.walk.drain());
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
    let input = operands.input0_tile(partitioning);
    let rhs = operands.input1_tile(partitioning);
    let out = served.tile();
    let bias = serve_bias_tile::<EO>(operands, partitioning, node.epilogue, node.bias_dims);

    for cube in partitioning {
        node.microkernel.runtime().matmul::<EA, D>(
            cube.walk(),
            &input.at(&cube),
            &rhs.at(&cube),
            served,
            &cube,
            storage.clone(),
        );
        apply_cube_epilogue::<EO>(
            &bias,
            &out,
            &cube,
            node.epilogue,
            CubeStagedDrain::EachPlane,
        );
    }
}

#[cube]
fn apply_cube_epilogue<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    cube: &Region,
    #[comptime] epilogue: ContractEpilogue,
    #[comptime] drain: CubeStagedDrain,
) {
    #[comptime]
    match epilogue {
        ContractEpilogue::BiasAdd { dim } => {
            let epilogue = comptime!(BiasEpilogue::new(dim));
            epilogue
                .runtime()
                .apply_cube_bias::<EO>(bias, out, cube, drain);
        }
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
            run_cube_staged_step::<EA, RegionMapServedDestination<E>>(
                operands,
                &region_dest,
                partitioning,
                comptime!(ContractMicrokernel::CubeStaged(walk)),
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
    let stage_input = node.stage_input;
    let padded_width_count = node.padded_width_count;
    let microkernel = node.microkernel;
    for cube in partitioning {
        run_cube_window_cube(
            &cube,
            &weights,
            &input,
            &output,
            stage_input,
            padded_width_count,
            microkernel,
        );
    }
}

#[cube]
fn run_cube_window_cube(
    cube: &Region,
    weights: &Tile,
    input: &Tile,
    output: &Tile,
    #[comptime] stage_input: bool,
    #[comptime] padded_width_count: Option<usize>,
    #[comptime] microkernel: cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel,
) {
    if stage_input {
        run_cube_window_staged(
            cube,
            weights,
            input,
            output,
            padded_width_count,
            microkernel,
        );
    } else {
        run_cube_window_direct(cube, weights, input, output, microkernel);
    }
}

#[cube]
fn run_cube_window_staged(
    cube: &Region,
    weights: &Tile,
    input: &Tile,
    output: &Tile,
    #[comptime] padded_width_count: Option<usize>,
    #[comptime] microkernel: cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel,
) {
    let input_cube = input.at(cube);
    let blocks = cube.walk();
    let mut stages = Stages::smem_single_at(
        &blocks,
        &input_cube,
        StageStorage::STRIDED,
        padded_width_count,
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
                microkernel,
            );
        });
    });
}

#[cube]
fn run_cube_window_direct(
    cube: &Region,
    weights: &Tile,
    input: &Tile,
    output: &Tile,
    #[comptime] microkernel: cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel,
) {
    for block in cube.walk() {
        run_cube_window_block(
            &block,
            &weights.at(&block),
            &input.at(&block),
            &output.at(&block),
            microkernel,
        );
    }
}

#[cube]
fn run_cube_row_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    side_out: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[comptime] store: RowStore,
) {
    let stage = comptime!(store.cube_stage(&blueprint.partitioning().box_of(ComputeScope::Cube)));
    let program = microkernel.program();
    let define!(EF) = operands.input0_element();
    let (x, x1, aux) = row_reduce_inputs(operands, partitioning, program);
    let o = served.tile();
    let amax = optional_atomic_u32(raw_outputs, program.has_amax_output);
    let scalar0 = operands.optional_f32_scalar();

    for cube in partitioning {
        let x1_cube = window_optional(&x1, &cube);
        let aux_cube = window_optional(&aux, &cube);
        let side_cube = window_optional(side_out, &cube);
        microkernel.runtime().row_reduce::<EF>(
            &cube,
            &x.at(&cube),
            &x1_cube,
            &aux_cube,
            &o.at(&cube),
            &side_cube,
            amax,
            scalar0,
            stage.clone(),
        );
    }
}

#[cube]
fn run_cube_groups_row_reduce<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    side_out: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] store: RowStore,
) {
    let (group_count, stage) = comptime!({
        let cube_box = blueprint.partitioning().box_of(ComputeScope::Cube);
        (cube_box.extent(R), store.cube_stage(&cube_box))
    });
    let program = microkernel.program();
    let define!(EF) = operands.input0_element();
    let (x, x1, aux) = row_reduce_inputs(operands, partitioning, program);
    let o = served.tile();
    let amax = optional_atomic_u32(raw_outputs, program.has_amax_output);
    let scalar0 = operands.optional_f32_scalar();

    for cube in partitioning {
        let x1_cube = window_optional(&x1, &cube);
        let aux_cube = window_optional(&aux, &cube);
        let side_cube = window_optional(side_out, &cube);
        microkernel.runtime().row_reduce::<EF>(
            &cube,
            &x.at(&cube),
            &x1_cube,
            &aux_cube,
            &o.at(&cube),
            &side_cube,
            amax,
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
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: CubeMapMicrokernel,
    #[comptime] store: RowStore,
    #[comptime] fallback_elem: ElemType,
) {
    let stage = comptime!(store.cube_stage(&blueprint.partitioning().box_of(ComputeScope::Cube)));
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
fn run_cube_domain_transform(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] domain: DomainTransformMicrokernel,
) {
    #[allow(clippy::single_match)]
    match domain {
        DomainTransformMicrokernel::CubeFft(microkernel) => {
            run_cube_fft(operands, raw_outputs, partitioning, blueprint, microkernel);
        }
        DomainTransformMicrokernel::UnitFft(_) => {}
    }
}

#[cube]
fn run_cube_fft(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[comptime] microkernel: CubeFftMicrokernel,
) {
    let (work_dim, items_per_cube) = comptime!({
        let p = blueprint.partitioning();
        let d = p.space().dimension_at(0);
        (d, p.box_of(ComputeScope::Cube).extent(d))
    });
    let raw = raw_outputs.as_mut().unwrap();
    let raw0 = raw.raw0_ref();
    let define!(F) = raw0.element();
    let rank = raw0.rank();
    let mut out0 = raw.raw0_owned::<F>();

    let in0 = operands.optional_raw_tensor::<F>(0usize, microkernel.has_separate_input0());
    let in1 = operands.optional_raw_tensor::<F>(1usize, microkernel.has_separate_input1());
    let total_work = operands.u32_scalar(0usize);
    let runtime_param = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar_at(0usize);

    let runtime = microkernel.runtime();
    if microkernel.has_output1() {
        let mut out1 = raw.raw1_owned::<F>();
        runtime.fft::<F>(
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
        runtime.fft::<F>(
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
        let k = resolve_top_k::<Out>(&o_cube, runtime_k);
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
