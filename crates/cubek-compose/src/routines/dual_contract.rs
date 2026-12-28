//! Shared `#[cube]` execution helpers for forward streaming dual contractions (unit, cube,
//! hypercube) and plane-scope online-softmax partial-state merges.

use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::codebook::{CodebookStepReader, PackedCodebookStepReader, TileStepReader};
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernel, CubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::{B, G, InterleavedStepTurn, KV, Q, S, VisibleSteps};
use cubek_microkernel::online_softmax_merge::SplitStateBox;
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_std::band::BandVisibility;

use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    CubeDualContractKind, CubeDualContractNode, HypercubeDualContractKind,
    HypercubeDualContractNode, UnitDualContractNode,
};
use crate::routines::packed_route::PackedTileRoute;

/// Extracts the compile-time [`ElemType`] of a kernel numeric parameter `E` so nested `#[cube]`
/// helpers can re-bind it under stricter bounds such as [`Float`].
#[cube]
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "E is read inside the intrinsic body to extract its compile-time ElemType"
)]
pub(crate) fn elem_type_of<E: Numeric>() -> comptime_type!(ElemType) {
    intrinsic!(|scope| E::elem_type(scope))
}

#[cube]
fn visible_steps_from_operands(
    operands: &KernelOperands,
    mask: &ComptimeOption<Tile>,
    step_bias: &ComptimeOption<Tile>,
    owner: &Region,
    row_count: u32,
    step_count: u32,
    #[comptime] visibility: BandVisibility,
    #[comptime] with_run_ends: bool,
) -> VisibleSteps {
    let len = operands.raw_input0().as_tensor::<u32>();
    if with_run_ends {
        let run_ends: ComptimeOption<&Tensor<u32>> = operands.optional_raw_input1_u32();
        VisibleSteps::new(
            len, &run_ends, owner, row_count, step_count, mask, visibility,
        )
        .with_distance_bias(step_bias)
    } else {
        VisibleSteps::new(
            len,
            &ComptimeOption::new_None(),
            owner,
            row_count,
            step_count,
            mask,
            visibility,
        )
        .with_distance_bias(step_bias)
    }
}

/// Runs a unit-scope [`UnitDualContractNode`].
#[cube]
pub fn execute_unit_dual_contract<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: UnitDualContractNode,
) {
    let define!(Sum) = elem_type_of::<EA>();
    execute_unit_dual_typed::<Sum, D>(operands, served, logsumexp, partitioning, node);
}

#[cube]
fn execute_unit_dual_typed<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: UnitDualContractNode,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let out = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    for unit in partitioning {
        let visible = visible_steps_from_operands(
            operands,
            &mask,
            &step_bias,
            &unit,
            rows,
            steps_total,
            node.visibility,
            false,
        );
        let k = rhs0.within(S, 0, visible.attended() as usize);
        let v = rhs1.within(S, 0, visible.attended() as usize);
        let bias = visible.bias::<Sum>(partitioning);
        let steps = visible.key_steps(&unit, node.microkernel.seq_q(), node.microkernel.seq_kv());

        node.microkernel.runtime().dual_contract::<Sum>(
            &unit,
            &out.at(&unit),
            &lse.clone().map(|tile| tile.at(&unit)),
            &lhs.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

/// Runs a plane-scope [`PlaneOnlineSoftmaxMergeMicrokernel`].
#[cube]
pub fn execute_plane_online_softmax_merge<EA: Numeric, E: Numeric, N: Size>(
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] merge: PlaneOnlineSoftmaxMergeMicrokernel,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Out) = elem_type_of::<E>();
    let raw = raw_outputs.as_mut().unwrap();
    let size!(NO) = raw.raw3.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    let mut out = raw.raw3.as_mut().unwrap().as_owned::<Vector<Out, NO>>();
    let has_lse = comptime!(raw.raw4.is_some());

    if has_lse {
        let mut lse = raw.raw4.as_mut().unwrap().as_owned::<Sum>();
        execute_plane_merge_typed::<Sum, Out, N, NO>(
            &mut out,
            ComptimeOption::new_Some(&mut lse),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            merge,
        );
    } else {
        execute_plane_merge_typed::<Sum, Out, N, NO>(
            &mut out,
            ComptimeOption::new_None(),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            merge,
        );
    }
}

#[cube]
fn execute_plane_merge_typed<Sum: Float, Out: Float, N: Size, NO: Size>(
    out: &mut Tensor<Vector<Out, NO>>,
    logsumexp: ComptimeOption<&mut Tensor<Sum>>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] merge: PlaneOnlineSoftmaxMergeMicrokernel,
) {
    let cube = partitioning.walk().region(0);
    let slot_box = SplitStateBox::new::<Sum>(
        slot_max,
        cube.origin(B),
        cube.origin(KV),
        cube.origin(G),
        cube.origin(Q),
        merge.queries(),
    );
    merge.runtime().merge::<Sum, Out, N, NO>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &slot_box,
        merge.splits(),
    );
}

/// Runs a cube-scope [`CubeDualContractNode`] (staged or unstaged).
#[cube]
pub fn execute_cube_dual_contract<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: CubeDualContractNode,
    #[comptime] storage: StageStorage,
) {
    match node.kind {
        CubeDualContractKind::Staged(microkernel) => {
            let define!(Sum) = elem_type_of::<EA>();
            let define!(Prob) = elem_type_of::<ER>();
            execute_cube_staged_entry::<Sum, Prob, D>(
                operands,
                served,
                logsumexp,
                partitioning,
                *microkernel,
                storage,
                node.visibility,
                node.compact,
            );
        }
        CubeDualContractKind::Unstaged {
            microkernel,
            value_dim_count,
        } => {
            let define!(Sum) = elem_type_of::<EA>();
            let define!(Eq) = elem_type_of::<EL>();
            let define!(Ek) = elem_type_of::<ER>();
            let define!(Ev) = operands.input2_element();
            let define!(Eo) = elem_type_of::<E>();
            execute_cube_unstaged_entry::<Sum, Eq, Ek, Ev, Eo, VO, D>(
                operands,
                served,
                logsumexp,
                partitioning,
                microkernel,
                value_dim_count,
                node.visibility,
                node.compact,
            );
        }
    }
}

#[cube]
fn execute_cube_staged_entry<Sum: Float, Prob: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
    #[comptime] compact: bool,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let out = served.tile();
    let rows = operands.u32_scalar(0usize);
    let max_row_blocks = operands.u32_scalar(1usize);
    let steps_total = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar();
    let has_run_ends = operands.has_raw_input1();

    if compact {
        let run_ends: ComptimeOption<&Tensor<u32>> = operands.optional_raw_input1_u32();
        let route = PackedTileRoute::from_partitioning(
            partitioning,
            &run_ends,
            rows,
            max_row_blocks,
            microkernel.seq_q(),
        );
        if route.valid {
            for sequence in partitioning.walk().routed(B, route.sequence) {
                for head in sequence {
                    for cube in head.walk().routed(Q, route.q_block) {
                        execute_cube_staged_one::<Sum, Prob>(
                            operands,
                            &cube,
                            partitioning,
                            &lhs,
                            &rhs0,
                            &rhs1,
                            &out,
                            lse,
                            &mask,
                            &step_bias,
                            rows,
                            steps_total,
                            scale,
                            microkernel,
                            storage.clone(),
                            visibility,
                            false,
                        );
                    }
                }
            }
        }
    } else {
        for sequence in partitioning {
            for cube in sequence {
                execute_cube_staged_one::<Sum, Prob>(
                    operands,
                    &cube,
                    partitioning,
                    &lhs,
                    &rhs0,
                    &rhs1,
                    &out,
                    lse,
                    &mask,
                    &step_bias,
                    rows,
                    steps_total,
                    scale,
                    microkernel,
                    storage.clone(),
                    visibility,
                    has_run_ends,
                );
            }
        }
    }
}

#[cube]
fn execute_cube_staged_one<Sum: Float, Prob: Float>(
    operands: &KernelOperands,
    cube: &Region,
    partitioning: &Partitioning,
    lhs: &Tile,
    rhs0: &Tile,
    rhs1: &Tile,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    step_bias: &ComptimeOption<Tile>,
    rows: u32,
    steps_total: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = visible_steps_from_operands(
        operands,
        mask,
        step_bias,
        cube,
        rows,
        steps_total,
        visibility,
        true,
    );
    if check_box_in_bounds {
        if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
            execute_cube_staged_active::<Sum, Prob>(
                cube,
                partitioning,
                lhs,
                rhs0,
                rhs1,
                out,
                lse,
                &visible,
                scale,
                microkernel,
                storage,
            );
        }
    } else {
        execute_cube_staged_active::<Sum, Prob>(
            cube,
            partitioning,
            lhs,
            rhs0,
            rhs1,
            out,
            lse,
            &visible,
            scale,
            microkernel,
            storage,
        );
    }
}

#[cube]
fn execute_cube_staged_active<Sum: Float, Prob: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    lhs: &Tile,
    rhs0: &Tile,
    rhs1: &Tile,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleSteps,
    scale: f32,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
) {
    let k = rhs0.within(S, 0, visible.attended() as usize);
    let v = rhs1.within(S, 0, visible.attended() as usize);
    let bias = visible.step_bias::<Sum>(
        partitioning,
        cube,
        microkernel.seq_q(),
        microkernel.seq_kv(),
    );
    let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.seq_kv());
    microkernel.runtime().dual_contract::<Sum, Prob>(
        cube,
        &out.at(cube),
        &lse.clone().map(|tile| tile.at(cube)),
        &lhs.at(cube),
        &k.at(cube),
        &v.at(cube),
        &bias.at(cube),
        steps,
        Sum::cast_from(scale),
        storage,
    );
}

#[cube]
fn execute_cube_unstaged_entry<
    Sum: Float,
    Eq: Float,
    Ek: Float,
    Ev: Float,
    Eo: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] compact: bool,
) {
    let lhs = operands.input0_tile(partitioning);
    let k = TileStepReader::<Ek>::from_tile(&operands.input1_tile(partitioning));
    let v = TileStepReader::<Ev>::from_tile(&operands.input2_tile(partitioning));
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let out = served.tile();
    let rows = operands.u32_scalar(0usize);
    let max_row_blocks = operands.u32_scalar(1usize);
    let steps_total = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar();
    let has_run_ends = operands.has_raw_input1();

    if compact {
        let run_ends: ComptimeOption<&Tensor<u32>> = operands.optional_raw_input1_u32();
        let route = PackedTileRoute::from_partitioning(
            partitioning,
            &run_ends,
            rows,
            max_row_blocks,
            microkernel.seq_q(),
        );
        if route.valid {
            for sequence in partitioning.walk().routed(B, route.sequence) {
                for head in sequence {
                    for cube in head.walk().routed(Q, route.q_block) {
                        execute_cube_unstaged_one::<Sum, Eq, Ek, Ev, Eo, N>(
                            operands,
                            &cube,
                            &lhs,
                            &k,
                            &v,
                            &out,
                            lse,
                            &mask,
                            &step_bias,
                            rows,
                            steps_total,
                            scale,
                            microkernel,
                            value_dim,
                            visibility,
                            false,
                        );
                    }
                }
            }
        }
    } else {
        for sequence in partitioning {
            for cube in sequence {
                execute_cube_unstaged_one::<Sum, Eq, Ek, Ev, Eo, N>(
                    operands,
                    &cube,
                    &lhs,
                    &k,
                    &v,
                    &out,
                    lse,
                    &mask,
                    &step_bias,
                    rows,
                    steps_total,
                    scale,
                    microkernel,
                    value_dim,
                    visibility,
                    has_run_ends,
                );
            }
        }
    }
}

#[cube]
fn execute_cube_unstaged_one<Sum: Float, Eq: Float, Ek: Float, Ev: Float, Eo: Float, N: Size>(
    operands: &KernelOperands,
    cube: &Region,
    lhs: &Tile,
    k: &TileStepReader<Ek>,
    v: &TileStepReader<Ev>,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    step_bias: &ComptimeOption<Tile>,
    rows: u32,
    steps_total: u32,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = visible_steps_from_operands(
        operands,
        mask,
        step_bias,
        cube,
        rows,
        steps_total,
        visibility,
        true,
    );
    if check_box_in_bounds {
        if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
            let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.region_keys());
            microkernel
                .runtime()
                .dual_contract::<Sum, Eq, Eo, N, TileStepReader<Ek>, TileStepReader<Ev>>(
                    cube,
                    &out.at(cube),
                    &lse.clone().map(|tile| tile.at(cube)),
                    &lhs.at(cube),
                    k,
                    v,
                    &visible,
                    steps,
                    Sum::cast_from(scale),
                    value_dim,
                );
        }
    } else {
        let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.region_keys());
        microkernel
            .runtime()
            .dual_contract::<Sum, Eq, Eo, N, TileStepReader<Ek>, TileStepReader<Ev>>(
                cube,
                &out.at(cube),
                &lse.clone().map(|tile| tile.at(cube)),
                &lhs.at(cube),
                k,
                v,
                &visible,
                steps,
                Sum::cast_from(scale),
                value_dim,
            );
    }
}

/// Runs a hypercube-scope [`HypercubeDualContractNode`] with uniform control flow so every cube
/// reaches `served.finish()`.
#[cube]
pub fn execute_hypercube_dual_contract<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    arrivals: ComptimeOption<&[Atomic<u32>]>,
    partitioning: &Partitioning,
    #[comptime] node: HypercubeDualContractNode,
    #[comptime] storage: StageStorage,
) {
    let raw = raw_outputs.as_mut().unwrap();
    match node.kind {
        HypercubeDualContractKind::LastArrivalUnstaged {
            microkernel,
            merge,
            packed,
        } => {
            execute_hypercube_last_arrival_unstaged::<EA, EL, ER, E, VO>(
                operands,
                raw,
                arrivals.unwrap(),
                partitioning,
                microkernel,
                merge,
                node.visibility,
                packed,
            );
        }
        HypercubeDualContractKind::PartialUnstaged {
            microkernel,
            cube_count,
            value_dim_count,
            packed,
        } => {
            execute_hypercube_partial_unstaged::<EA, EL, ER, VO>(
                operands,
                raw,
                partitioning,
                microkernel,
                cube_count,
                value_dim_count,
                node.visibility,
                packed,
            );
        }
        HypercubeDualContractKind::PartialStaged {
            microkernel,
            cube_count,
        } => {
            execute_hypercube_partial_staged::<EA, ER, D>(
                operands,
                served,
                raw,
                partitioning,
                microkernel,
                cube_count,
                node.visibility,
                storage,
            );
        }
        HypercubeDualContractKind::LastArrivalStaged {
            microkernel,
            cube_count,
        } => {
            execute_hypercube_last_arrival_staged::<EA, ER, E, D>(
                operands,
                served,
                aux0,
                raw,
                arrivals.unwrap(),
                partitioning,
                microkernel,
                cube_count,
                node.visibility,
                storage,
            );
        }
        HypercubeDualContractKind::StreamStaged {
            microkernel,
            split_count,
        } => {
            execute_hypercube_stream_staged::<EA, ER, E, D>(
                operands,
                served,
                aux0,
                raw,
                arrivals.unwrap(),
                partitioning,
                microkernel,
                split_count,
                node.visibility,
                storage,
            );
        }
    }
}

#[cube]
fn execute_hypercube_last_arrival_unstaged<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    N: Size,
>(
    operands: &KernelOperands,
    raw: &mut RawOutputs,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] merge: HypercubeOnlineSoftmaxMergeMicrokernel,
    #[comptime] visibility: BandVisibility,
    #[comptime] packed: bool,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Eq) = elem_type_of::<EL>();
    let define!(Eo) = elem_type_of::<E>();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    let mut out = raw
        .raw3
        .as_mut()
        .unwrap()
        .as_owned::<Vector<Eo, Const<1>>>();

    if packed {
        let key = PackedCodebookStepReader {
            tile: operands.input1_tile(partitioning),
            fixup: operands.optional_input3_tile(partitioning),
        };
        let value = PackedCodebookStepReader {
            tile: operands.input2_tile(partitioning),
            fixup: ComptimeOption::new_None(),
        };
        execute_hypercube_last_arrival_reads::<
            Sum,
            Eq,
            Eo,
            N,
            PackedCodebookStepReader,
            PackedCodebookStepReader,
        >(
            operands,
            &key,
            &value,
            &mut out,
            ComptimeOption::new_None(),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            arrivals,
            partitioning,
            microkernel,
            merge,
            visibility,
        );
    } else {
        let define!(Ek) = elem_type_of::<ER>();
        let define!(Ev) = operands.input2_element();
        let key = TileStepReader::<Ek>::from_tile(&operands.input1_tile(partitioning));
        let value = TileStepReader::<Ev>::from_tile(&operands.input2_tile(partitioning));
        let has_lse = comptime!(raw.raw4.is_some());
        if has_lse {
            let mut lse = raw.raw4.as_mut().unwrap().as_owned::<Sum>();
            execute_hypercube_last_arrival_reads::<
                Sum,
                Eq,
                Eo,
                N,
                TileStepReader<Ek>,
                TileStepReader<Ev>,
            >(
                operands,
                &key,
                &value,
                &mut out,
                ComptimeOption::new_Some(&mut lse),
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                arrivals,
                partitioning,
                microkernel,
                merge,
                visibility,
            );
        } else {
            execute_hypercube_last_arrival_reads::<
                Sum,
                Eq,
                Eo,
                N,
                TileStepReader<Ek>,
                TileStepReader<Ev>,
            >(
                operands,
                &key,
                &value,
                &mut out,
                ComptimeOption::new_None(),
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                arrivals,
                partitioning,
                microkernel,
                merge,
                visibility,
            );
        }
    }
}

#[cube]
fn execute_hypercube_last_arrival_reads<
    Sum: Float,
    Eq: Float,
    Eo: Float,
    N: Size,
    K: CodebookStepReader<N>,
    V: CodebookStepReader<N>,
>(
    operands: &KernelOperands,
    key: &K,
    value: &V,
    out: &mut Tensor<Vector<Eo, Const<1>>>,
    logsumexp: ComptimeOption<&mut Tensor<Sum>>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] merge: HypercubeOnlineSoftmaxMergeMicrokernel,
    #[comptime] visibility: BandVisibility,
) {
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let packed_rows = operands.has_raw_input1();
    let run = row_run_walk(partitioning, packed_rows);
    let first_step = run.region(0);
    let lhs = operands.input0_tile(partitioning);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = visible_steps_from_operands(
        operands,
        &mask,
        &step_bias,
        &first_step,
        rows,
        steps_total,
        visibility,
        packed_rows,
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if !cube_is_idle(&first_step, &visible, &turn, packed_rows) {
        let slot_box = microkernel
            .runtime()
            .dual_contract_partial::<Sum, Eq, N, K, V>(
                run.range(turn.walk_start, turn.step_count),
                turn.cube_slot,
                &lhs.at(&first_step),
                key,
                value,
                &visible,
                Sum::cast_from(scale),
                slot_out,
                slot_max,
                slot_sum,
                merge.plane().splits(),
                merge.plane().val_dim(),
            );
        let slot_box = output_slot_box(slot_box, &visible, packed_rows);
        merge.runtime().merge::<Sum, Eo, N, Const<1>>(
            &slot_box,
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            arrivals,
            turn.active_cube_count,
        );
    }
}

#[cube]
fn row_run_walk(partitioning: &Partitioning, #[comptime] packed_rows: bool) -> Walk {
    if packed_rows {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    }
}

#[cube]
fn cube_is_idle(
    first_step: &Region,
    visible: &VisibleSteps,
    turn: &InterleavedStepTurn,
    #[comptime] packed_rows: bool,
) -> bool {
    let turn_idle = turn.cube_slot >= turn.active_cube_count;
    if packed_rows {
        first_step.origin(Q) >= visible.seq_q() as usize || turn_idle
    } else {
        turn_idle
    }
}

#[cube]
fn output_slot_box(
    slot_box: SplitStateBox,
    visible: &VisibleSteps,
    #[comptime] packed_rows: bool,
) -> SplitStateBox {
    if packed_rows {
        slot_box.in_output_run(visible.first_query() as usize, visible.seq_q() as usize)
    } else {
        slot_box
    }
}

#[cube]
fn execute_hypercube_partial_unstaged<EA: Numeric, EL: Numeric, ER: Numeric, N: Size>(
    operands: &KernelOperands,
    raw: &mut RawOutputs,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] packed: bool,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Eq) = elem_type_of::<EL>();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();

    if packed {
        let key = PackedCodebookStepReader {
            tile: operands.input1_tile(partitioning),
            fixup: operands.optional_input3_tile(partitioning),
        };
        let value = PackedCodebookStepReader {
            tile: operands.input2_tile(partitioning),
            fixup: ComptimeOption::new_None(),
        };
        execute_hypercube_partial_reads::<
            Sum,
            Eq,
            N,
            PackedCodebookStepReader,
            PackedCodebookStepReader,
        >(
            operands,
            &key,
            &value,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            microkernel,
            cubes,
            val_dim,
            visibility,
        );
    } else {
        let define!(Ek) = elem_type_of::<ER>();
        let define!(Ev) = operands.input2_element();
        let key = TileStepReader::<Ek>::from_tile(&operands.input1_tile(partitioning));
        let value = TileStepReader::<Ev>::from_tile(&operands.input2_tile(partitioning));
        execute_hypercube_partial_reads::<Sum, Eq, N, TileStepReader<Ek>, TileStepReader<Ev>>(
            operands,
            &key,
            &value,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            microkernel,
            cubes,
            val_dim,
            visibility,
        );
    }
}

#[cube]
fn execute_hypercube_partial_reads<
    Sum: Float,
    Eq: Float,
    N: Size,
    K: CodebookStepReader<N>,
    V: CodebookStepReader<N>,
>(
    operands: &KernelOperands,
    key: &K,
    value: &V,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: BandVisibility,
) {
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let run = partitioning.walk();
    let first_step = run.region(0);
    let lhs = operands.input0_tile(partitioning);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = visible_steps_from_operands(
        operands,
        &mask,
        &step_bias,
        &first_step,
        rows,
        steps_total,
        visibility,
        false,
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        cubes,
    );
    let _ = microkernel
        .runtime()
        .dual_contract_partial::<Sum, Eq, N, K, V>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            &lhs.at(&first_step),
            key,
            value,
            &visible,
            Sum::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            val_dim,
        );
}

#[cube]
fn execute_hypercube_partial_staged<EA: Numeric, ER: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    raw: &mut RawOutputs,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Prob) = elem_type_of::<ER>();
    let size!(N) = raw.raw0.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    execute_hypercube_partial_staged_typed::<Sum, Prob, N, D>(
        operands,
        served,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        partitioning,
        microkernel,
        cubes,
        visibility,
        storage,
    );
}

#[cube]
fn execute_hypercube_partial_staged_typed<
    Sum: Float,
    Prob: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let run = partitioning.walk();
    let first_step = run.region(0);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();
    let visible = visible_steps_from_operands(
        operands,
        &mask,
        &step_bias,
        &first_step,
        rows,
        steps_total,
        visibility,
        false,
    );
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands
        .input1_tile(partitioning)
        .within(S, 0, visible.attended() as usize);
    let rhs1 = operands
        .input2_tile(partitioning)
        .within(S, 0, visible.attended() as usize);
    let out = served.tile();
    let bias = visible.step_bias::<Sum>(
        partitioning,
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );
    let _ = microkernel.runtime().dual_contract_partial::<Sum, Prob, N>(
        partitioning,
        &out.at(&first_step),
        &lhs.at(&first_step),
        &rhs0,
        &rhs1,
        &bias,
        turn,
        Sum::cast_from(scale),
        slot_out,
        slot_max,
        slot_sum,
        cubes,
        storage,
    );
}

/// Runs hypercube-scope staged last-arrival dual contraction with uniform control flow: cubes past
/// `turn.active_cube_count` skip the staged body and fall through cleanly to `served.finish()`.
#[cube]
fn execute_hypercube_last_arrival_staged<
    EA: Numeric,
    ER: Numeric,
    E: Numeric,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    raw: &mut RawOutputs,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Prob) = elem_type_of::<ER>();
    let define!(Out) = elem_type_of::<E>();
    let size!(N) = raw.raw0.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    execute_hypercube_last_arrival_staged_typed::<Sum, Prob, Out, N, D>(
        operands,
        served,
        logsumexp,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        arrivals,
        partitioning,
        microkernel,
        cubes,
        visibility,
        storage,
    );
}

#[cube]
fn execute_hypercube_last_arrival_staged_typed<
    Sum: Float,
    Prob: Float,
    Out: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let run = partitioning.walk();
    let first_step = run.region(0);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();
    let visible = visible_steps_from_operands(
        operands,
        &mask,
        &step_bias,
        &first_step,
        rows,
        steps_total,
        visibility,
        false,
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );
    if turn.cube_slot < turn.active_cube_count {
        let lhs = operands.input0_tile(partitioning);
        let rhs0 = operands
            .input1_tile(partitioning)
            .within(S, 0, visible.attended() as usize);
        let rhs1 = operands
            .input2_tile(partitioning)
            .within(S, 0, visible.attended() as usize);
        let out = served.tile();
        let bias = visible.step_bias::<Sum>(
            partitioning,
            &first_step,
            microkernel.cube().seq_q(),
            microkernel.cube().seq_kv(),
        );
        microkernel
            .runtime()
            .dual_contract_last_arrival::<Sum, Prob, Out, N>(
                partitioning,
                &out.at(&first_step),
                &lse.clone().map(|tile| tile.at(&first_step)),
                &lhs.at(&first_step),
                &rhs0,
                &rhs1,
                &bias,
                turn,
                Sum::cast_from(scale),
                slot_out,
                slot_max,
                slot_sum,
                arrivals,
                cubes,
                storage,
            );
    }
}

#[cube]
fn execute_hypercube_stream_staged<EA: Numeric, ER: Numeric, E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    raw: &mut RawOutputs,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Prob) = elem_type_of::<ER>();
    let define!(Out) = elem_type_of::<E>();
    let size!(N) = raw.raw0.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    execute_hypercube_stream_staged_typed::<Sum, Prob, Out, N, D>(
        operands,
        served,
        logsumexp,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        arrivals,
        partitioning,
        microkernel,
        splits,
        visibility,
        storage,
    );
}

#[cube]
fn execute_hypercube_stream_staged_typed<
    Sum: Float,
    Prob: Float,
    Out: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
) {
    let mask = operands.optional_input4_tile(partitioning);
    let step_bias = operands.optional_input5_tile(partitioning);
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out = served.tile();
    let len = operands.raw_input0().as_tensor::<u32>();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();
    let steps_per_block = microkernel.cube().seq_kv();

    let mut longest = 1usize;
    for b in 0..len.shape(0) {
        let attended = VisibleSteps::attended_length(len, b, steps_total) as usize;
        longest = longest.max(VisibleSteps::max_key_steps(
            attended,
            microkernel.cube().seq_q(),
            steps_per_block,
            visibility,
        ));
    }

    let portion = partitioning.walk().portion_of(longest);
    for i in 0..portion.touched() {
        let cube = portion.region(i);
        let (from, steps) = portion.nth_steps(i);
        let (first, holders) = portion.nth_holders(i);

        let visible = visible_steps_from_operands(
            operands,
            &mask,
            &step_bias,
            &cube,
            rows,
            steps_total,
            visibility,
            false,
        );
        let k = rhs0.within(S, 0, visible.attended() as usize);
        let v = rhs1.within(S, 0, visible.attended() as usize);
        let bias = visible.step_bias::<Sum>(
            partitioning,
            &cube,
            microkernel.cube().seq_q(),
            steps_per_block,
        );
        let taken = visible
            .key_steps(&cube, microkernel.cube().seq_q(), steps_per_block)
            .slice(from, steps);

        microkernel
            .runtime()
            .dual_contract_shared::<Sum, Prob, Out, N>(
                &cube,
                taken,
                &out.at(&cube),
                &lse.clone().map(|tile| tile.at(&cube)),
                &lhs.at(&cube),
                &k.at(&cube),
                &v.at(&cube),
                &bias.at(&cube),
                Sum::cast_from(scale),
                slot_out,
                slot_max,
                slot_sum,
                arrivals,
                portion.nth_index(i),
                portion.run() - first,
                holders,
                splits,
                storage.clone(),
            );
    }
}
