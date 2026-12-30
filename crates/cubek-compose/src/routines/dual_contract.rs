//! Shared `#[cube]` execution helpers for forward streaming dual contractions (unit, cube,
//! hypercube) and plane-scope online-softmax partial-state merges.

use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::codebook::{CodebookStepReader, PackedCodebookStepReader, TileStepReader};
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernel, CubeStagedRegistersDualContractMicrokernel,
    CubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::{B, DV, G, InterleavedStepTurn, KV, Q, S, VisibleSteps};
use cubek_microkernel::online_softmax_merge::SplitStateBox;
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::row_reduce::window_optional;
use cubek_std::band::BandVisibility;

use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::launch::raw_owned;
use crate::launch::raw_tensor::RawTensor;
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
pub fn elem_type_of<E: Numeric>() -> comptime_type!(ElemType) {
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
    let run_ends: ComptimeOption<&Tensor<u32>> = if with_run_ends {
        operands.optional_raw_input1_u32()
    } else {
        ComptimeOption::new_None()
    };
    let lookahead = operands.optional_raw_input2_u32();
    VisibleSteps::new(
        len, &run_ends, owner, row_count, step_count, mask, visibility,
    )
    .with_distance_bias(step_bias)
    .with_lookahead(&lookahead)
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
    let scale = Sum::cast_from(operands.f32_scalar());
    let (seq_q, seq_kv) = comptime!((node.microkernel.seq_q(), node.microkernel.seq_kv()));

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
        let attended = visible.attended() as usize;
        let k = rhs0.within(S, 0, attended);
        let v = rhs1.within(S, 0, attended);
        let bias = visible.bias::<Sum>(partitioning);
        let steps = visible.key_steps(&unit, seq_q, seq_kv);
        let lse_unit = window_optional(lse, &unit);

        node.microkernel.runtime().dual_contract::<Sum>(
            &unit,
            &out.at(&unit),
            &lse_unit,
            &lhs.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &bias.at(&unit),
            steps,
            scale,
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
    let size!(NO) = raw.raw3_ref().vector_size();
    let mut slot_out = raw.raw0_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1_owned::<Sum>();
    let mut slot_sum = raw.raw2_owned::<Sum>();
    let mut out = raw.raw3_owned::<Vector<Out, NO>>();
    execute_plane_merge_typed::<Sum, Out, N, NO>(
        &mut out,
        &mut raw.raw4,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        partitioning,
        merge,
    );
}

#[cube]
fn execute_plane_merge_typed<Sum: Float, Out: Float, N: Size, NO: Size>(
    out: &mut Tensor<Vector<Out, NO>>,
    raw_lse: &mut ComptimeOption<RawTensor>,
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
    let splits = merge.splits();
    let runtime = merge.runtime();
    if comptime!(raw_lse.is_some()) {
        let mut lse = raw_owned::<Sum>(raw_lse);
        runtime.merge::<Sum, Out, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            ComptimeOption::new_Some(&mut lse),
            &slot_box,
            splits,
        );
    } else {
        runtime.merge::<Sum, Out, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            ComptimeOption::new_None(),
            &slot_box,
            splits,
        );
    }
}

/// The microkernel a cube-staged dual contraction runs on each cube's box.
#[derive(Debug, Clone, Copy)]
#[allow(
    clippy::large_enum_variant,
    reason = "a compile-time argument handed down by copy, which a box is not"
)]
enum StagedCubeKind {
    /// Plane fragments contract the stages.
    Fragments(CubeStagedDualContractMicrokernel),
    /// Units contract the stages in their registers.
    Registers(CubeStagedRegistersDualContractMicrokernel),
}

impl StagedCubeKind {
    /// Rows of one group head in a cube's box.
    fn seq_q(&self) -> usize {
        match self {
            Self::Fragments(microkernel) => microkernel.seq_q(),
            Self::Registers(microkernel) => microkernel.seq_q(),
        }
    }

    /// Steps one stage holds.
    fn seq_kv(&self) -> usize {
        match self {
            Self::Fragments(microkernel) => microkernel.seq_kv(),
            Self::Registers(microkernel) => microkernel.seq_kv(),
        }
    }
}

/// Runs a cube-scope [`CubeDualContractNode`] of any [`CubeDualContractKind`].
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
                comptime!(StagedCubeKind::Fragments(*microkernel)),
                storage,
                node.visibility,
                node.compact,
            );
        }
        CubeDualContractKind::StagedRegisters(microkernel) => {
            let define!(Sum) = elem_type_of::<EA>();
            let define!(Prob) = elem_type_of::<ER>();
            execute_cube_staged_entry::<Sum, Prob, D>(
                operands,
                served,
                logsumexp,
                partitioning,
                comptime!(StagedCubeKind::Registers(*microkernel)),
                storage,
                node.visibility,
                node.compact,
            );
        }
        CubeDualContractKind::Unstaged { microkernel } => {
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
    #[comptime] microkernel: StagedCubeKind,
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
        execute_cube_staged_compact::<Sum, Prob>(
            operands,
            partitioning,
            &lhs,
            &rhs0,
            &rhs1,
            &out,
            lse,
            &mask,
            &step_bias,
            rows,
            max_row_blocks,
            steps_total,
            scale,
            microkernel,
            storage,
            visibility,
        );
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
fn execute_cube_staged_compact<Sum: Float, Prob: Float>(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    lhs: &Tile,
    rhs0: &Tile,
    rhs1: &Tile,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    step_bias: &ComptimeOption<Tile>,
    rows: u32,
    max_row_blocks: u32,
    steps_total: u32,
    scale: f32,
    #[comptime] microkernel: StagedCubeKind,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
) {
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
                        lhs,
                        rhs0,
                        rhs1,
                        out,
                        lse,
                        mask,
                        step_bias,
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
    #[comptime] microkernel: StagedCubeKind,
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
        execute_cube_staged_checked::<Sum, Prob>(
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
fn box_in_bounds(cube: &Region, visible: &VisibleSteps) -> bool {
    u32::cast_from(cube.origin(Q)) < visible.seq_q()
}

#[cube]
fn execute_cube_staged_checked<Sum: Float, Prob: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    lhs: &Tile,
    rhs0: &Tile,
    rhs1: &Tile,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleSteps,
    scale: f32,
    #[comptime] microkernel: StagedCubeKind,
    #[comptime] storage: StageStorage,
) {
    if box_in_bounds(cube, visible) {
        execute_cube_staged_active::<Sum, Prob>(
            cube,
            partitioning,
            lhs,
            rhs0,
            rhs1,
            out,
            lse,
            visible,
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
    #[comptime] microkernel: StagedCubeKind,
    #[comptime] storage: StageStorage,
) {
    let attended = visible.attended() as usize;
    let k = rhs0.within(S, 0, attended);
    let v = rhs1.within(S, 0, attended);
    let (seq_q, seq_kv) = comptime!((microkernel.seq_q(), microkernel.seq_kv()));
    let steps = visible.key_steps(cube, seq_q, seq_kv);
    let lse_cube = window_optional(lse, cube);
    let scale = Sum::cast_from(scale);
    match microkernel {
        StagedCubeKind::Fragments(microkernel) => {
            let bias = visible.step_bias::<Sum>(partitioning, cube, seq_q, seq_kv);
            microkernel.runtime().dual_contract::<Sum, Prob>(
                cube,
                &out.at(cube),
                &lse_cube,
                &lhs.at(cube),
                &k.at(cube),
                &v.at(cube),
                &bias.at(cube),
                steps,
                scale,
                storage,
            );
        }
        StagedCubeKind::Registers(microkernel) => {
            microkernel.runtime().dual_contract::<Sum>(
                cube,
                &out.at(cube),
                &lse_cube,
                &lhs.at(cube),
                &k.at(cube),
                &v.at(cube),
                visible,
                steps,
                scale,
                storage,
            );
        }
    }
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
        execute_cube_unstaged_compact::<Sum, Eq, Ek, Ev, Eo, N>(
            operands,
            partitioning,
            &lhs,
            &k,
            &v,
            &out,
            lse,
            &mask,
            &step_bias,
            rows,
            max_row_blocks,
            steps_total,
            scale,
            microkernel,
            visibility,
        );
    } else {
        for sequence in partitioning {
            for cube in sequence {
                execute_cube_unstaged_one::<Sum, Eq, Ek, Ev, Eo, N>(
                    operands,
                    &cube,
                    partitioning,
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
                    visibility,
                    has_run_ends,
                );
            }
        }
    }
}

#[cube]
fn execute_cube_unstaged_compact<
    Sum: Float,
    Eq: Float,
    Ek: Float,
    Ev: Float,
    Eo: Float,
    N: Size,
>(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    lhs: &Tile,
    k: &TileStepReader<Ek>,
    v: &TileStepReader<Ev>,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    step_bias: &ComptimeOption<Tile>,
    rows: u32,
    max_row_blocks: u32,
    steps_total: u32,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
    #[comptime] visibility: BandVisibility,
) {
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
                        partitioning,
                        lhs,
                        k,
                        v,
                        out,
                        lse,
                        mask,
                        step_bias,
                        rows,
                        steps_total,
                        scale,
                        microkernel,
                        visibility,
                        false,
                    );
                }
            }
        }
    }
}

#[cube]
fn execute_cube_unstaged_one<Sum: Float, Eq: Float, Ek: Float, Ev: Float, Eo: Float, N: Size>(
    operands: &KernelOperands,
    cube: &Region,
    partitioning: &Partitioning,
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
        execute_cube_unstaged_checked::<Sum, Eq, Ek, Ev, Eo, N>(
            cube,
            partitioning,
            lhs,
            k,
            v,
            out,
            lse,
            &visible,
            scale,
            microkernel,
        );
    } else {
        execute_cube_unstaged_active::<Sum, Eq, Ek, Ev, Eo, N>(
            cube,
            partitioning,
            lhs,
            k,
            v,
            out,
            lse,
            &visible,
            scale,
            microkernel,
        );
    }
}

#[cube]
fn execute_cube_unstaged_checked<
    Sum: Float,
    Eq: Float,
    Ek: Float,
    Ev: Float,
    Eo: Float,
    N: Size,
>(
    cube: &Region,
    partitioning: &Partitioning,
    lhs: &Tile,
    k: &TileStepReader<Ek>,
    v: &TileStepReader<Ev>,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleSteps,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) {
    if box_in_bounds(cube, visible) {
        execute_cube_unstaged_active::<Sum, Eq, Ek, Ev, Eo, N>(
            cube,
            partitioning,
            lhs,
            k,
            v,
            out,
            lse,
            visible,
            scale,
            microkernel,
        );
    }
}

#[cube]
fn execute_cube_unstaged_active<Sum: Float, Eq: Float, Ek: Float, Ev: Float, Eo: Float, N: Size>(
    cube: &Region,
    partitioning: &Partitioning,
    lhs: &Tile,
    k: &TileStepReader<Ek>,
    v: &TileStepReader<Ev>,
    out: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleSteps,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) {
    let (seq_q, region_keys) = comptime!((microkernel.seq_q(), microkernel.region_keys()));
    let steps = visible.key_steps(cube, seq_q, region_keys);
    let value_dim = comptime!(partitioning.space().extent(DV));
    let lse_cube = window_optional(lse, cube);
    let scale = Sum::cast_from(scale);
    microkernel
        .runtime()
        .dual_contract::<Sum, Eq, Eo, N, TileStepReader<Ek>, TileStepReader<Ev>>(
            cube,
            &out.at(cube),
            &lse_cube,
            &lhs.at(cube),
            k,
            v,
            visible,
            steps,
            scale,
            value_dim,
        );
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
            packed,
        } => {
            execute_hypercube_partial_unstaged::<EA, EL, ER, VO>(
                operands,
                raw,
                partitioning,
                microkernel,
                cube_count,
                node.visibility,
                packed,
            );
        }
        HypercubeDualContractKind::PartialStaged {
            microkernel,
            cube_count,
        } => {
            execute_hypercube_staged::<EA, ER, E, D>(
                operands,
                served,
                aux0,
                raw,
                ComptimeOption::new_None(),
                partitioning,
                microkernel,
                cube_count,
                node.visibility,
                storage,
                false,
            );
        }
        HypercubeDualContractKind::LastArrivalStaged {
            microkernel,
            cube_count,
        } => {
            execute_hypercube_staged::<EA, ER, E, D>(
                operands,
                served,
                aux0,
                raw,
                arrivals,
                partitioning,
                microkernel,
                cube_count,
                node.visibility,
                storage,
                false,
            );
        }
        HypercubeDualContractKind::StreamStaged {
            microkernel,
            split_count,
        } => {
            execute_hypercube_staged::<EA, ER, E, D>(
                operands,
                served,
                aux0,
                raw,
                arrivals,
                partitioning,
                microkernel,
                split_count,
                node.visibility,
                storage,
                true,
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
    let mut slot_out = raw.raw0_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1_owned::<Sum>();
    let mut slot_sum = raw.raw2_owned::<Sum>();
    let mut out = raw.raw3_owned::<Vector<Eo, Const<1>>>();

    if packed {
        let key = PackedCodebookStepReader::new(
            operands.input1_tile(partitioning),
            operands.optional_input3_tile(partitioning),
        );
        let value = PackedCodebookStepReader::new(
            operands.input2_tile(partitioning),
            ComptimeOption::new_None(),
        );
        let mut no_lse: ComptimeOption<RawTensor> = ComptimeOption::new_None();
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
            &mut no_lse,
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
            &mut raw.raw4,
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
    raw_lse: &mut ComptimeOption<RawTensor>,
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
        execute_hypercube_last_arrival_active::<Sum, Eq, Eo, N, K, V>(
            run,
            &first_step,
            &lhs,
            key,
            value,
            &visible,
            &turn,
            scale,
            out,
            raw_lse,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            microkernel,
            merge,
            packed_rows,
        );
    }
}

#[cube]
fn execute_hypercube_last_arrival_active<
    Sum: Float,
    Eq: Float,
    Eo: Float,
    N: Size,
    K: CodebookStepReader<N>,
    V: CodebookStepReader<N>,
>(
    run: Walk,
    first_step: &Region,
    lhs: &Tile,
    key: &K,
    value: &V,
    visible: &VisibleSteps,
    turn: &InterleavedStepTurn,
    scale: f32,
    out: &mut Tensor<Vector<Eo, Const<1>>>,
    raw_lse: &mut ComptimeOption<RawTensor>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] merge: HypercubeOnlineSoftmaxMergeMicrokernel,
    #[comptime] packed_rows: bool,
) {
    let (splits, val_dim) = comptime!((merge.plane().splits(), merge.plane().val_dim()));
    let slot_box = microkernel
        .runtime()
        .dual_contract_partial::<Sum, Eq, N, K, V>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            &lhs.at(first_step),
            key,
            value,
            visible,
            Sum::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            splits,
            val_dim,
        );
    let slot_box = output_slot_box(slot_box, visible, packed_rows);
    let runtime = merge.runtime();
    if comptime!(raw_lse.is_some()) {
        let mut lse = raw_owned::<Sum>(raw_lse);
        runtime.merge::<Sum, Eo, N, Const<1>>(
            &slot_box,
            slot_out,
            slot_max,
            slot_sum,
            out,
            ComptimeOption::new_Some(&mut lse),
            arrivals,
            turn.active_cube_count,
        );
    } else {
        runtime.merge::<Sum, Eo, N, Const<1>>(
            &slot_box,
            slot_out,
            slot_max,
            slot_sum,
            out,
            ComptimeOption::new_None(),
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
    #[comptime] visibility: BandVisibility,
    #[comptime] packed: bool,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Eq) = elem_type_of::<EL>();
    let mut slot_out = raw.raw0_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1_owned::<Sum>();
    let mut slot_sum = raw.raw2_owned::<Sum>();

    if packed {
        let key = PackedCodebookStepReader::new(
            operands.input1_tile(partitioning),
            operands.optional_input3_tile(partitioning),
        );
        let value = PackedCodebookStepReader::new(
            operands.input2_tile(partitioning),
            ComptimeOption::new_None(),
        );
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
    let val_dim = comptime!(partitioning.space().extent(DV));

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
fn execute_hypercube_staged<EA: Numeric, ER: Numeric, E: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    raw: &mut RawOutputs,
    arrivals: ComptimeOption<&[Atomic<u32>]>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] count: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] storage: StageStorage,
    #[comptime] stream: bool,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Prob) = elem_type_of::<ER>();
    let define!(Out) = elem_type_of::<E>();
    let size!(N) = raw.raw0_ref().vector_size();
    let mut slot_out = raw.raw0_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1_owned::<Sum>();
    let mut slot_sum = raw.raw2_owned::<Sum>();
    if stream {
        execute_hypercube_stream_staged_typed::<Sum, Prob, Out, N, D>(
            operands,
            served,
            logsumexp,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            arrivals.unwrap(),
            partitioning,
            microkernel,
            count,
            visibility,
            storage,
        );
    } else {
        execute_hypercube_split_staged_typed::<Sum, Prob, Out, N, D>(
            operands,
            served,
            logsumexp,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            arrivals,
            partitioning,
            microkernel,
            count,
            visibility,
            storage,
        );
    }
}

/// Runs hypercube-scope staged split dual contraction (`PartialStaged` when `arrivals` is absent,
/// or uniform-control-flow `LastArrivalStaged` when `arrivals` is present).
#[cube]
fn execute_hypercube_split_staged_typed<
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
    arrivals: ComptimeOption<&[Atomic<u32>]>,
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
    if comptime!(arrivals.is_some()) {
        execute_hypercube_split_staged_arriving::<Sum, Prob, Out, N, D>(
            operands,
            served,
            lse,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            partitioning,
            &first_step,
            &visible,
            turn,
            scale,
            microkernel,
            cubes,
            storage,
        );
    } else {
        execute_hypercube_split_staged_active::<Sum, Prob, Out, N, D>(
            operands,
            served,
            lse,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            partitioning,
            &first_step,
            &visible,
            turn,
            scale,
            microkernel,
            cubes,
            storage,
        );
    }
}

#[cube]
fn execute_hypercube_split_staged_arriving<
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
    arrivals: ComptimeOption<&[Atomic<u32>]>,
    partitioning: &Partitioning,
    first_step: &Region,
    visible: &VisibleSteps,
    turn: InterleavedStepTurn,
    scale: f32,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] storage: StageStorage,
) {
    if turn.cube_slot < turn.active_cube_count {
        execute_hypercube_split_staged_active::<Sum, Prob, Out, N, D>(
            operands,
            served,
            lse,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            partitioning,
            first_step,
            visible,
            turn,
            scale,
            microkernel,
            cubes,
            storage,
        );
    }
}

#[cube]
fn execute_hypercube_split_staged_active<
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
    arrivals: ComptimeOption<&[Atomic<u32>]>,
    partitioning: &Partitioning,
    first_step: &Region,
    visible: &VisibleSteps,
    turn: InterleavedStepTurn,
    scale: f32,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] storage: StageStorage,
) {
    let attended = visible.attended() as usize;
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning).within(S, 0, attended);
    let rhs1 = operands.input2_tile(partitioning).within(S, 0, attended);
    let out = served.tile();
    let (seq_q, seq_kv) = comptime!((microkernel.cube().seq_q(), microkernel.cube().seq_kv()));
    let bias = visible.step_bias::<Sum>(partitioning, first_step, seq_q, seq_kv);
    let out_step = out.at(first_step);
    let lhs_step = lhs.at(first_step);
    let scale = Sum::cast_from(scale);
    let runtime = microkernel.runtime();
    if comptime!(arrivals.is_some()) {
        let lse_step = window_optional(lse, first_step);
        runtime.dual_contract_last_arrival::<Sum, Prob, Out, N>(
            partitioning,
            &out_step,
            &lse_step,
            &lhs_step,
            &rhs0,
            &rhs1,
            &bias,
            turn,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            arrivals.unwrap(),
            cubes,
            storage,
        );
    } else {
        let _ = runtime.dual_contract_partial::<Sum, Prob, N>(
            partitioning,
            &out_step,
            &lhs_step,
            &rhs0,
            &rhs1,
            &bias,
            turn,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            storage,
        );
    }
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
    let scale = Sum::cast_from(operands.f32_scalar());
    let (seq_q, steps_per_block) =
        comptime!((microkernel.cube().seq_q(), microkernel.cube().seq_kv()));
    let runtime = microkernel.runtime();

    // A lookahead widens a box past what its window spans.
    let has_lookahead = operands.has_raw_input2();
    let walked = comptime!(if has_lookahead {
        BandVisibility::All
    } else {
        visibility
    });
    let longest = max_stream_key_steps(len, steps_total, seq_q, steps_per_block, walked);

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
        let attended = visible.attended() as usize;
        let k = rhs0.within(S, 0, attended);
        let v = rhs1.within(S, 0, attended);
        let bias = visible.step_bias::<Sum>(partitioning, &cube, seq_q, steps_per_block);
        let taken = visible
            .key_steps(&cube, seq_q, steps_per_block)
            .slice(from, steps);
        let lse_cube = window_optional(lse, &cube);

        runtime.dual_contract_shared::<Sum, Prob, Out, N>(
            &cube,
            taken,
            &out.at(&cube),
            &lse_cube,
            &lhs.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &bias.at(&cube),
            scale,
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

#[cube]
fn max_stream_key_steps(
    len: &Tensor<u32>,
    steps_total: u32,
    #[comptime] seq_q: usize,
    #[comptime] steps_per_block: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    let mut longest = 1usize;
    for b in 0..len.shape(0) {
        let attended = VisibleSteps::attended_length(len, b, steps_total) as usize;
        longest = longest.max(VisibleSteps::max_key_steps(
            attended,
            seq_q,
            steps_per_block,
            visibility,
        ));
    }
    longest
}
