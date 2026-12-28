//! Shared `#[cube]` execution helpers for recomputed-probability adjoint dual contractions
//! (`RowGrad`, `ColGrad`, and `JointGrad`) across unit, plane, cube, and hypercube scopes.

use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::dual_contract::VisibleSteps;
use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernel;
use cubek_std::band::BandVisibility;

use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    CubeDualContractGradKind, CubeDualContractGradNode, HypercubeDualContractGradNode,
    PlaneDualContractGradKind, PlaneDualContractGradNode, UnitDualContractGradKind,
    UnitDualContractGradNode,
};
use crate::routines::dual_contract::elem_type_of;

/// Runs a unit-scope [`UnitDualContractGradNode`] (`RowGrad` or `ColGrad`).
#[cube]
pub fn execute_unit_dual_grad<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: UnitDualContractGradNode,
) {
    let define!(Sum) = elem_type_of::<EA>();
    match node.kind {
        UnitDualContractGradKind::RowGrad(microkernel) => {
            execute_unit_row_grad::<Sum, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                node.visibility,
            );
        }
        UnitDualContractGradKind::ColGrad(microkernel) => {
            execute_unit_col_grad::<Sum, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                node.visibility,
            );
        }
    }
}

#[cube]
fn execute_unit_row_grad<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    row_dot: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitRowGradMicrokernel,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out = operands.input3_tile(partitioning);
    let out_grad = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let lhs_grad = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for unit in partitioning {
        let steps = visible.key_steps(&unit, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().row_grad::<Sum>(
            &unit,
            &lhs_grad.at(&unit),
            &row_dot.at(&unit),
            &lhs.at(&unit),
            &rhs0.at(&unit),
            &rhs1.at(&unit),
            &out.at(&unit),
            &out_grad.at(&unit),
            &lse.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

#[cube]
fn execute_unit_col_grad<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    rhs1_grad: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitColGradMicrokernel,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out_grad = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let row_dot = operands.input5_tile(partitioning);
    let rhs0_grad = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for unit in partitioning {
        let steps = visible.query_steps(&unit, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<Sum>(
            &unit,
            &rhs0_grad.at(&unit),
            &rhs1_grad.at(&unit),
            &lhs.at(&unit),
            &rhs0.at(&unit),
            &rhs1.at(&unit),
            &out_grad.at(&unit),
            &lse.at(&unit),
            &row_dot.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

/// Runs a plane-scope [`PlaneDualContractGradNode`] (`RowGrad` or `ColGrad`).
#[cube]
pub fn execute_plane_dual_grad<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: PlaneDualContractGradNode,
) {
    let define!(Sum) = elem_type_of::<EA>();
    let define!(Stage) = elem_type_of::<EL>();
    match node.kind {
        PlaneDualContractGradKind::RowGrad(microkernel) => {
            execute_plane_row_grad::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                *microkernel,
                node.pipelining,
                node.plane_count,
                node.visibility,
            );
        }
        PlaneDualContractGradKind::ColGrad(microkernel) => {
            execute_plane_col_grad::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                *microkernel,
                node.pipelining,
                node.plane_count,
                node.visibility,
            );
        }
    }
}

#[cube]
fn execute_plane_row_grad<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    row_dot: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneRowGradMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out = operands.input3_tile(partitioning);
    let out_grad = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let lhs_grad = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for plane in partitioning {
        let steps = visible.key_steps(&plane, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().row_grad::<Sum, Stage>(
            &plane,
            &lhs_grad.at(&plane),
            &row_dot.at(&plane),
            &lhs.at(&plane),
            &rhs0.at(&plane),
            &rhs1.at(&plane),
            &out.at(&plane),
            &out_grad.at(&plane),
            &lse.at(&plane),
            &bias.at(&plane),
            steps,
            Sum::cast_from(scale),
            pipelining,
            planes,
        );
    }
}

#[cube]
fn execute_plane_col_grad<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    rhs1_grad: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneColGradMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out_grad = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let row_dot = operands.input5_tile(partitioning);
    let rhs0_grad = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for plane in partitioning {
        let steps = visible.query_steps(&plane, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<Sum, Stage>(
            &plane,
            &rhs0_grad.at(&plane),
            &rhs1_grad.at(&plane),
            &lhs.at(&plane),
            &rhs0.at(&plane),
            &rhs1.at(&plane),
            &out_grad.at(&plane),
            &lse.at(&plane),
            &row_dot.at(&plane),
            &bias.at(&plane),
            steps,
            Sum::cast_from(scale),
            pipelining,
            planes,
        );
    }
}

/// Runs a cube-scope [`CubeDualContractGradNode`] (`RowGrad` or direct/atomic `ColGrad`).
#[cube]
pub fn execute_cube_dual_grad<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] node: CubeDualContractGradNode,
) {
    let define!(Stage) = elem_type_of::<EL>();
    match node.kind {
        CubeDualContractGradKind::RowGrad(microkernel) => {
            let define!(Sum) = elem_type_of::<EA>();
            execute_cube_row_grad::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                *microkernel,
                node.pipelining,
                node.visibility,
            );
        }
        CubeDualContractGradKind::ColGrad {
            microkernel,
            atomic_sum,
        } => {
            let rhs0_grad = served.tile();
            if comptime!(atomic_sum) {
                let rhs1_grad = raw_outputs
                    .as_mut()
                    .unwrap()
                    .atomic0
                    .as_mut()
                    .unwrap()
                    .tile_mut(partitioning);
                execute_cube_col_grad::<f32, Stage>(
                    operands,
                    &rhs0_grad,
                    &rhs1_grad,
                    partitioning,
                    *microkernel,
                    node.pipelining,
                    node.visibility,
                );
            } else {
                let define!(Sum) = elem_type_of::<EA>();
                execute_cube_col_grad::<Sum, Stage>(
                    operands,
                    &rhs0_grad,
                    aux0.as_ref().unwrap(),
                    partitioning,
                    *microkernel,
                    node.pipelining,
                    node.visibility,
                );
            }
        }
    }
}

#[cube]
fn execute_cube_row_grad<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    row_dot: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeRowGradMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out = operands.input3_tile(partitioning);
    let out_grad = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let lhs_grad = served.tile();
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().row_grad::<Sum, Stage>(
            &cube,
            &lhs_grad.at(&cube),
            &row_dot.at(&cube),
            &lhs.at(&cube),
            &rhs0.at(&cube),
            &rhs1.at(&cube),
            &out.at(&cube),
            &out_grad.at(&cube),
            &lse.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}

#[cube]
fn execute_cube_col_grad<Sum: Float, Stage: Float>(
    operands: &KernelOperands,
    rhs0_grad: &Tile,
    rhs1_grad: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeColGradMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out_grad = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let row_dot = operands.input5_tile(partitioning);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.query_steps(&cube, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<Sum, Stage>(
            &cube,
            &rhs0_grad.at(&cube),
            &rhs1_grad.at(&cube),
            &lhs.at(&cube),
            &rhs0.at(&cube),
            &rhs1.at(&cube),
            &out_grad.at(&cube),
            &lse.at(&cube),
            &row_dot.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}

/// Runs a hypercube-scope [`HypercubeDualContractGradNode`] (`JointGrad`).
#[cube]
pub fn execute_hypercube_dual_grad<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] node: HypercubeDualContractGradNode,
) {
    let define!(Stage) = elem_type_of::<EL>();
    let rhs0_grad = served.tile();
    let raw = raw_outputs.as_mut().unwrap();
    if comptime!(node.atomic_kv) {
        let rhs1_grad = raw.atomic0.as_mut().unwrap().tile_mut(partitioning);
        let lhs_grad = raw.atomic1.as_mut().unwrap().tile_mut(partitioning);
        execute_hypercube_col_grad::<f32, Stage>(
            operands,
            &rhs0_grad,
            &rhs1_grad,
            &lhs_grad,
            partitioning,
            node.microkernel,
            node.pipelining,
            node.visibility,
        );
    } else {
        let define!(Sum) = elem_type_of::<EA>();
        let lhs_grad = raw.atomic0.as_mut().unwrap().tile_mut(partitioning);
        execute_hypercube_col_grad::<Sum, Stage>(
            operands,
            &rhs0_grad,
            aux0.as_ref().unwrap(),
            &lhs_grad,
            partitioning,
            node.microkernel,
            node.pipelining,
            node.visibility,
        );
    }
}

#[cube]
fn execute_hypercube_col_grad<Sum: Float, Stage: Float>(
    operands: &KernelOperands,
    rhs0_grad: &Tile,
    rhs1_grad: &Tile,
    lhs_grad: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeColGradMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: BandVisibility,
) {
    let lhs = operands.input0_tile(partitioning);
    let rhs0 = operands.input1_tile(partitioning);
    let rhs1 = operands.input2_tile(partitioning);
    let out_grad = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let row_dot = operands.input5_tile(partitioning);
    let rows = operands.u32_scalar(0usize);
    let steps_total = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar();

    let visible = VisibleSteps::of_keys(steps_total, rows, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.query_steps(&cube, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<Sum, Stage>(
            &cube,
            &rhs0_grad.at(&cube),
            &rhs1_grad.at(&cube),
            &lhs_grad.at(&cube),
            &lhs.at(&cube),
            &rhs0.at(&cube),
            &rhs1.at(&cube),
            &out_grad.at(&cube),
            &lse.at(&cube),
            &row_dot.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}
