//! Host references and `ScopeChecker` for generic [`CubeMapMicrokernel`] component tests.

use crate::launch::map::{H, MapLaunch};
use crate::launch::{Lines, RowBatch};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::map::cube::CubeMapMicrokernelSettings;
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

const SCALE_SCALAR: f32 = 0.75;

#[derive(Debug, Clone, Copy)]
pub enum MapProgramKind {
    /// 1-input restricted `[gate | up]` -> `silu(gate) * up`.
    RestrictedSwiglu,
    /// 2-input + runtime scalar -> `relu(a + b) * b * scalar0`.
    BinaryScaledReluMul,
}

impl MapProgramKind {
    pub fn program(self) -> MapProgram {
        match self {
            Self::RestrictedSwiglu => {
                let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
                inputs[0] = MapInputView {
                    operand_index: 0,
                    restricted_dim: Some((H, 0)),
                };
                inputs[1] = MapInputView {
                    operand_index: 0,
                    restricted_dim: Some((H, 1)),
                };
                let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                steps[0] = MapStep {
                    op: MapStepOp::Silu,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Unused,
                };
                steps[1] = MapStep {
                    op: MapStepOp::Mul,
                    lhs: MapOperand::Step(0),
                    rhs: MapOperand::Input(1),
                };
                MapProgram {
                    input_count: 2,
                    inputs,
                    step_count: 2,
                    steps,
                    output_step_index: 1,
                    has_scalar_input: false,
                }
            }
            Self::BinaryScaledReluMul => {
                let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
                inputs[0] = MapInputView {
                    operand_index: 0,
                    restricted_dim: None,
                };
                inputs[1] = MapInputView {
                    operand_index: 1,
                    restricted_dim: None,
                };
                let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                steps[0] = MapStep {
                    op: MapStepOp::Add,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(1),
                };
                steps[1] = MapStep {
                    op: MapStepOp::ReluMul,
                    lhs: MapOperand::Step(0),
                    rhs: MapOperand::Input(1),
                };
                steps[2] = MapStep {
                    op: MapStepOp::Mul,
                    lhs: MapOperand::Step(1),
                    rhs: MapOperand::Scalar0,
                };
                MapProgram {
                    input_count: 2,
                    inputs,
                    step_count: 3,
                    steps,
                    output_step_index: 2,
                    has_scalar_input: true,
                }
            }
        }
    }
}

pub struct MapChecker {
    pub hw: Hardware,
}

#[derive(Debug, Clone, Copy)]
pub struct MapCase {
    pub kind: MapProgramKind,
    pub element: ElemType,
    pub batch: RowBatch,
    pub settings: CubeMapMicrokernelSettings,
    pub planned: Lines,
    pub bound: Lines,
}

impl ScopeChecker for MapChecker {
    type Case = MapCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = MapLaunch::new(
            &self.hw,
            case.kind.program(),
            case.element,
            case.batch,
            &case.settings,
            case.planned,
            case.bound,
        )?;
        let RowBatch { rows, dim } = case.batch;
        let out = TestInput::builder(client.clone(), shape![rows, dim])
            .dtype(case.element)
            .custom(vec![-7.0; rows * dim])
            .generate_without_host_data();
        match case.kind {
            MapProgramKind::RestrictedSwiglu => {
                let input = TestInput::builder(client.clone(), shape![rows, 2, dim])
                    .dtype(case.element)
                    .custom(RowBatch::eighths(rows * 2 * dim))
                    .generate_without_host_data();
                launch.launch_restricted(
                    client,
                    input.binding().into_tensor_arg(),
                    out.clone().binding().into_tensor_arg(),
                )?;
            }
            MapProgramKind::BinaryScaledReluMul => {
                let a = TestInput::builder(client.clone(), shape![rows, dim])
                    .dtype(case.element)
                    .custom(RowBatch::eighths(rows * dim))
                    .generate_without_host_data();
                let b_vals: Vec<f32> = (0..rows * dim)
                    .map(|i| (((i * 7 + 3) % 33) as f32 - 16.0) / 8.0)
                    .collect();
                let b = TestInput::builder(client.clone(), shape![rows, dim])
                    .dtype(case.element)
                    .custom(b_vals)
                    .generate_without_host_data();
                launch.launch_binary_scalar(
                    client,
                    a.binding().into_tensor_arg(),
                    b.binding().into_tensor_arg(),
                    out.clone().binding().into_tensor_arg(),
                    Some(SCALE_SCALAR),
                )?;
            }
        }
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let RowBatch { rows, dim } = case.batch;
        let out = match case.kind {
            MapProgramKind::RestrictedSwiglu => {
                let input = RowBatch::eighths(rows * 2 * dim);
                (0..rows * dim)
                    .map(|idx| {
                        let (r, d) = (idx / dim, idx % dim);
                        let gate = input[r * 2 * dim + d];
                        let up = input[r * 2 * dim + dim + d];
                        gate / (1.0 + (-gate).exp()) * up
                    })
                    .collect()
            }
            MapProgramKind::BinaryScaledReluMul => {
                let a = RowBatch::eighths(rows * dim);
                (0..rows * dim)
                    .map(|i| {
                        let b = (((i * 7 + 3) % 33) as f32 - 16.0) / 8.0;
                        let sum = a[i] + b;
                        sum.max(0.0) * b * SCALE_SCALAR
                    })
                    .collect()
            }
        };
        vec![HostData::row_major(
            HostDataVec::F32(out),
            shape![rows, dim],
        )]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 4e-3,
        }
    }
}
