//! Composable FFT stage descriptions and `cubek-compose` launch helpers.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, StoredTileOperand};
use cubek_compose::problem::DomainTransformKind;
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings, UnitCompositionSettings};
use cubek_compose::{
    Composable, CompositionRecorder, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    RawOutputsLaunch, RawTensorLaunch, VoidDestination,
};
use cubek_std::Hardware;
use cubek_std::operand::{FftLayout, FftStageKind};

const DEFAULT_UNIT_STAGE_THREADS: u32 = 256;

/// Single-stage composable description of a direct, four-step, or packed-real FFT launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FftProblem {
    /// Whether this stage runs the inverse transform (`+2pi` twiddle sign).
    pub inverse: bool,
    /// Whether the stage is a direct real-valued forward or inverse transform.
    pub real: bool,
    /// Specific stage within the FFT decomposition.
    pub stage: FftStageKind,
    /// Complex operand memory layout (planar or interleaved).
    pub layout: FftLayout,
    /// Zero-based tensor axis index transformed by the FFT.
    pub dim: usize,
    /// Number of cube windows (cube stages) or elementwise work items (unit stages).
    pub work_count: usize,
    /// Shared-memory butterfly length for cube stages (`1` for unit stages).
    pub fft_len_count: usize,
    /// Scalar floating-point storage element type.
    pub element: ElemType,
}

impl Composable for FftProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let axis_u8 = u8::try_from(self.dim).expect("FFT axis dimension fits in u8");
        let axis_dim = Dimension(axis_u8);
        let work_dim = match axis_u8 == u8::MAX {
            true => Dimension(u8::MAX - 1),
            false => Dimension(u8::MAX),
        };
        recorder.dims(&[(work_dim, self.work_count), (axis_dim, self.fft_len_count)]);
        let in0 = recorder.input(&[work_dim, axis_dim]);
        let out0 = recorder.domain_transform(
            DomainTransformKind::Fft {
                inverse: self.inverse,
                real: self.real,
                stage: self.stage,
                layout: self.layout,
                dim: axis_dim,
            },
            &[in0],
            &[work_dim, axis_dim],
        );
        recorder.output(out0).dynamic(&[work_dim]);
        recorder.bind_plain(in0, self.element);
        recorder.bind_plain(out0, self.element);
    }
}

/// Parameters for dispatching one cube-scope FFT stage through `cubek-compose`.
pub struct CubeFftLaunchArgs {
    pub problem: FftProblem,
    pub in0: Option<TensorBinding>,
    pub in1: Option<TensorBinding>,
    pub out0: TensorBinding,
    pub out1: Option<TensorBinding>,
    pub runtime_param: u32,
    pub scale: f32,
}

impl CubeFftLaunchArgs {
    /// Prepares and executes this cube-scope FFT stage through [`PreparedLaunch`].
    #[allow(clippy::result_large_err)]
    pub fn launch(self, client: &Client) -> Result<(), LaunchError> {
        let total_work =
            u32::try_from(self.problem.work_count).map_err(|_| overflow_launch_error())?;
        let dtype = self.problem.element;
        let hw = Hardware::from_client(client);
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let prepared = PreparedLaunch::prepare_composable(&hw, &self.problem, &settings)
            .map_err(decline_to_launch_error)?;
        let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;

        let u32_scalars = [total_work, self.runtime_param];
        let f32_scalars = [self.scale];
        let operands = match self.in0 {
            Some(in0) => KernelOperandsLaunch::raw_inputs_with_f32_scalars(
                RawTensorLaunch::scalar(in0.into_tensor_arg(), dtype),
                self.in1
                    .map(|b| RawTensorLaunch::scalar(b.into_tensor_arg(), dtype)),
                &u32_scalars,
                &f32_scalars,
            ),
            None => KernelOperandsLaunch::scalars_only(&f32_scalars, &u32_scalars),
        };
        let raw_outputs = RawOutputsLaunch::three_raw(
            RawTensorLaunch::scalar(self.out0.into_tensor_arg(), dtype),
            self.out1
                .map(|b| RawTensorLaunch::scalar(b.into_tensor_arg(), dtype)),
            None,
        );

        prepared
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: [dtype; 4],
                    output_width_count: 1,
                },
                None,
                (),
                None,
                Some(raw_outputs),
                None,
            )
            .map_err(decline_to_launch_error)
    }
}

/// Parameters for dispatching one unit-scope FFT stage through `cubek-compose`.
pub struct UnitFftLaunchArgs {
    pub problem: FftProblem,
    pub in0: TensorBinding,
    pub in1: Option<TensorBinding>,
    pub out0: TensorBinding,
    pub out1: Option<TensorBinding>,
    pub param0: u32,
    pub param1: u32,
    pub scale: f32,
}

impl UnitFftLaunchArgs {
    /// Prepares and executes this unit-scope FFT stage through [`PreparedLaunch`].
    #[allow(clippy::result_large_err)]
    pub fn launch(self, client: &Client) -> Result<(), LaunchError> {
        let total = u32::try_from(self.problem.work_count).map_err(|_| overflow_launch_error())?;
        let dtype = self.problem.element;
        let hw = Hardware::from_client(client);
        let units_per_cube_count =
            DEFAULT_UNIT_STAGE_THREADS.min(hw.properties.hardware.max_units_per_cube.max(1));
        let settings = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count,
            ..UnitCompositionSettings::DEFAULT
        });
        let prepared = PreparedLaunch::prepare_composable(&hw, &self.problem, &settings)
            .map_err(decline_to_launch_error)?;
        let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;

        let operands = KernelOperandsLaunch::raw_inputs_with_f32_scalars(
            RawTensorLaunch::scalar(self.in0.into_tensor_arg(), dtype),
            self.in1
                .map(|b| RawTensorLaunch::scalar(b.into_tensor_arg(), dtype)),
            &[total, self.param0, self.param1],
            &[self.scale],
        );
        let raw_outputs = RawOutputsLaunch::three_raw(
            RawTensorLaunch::scalar(self.out0.into_tensor_arg(), dtype),
            self.out1
                .map(|b| RawTensorLaunch::scalar(b.into_tensor_arg(), dtype)),
            None,
        );

        prepared
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: [dtype; 4],
                    output_width_count: 1,
                },
                None,
                (),
                None,
                Some(raw_outputs),
                None,
            )
            .map_err(decline_to_launch_error)
    }
}

fn decline_to_launch_error(decline: Decline) -> LaunchError {
    LaunchError::Unknown {
        reason: format!("{decline:?}"),
        backtrace: cubecl_common::backtrace::BackTrace::capture(),
    }
}

fn overflow_launch_error() -> LaunchError {
    LaunchError::Unknown {
        reason: "FFT work count exceeds u32::MAX".to_string(),
        backtrace: cubecl_common::backtrace::BackTrace::capture(),
    }
}
