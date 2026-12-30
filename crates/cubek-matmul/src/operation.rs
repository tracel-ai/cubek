//! Top-level [`Matmul`] operation facade.

use crate::definition::{MatmulElems, MatmulSetupError};
use crate::error::MatmulError;
use crate::launch::ComplexMatmulOptions;
use crate::strategy::MatmulStrategy;
use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubek_std::{Hardware, InputBinding, config::MatmulConfig};

use crate::kernels::{
    MatmulExecutor, MatmulIndexTable, MatmulKey, MatmulReading, MatmulRoutineProblem,
    MatmulTensors, MatmulWorkspace, MatmulWorkspaceBytes, NoTensorDequantizer, OperandKind,
    TensorDequantizer,
    tensor::{PlainTensor, StoredTensor},
};
use cubek_microkernel::matmul::MatmulRowsKind;

/// Top-level matrix multiplication operation.
///
/// Configured with a [`MatmulStrategy`], an optional caller-owned [`MatmulWorkspace`] (for
/// last-arrival hypercube launches), and a caller-explicit [`MatmulReading`] mode.
///
/// # Assumptions
///
/// - Every tensor handle passed to an execution method lives on the supplied [`Client`] and does
///   not alias `out`.
///
/// # Guarantees
///
/// - Never swallows a broken internal invariant (`Decline::Broken` / `MatmulSetupError::Broken`)
///   during heuristic fallback.
#[derive(Clone, Default)]
pub struct Matmul {
    strategy: MatmulStrategy,
    workspace: Option<MatmulWorkspace>,
    /// `None` until the caller states one.
    reading: Option<MatmulReading>,
}

impl Matmul {
    /// Creates a [`Matmul`] operation configured with `strategy`.
    pub fn new(strategy: MatmulStrategy) -> Self {
        Self {
            strategy,
            workspace: None,
            reading: None,
        }
    }

    /// Whether a last-arrival matmul routine can run on `hw` at all (device memory scope and a
    /// known worker count), answered in O(1) without preparing every routine setting.
    pub fn supports_workspace(hw: &Hardware) -> bool {
        crate::kernels::HypercubeLastArrivalMatmulRoutineSettings::runs_on(hw)
            || crate::kernels::HypercubeShuffleLastArrivalMatmulRoutineSettings::runs_on(hw)
    }

    /// Bounds the scratch buffer byte sizes required across every last-arrival setting that admits
    /// `key` on `hw`, or `None` if no last-arrival setting serves `key` on `hw`.
    ///
    /// # Assumptions
    ///
    /// - `key`'s extents are uncapped (for shapes whose `m` exceeds `MAX_M_BUCKET_COUNT` or whose
    ///   batch count exceeds `MAX_BATCH_BUCKET_COUNT`, use
    ///   [`workspace_bytes_for_problem`](Self::workspace_bytes_for_problem)).
    pub fn workspace_bytes(hw: &Hardware, key: &MatmulKey) -> Option<MatmulWorkspaceBytes> {
        MatmulExecutor::workspace_bytes(hw, key)
    }

    /// Bounds the scratch buffer byte sizes required across every last-arrival setting that admits
    /// `problem` on `hw`, or `None` if no last-arrival setting serves `problem` on `hw`.
    pub fn workspace_bytes_for_problem(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        MatmulExecutor::workspace_bytes_for_problem(hw, problem)
    }

    /// Attaches a caller-owned [`MatmulWorkspace`] for workspace-backed routines (such as
    /// last-arrival hypercube matmul).
    pub fn with_workspace(mut self, workspace: MatmulWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }

    /// Configures caller-explicit lossy input rounding ([`MatmulReading::RoundedTf32`] or
    /// [`MatmulReading::AsStored`]).
    pub fn with_reading(mut self, reading: MatmulReading) -> Self {
        self.reading = Some(reading);
        self
    }

    /// Executes `out = lhs · rhs` on `client` over [`StoredTensor`] inputs and a [`PlainTensor`]
    /// output.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Declined`] if the operands fail admission or the strategy declines
    /// on `client`'s device.
    pub fn execute(
        &self,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
    ) -> Result<(), MatmulError> {
        self.execute_with_dequantizer(client, lhs, rhs, out, &NoTensorDequantizer)
    }

    /// Executes `out = lhs · rhs` on `client`, using `dequantizer` if a packed input requires
    /// external framework dequantization.
    ///
    /// # Errors
    ///
    /// As [`execute`](Self::execute), plus any [`Decline`](cubecl::tile::launch::Decline) returned
    /// by `dequantizer`.
    pub fn execute_with_dequantizer(
        &self,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), MatmulError> {
        let tensors = self.attach_options(MatmulTensors::writing_into(
            client,
            lhs,
            rhs,
            out,
            MatmulRowsKind::Tiled,
        )?);
        MatmulExecutor::execute_tensors(&tensors, &self.strategy, dequantizer)
    }

    /// Executes an indexed matmul (`out = lhs · rhs[table]`) on `client`.
    ///
    /// # Errors
    ///
    /// As [`execute`](Self::execute), plus any index-table validation decline from
    /// [`MatmulTensors::indexed`].
    pub fn execute_indexed(
        &self,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
    ) -> Result<(), MatmulError> {
        let tensors = self.attach_options(MatmulTensors::indexed(
            client,
            lhs,
            rhs,
            table,
            out,
            MatmulRowsKind::Tiled,
        )?);
        MatmulExecutor::execute_tensors(&tensors, &self.strategy, &NoTensorDequantizer)
    }

    /// Executes a pre-validated [`MatmulTensors`] bundle directly.
    ///
    /// Uses the reading mode and workspace already attached to `tensors` (leaving `self.reading`
    /// and `self.workspace` unused).
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Declined`] if the configured strategy declines `tensors` on the
    /// device.
    pub fn execute_tensors(&self, tensors: &MatmulTensors) -> Result<(), MatmulError> {
        MatmulExecutor::execute_tensors(tensors, &self.strategy, &NoTensorDequantizer)
    }

    /// Executes `out = lhs · rhs` over low-level [`InputBinding`] / [`TensorBinding`] bindings and
    /// [`MatmulElems`].
    ///
    /// # Assumptions
    ///
    /// - Both plain inputs hold one element, `f16`, `bf16`, `f32`, `f64` or `i32`.
    /// - A quantized input is one matrix, bound under its logical shape, with one scale a block of
    ///   values along the contraction.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Setup`] if the selected strategy declines or cannot configure the
    /// problem on `client`'s device.
    pub fn execute_bindings(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulError> {
        self.execute_bindings_setup(client, lhs, rhs, out, dtypes)
            .map_err(MatmulError::from)
    }

    /// Executes a complex (`c32`) matmul on `client` over interleaved `[..., 2]` `f32` bindings.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Setup`] if the complex operands fail shape/stride validation or any
    /// underlying real matmul launch fails.
    pub fn execute_complex(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
        options: ComplexMatmulOptions,
    ) -> Result<(), MatmulError> {
        crate::launch::launch_c32_ref(&self.strategy, client, lhs, rhs, out, dtypes, options)
            .map_err(MatmulError::from)
    }
}

impl Matmul {
    #[allow(clippy::result_large_err)]
    pub(crate) fn execute_bindings_setup(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulSetupError> {
        let reading = self.bindings_reading(&lhs, &rhs);
        MatmulExecutor::execute_tiled_bindings(
            client,
            lhs,
            rhs,
            out,
            dtypes,
            &self.strategy,
            reading,
            self.workspace.clone(),
        )
    }

    /// The reading of two low-level bindings: the caller's, or for the heuristic of two plain
    /// inputs, neither stored in tiles, what the process's [`MatmulConfig`] allows.
    fn bindings_reading(&self, lhs: &InputBinding, rhs: &InputBinding) -> MatmulReading {
        if let Some(reading) = self.reading {
            return reading;
        }
        let elements = match (&self.strategy, lhs, rhs) {
            (
                MatmulStrategy::Heuristic,
                InputBinding::Normal(lhs_data, lhs),
                InputBinding::Normal(rhs_data, rhs),
            ) if !lhs_data.tiling.is_tiled() && !rhs_data.tiling.is_tiled() => [*lhs, *rhs],
            _ => return MatmulReading::AsStored,
        };
        let inputs = elements.map(|element| (OperandKind::Float, element));
        MatmulReading::from_config(MatmulConfig::get(), inputs)
    }

    fn attach_options(&self, mut tensors: MatmulTensors) -> MatmulTensors {
        tensors = tensors.with_reading(self.reading.unwrap_or_default());
        if let Some(workspace) = self.workspace.clone() {
            tensors = tensors.with_workspace(workspace);
        }
        tensors
    }
}
