//! Top-level [`Matmul`] operation facade.

use crate::definition::{MatmulElems, MatmulSetupError};
use crate::error::MatmulError;
use crate::launch::ComplexMatmulOptions;
use crate::strategy::MatmulStrategy;
use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubek_std::InputBinding;

#[cfg(feature = "tiled")]
use crate::kernels::{
    MatmulExecutor, MatmulIndexTable, MatmulKey, MatmulReading, MatmulRoutineProblem,
    MatmulTensors, MatmulWorkspace, MatmulWorkspaceBytes, NoTensorDequantizer, TensorDequantizer,
    tensor::{PlainTensor, StoredTensor},
};
#[cfg(feature = "tiled")]
use cubek_microkernel::matmul::MatmulRowsKind;
#[cfg(feature = "tiled")]
use cubek_std::Hardware;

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
    #[cfg(feature = "tiled")]
    workspace: Option<MatmulWorkspace>,
    #[cfg(feature = "tiled")]
    reading: MatmulReading,
}

impl Matmul {
    /// Creates a [`Matmul`] operation configured with `strategy`.
    pub fn new(strategy: MatmulStrategy) -> Self {
        Self {
            strategy,
            #[cfg(feature = "tiled")]
            workspace: None,
            #[cfg(feature = "tiled")]
            reading: MatmulReading::AsStored,
        }
    }

    /// Whether a last-arrival matmul routine can run on `hw` at all (device memory scope and a
    /// known worker count), answered in O(1) without preparing every routine setting.
    #[cfg(feature = "tiled")]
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
    #[cfg(feature = "tiled")]
    pub fn workspace_bytes(hw: &Hardware, key: &MatmulKey) -> Option<MatmulWorkspaceBytes> {
        MatmulExecutor::workspace_bytes(hw, key)
    }

    /// Bounds the scratch buffer byte sizes required across every last-arrival setting that admits
    /// `problem` on `hw`, or `None` if no last-arrival setting serves `problem` on `hw`.
    #[cfg(feature = "tiled")]
    pub fn workspace_bytes_for_problem(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        MatmulExecutor::workspace_bytes_for_problem(hw, problem)
    }

    /// Attaches a caller-owned [`MatmulWorkspace`] for workspace-backed routines (such as
    /// last-arrival hypercube matmul).
    #[cfg(feature = "tiled")]
    pub fn with_workspace(mut self, workspace: MatmulWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }

    /// Configures caller-explicit lossy input rounding ([`MatmulReading::RoundedTf32`] or
    /// [`MatmulReading::AsStored`]).
    #[cfg(feature = "tiled")]
    pub fn with_reading(mut self, reading: MatmulReading) -> Self {
        self.reading = reading;
        self
    }

    /// Executes `out = lhs · rhs` on `client` over [`StoredTensor`] inputs and a [`PlainTensor`]
    /// output.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Declined`] if the operands fail admission or the strategy declines
    /// on `client`'s device, or [`MatmulError::UnsupportedLayout`] if a multi-level strategy was
    /// configured (use [`execute_bindings`](Self::execute_bindings) for multi-level strategies).
    #[cfg(feature = "tiled")]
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
    #[cfg(feature = "tiled")]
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
    #[cfg(feature = "tiled")]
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
    /// device, or [`MatmulError::UnsupportedLayout`] for multi-level strategies.
    #[cfg(feature = "tiled")]
    pub fn execute_tensors(&self, tensors: &MatmulTensors) -> Result<(), MatmulError> {
        MatmulExecutor::execute_tensors(tensors, &self.strategy, &NoTensorDequantizer)
    }

    /// Executes `out = lhs · rhs` over low-level [`InputBinding`] / [`TensorBinding`] bindings and
    /// [`MatmulElems`] (supporting both `tiled` and `multi-level` strategies).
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
        match &self.strategy {
            #[cfg(feature = "multi-level")]
            MatmulStrategy::MultiLevel(strategy) => {
                strategy.launch_ref(client, lhs, rhs, out, dtypes)
            }
            #[cfg(feature = "tiled")]
            MatmulStrategy::Specific(_) | MatmulStrategy::Configured(_) => {
                MatmulExecutor::execute_tiled_bindings(
                    client,
                    lhs,
                    rhs,
                    out,
                    dtypes,
                    &self.strategy,
                    self.reading,
                    self.workspace.clone(),
                )
            }
            MatmulStrategy::Heuristic => {
                self.execute_heuristic_bindings(client, lhs, rhs, out, dtypes)
            }
        }
    }

    #[cfg(feature = "tiled")]
    fn attach_options(&self, mut tensors: MatmulTensors) -> MatmulTensors {
        tensors = tensors.with_reading(self.reading);
        if let Some(workspace) = self.workspace.clone() {
            tensors = tensors.with_workspace(workspace);
        }
        tensors
    }

    #[cfg(feature = "multi-level")]
    #[allow(clippy::result_large_err)]
    fn execute_heuristic_bindings(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulSetupError> {
        #[cfg(feature = "tiled")]
        if lhs.data().tiling.is_tiled() || rhs.data().tiling.is_tiled() {
            return MatmulExecutor::execute_tiled_bindings(
                client,
                lhs,
                rhs,
                out,
                dtypes,
                &MatmulStrategy::Heuristic,
                self.reading,
                self.workspace.clone(),
            );
        }
        let (first_lhs, first_rhs, first_out) = (lhs.clone(), rhs.clone(), out.clone());
        launch_with_fallback(
            dtypes,
            move |dtypes| {
                crate::multi_level::Strategy::SimpleCyclicCmma(Default::default())
                    .launch_ref(client, first_lhs, first_rhs, first_out, dtypes)
            },
            move |dtypes| {
                crate::multi_level::Strategy::SimpleUnit(Default::default())
                    .launch_ref(client, lhs, rhs, out, dtypes)
            },
        )
    }

    #[cfg(all(feature = "tiled", not(feature = "multi-level")))]
    #[allow(clippy::result_large_err)]
    fn execute_heuristic_bindings(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulSetupError> {
        MatmulExecutor::execute_tiled_bindings(
            client,
            lhs,
            rhs,
            out,
            dtypes,
            &MatmulStrategy::Heuristic,
            self.reading,
            self.workspace.clone(),
        )
    }
}

/// Runs `first`, falling back to `fallback` on recoverable unavailability, invalid config, or
/// vectorization refusal, restoring `dtypes` before calling `fallback`. Never swallows
/// [`MatmulSetupError::Broken`].
#[cfg(any(feature = "multi-level", test))]
#[allow(clippy::result_large_err)]
fn launch_with_fallback(
    dtypes: &mut MatmulElems,
    first: impl FnOnce(&mut MatmulElems) -> Result<(), MatmulSetupError>,
    fallback: impl FnOnce(&mut MatmulElems) -> Result<(), MatmulSetupError>,
) -> Result<(), MatmulSetupError> {
    let passed = dtypes.clone();
    let first = first(dtypes);
    if !matches!(
        first,
        Err(MatmulSetupError::Unavailable(_)
            | MatmulSetupError::InvalidConfig(_)
            | MatmulSetupError::Vectorization(_))
    ) {
        return first;
    }
    *dtypes = passed;
    fallback(dtypes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::MatmulAvailabilityError;
    use cubecl::ir::{ElemType, FloatKind};

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn run_fallback(first: MatmulSetupError) -> (Result<(), MatmulSetupError>, bool) {
        let mut dtypes = MatmulElems::from_single_dtype(F32);
        let mut fell_back = false;
        let launched = launch_with_fallback(
            &mut dtypes,
            |dtypes| {
                *dtypes = MatmulElems::from_single_dtype(F16);
                Err(first)
            },
            |dtypes| {
                fell_back = true;
                match *dtypes == MatmulElems::from_single_dtype(F32) {
                    true => Ok(()),
                    false => Err(MatmulSetupError::InvalidConfig(Box::new("changed dtypes"))),
                }
            },
        );
        (launched, fell_back)
    }

    #[test]
    fn unavailable_invalid_config_and_vectorization_fall_back_on_original_dtypes() {
        for err in [
            MatmulAvailabilityError::PlaneOpsUnavailable.into(),
            MatmulSetupError::InvalidConfig(Box::new("refused")),
            MatmulSetupError::Vectorization(cubecl::VectorizationError::NoValidVectorization),
        ] {
            let (launched, fell_back) = run_fallback(err);
            assert!(fell_back);
            assert!(launched.is_ok());
        }
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn broken_launch_never_falls_back() {
        let broken = cubecl::tile::launch::Decline::Broken {
            condition: "the routine holds",
            cause: None,
        };
        let (launched, fell_back) = run_fallback(broken.clone().into());
        assert!(!fell_back);
        assert!(matches!(launched, Err(MatmulSetupError::Broken(decline)) if decline == broken));
    }
}
