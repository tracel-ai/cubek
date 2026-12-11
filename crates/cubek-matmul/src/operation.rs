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
    CubeStagedMatmulRoutineSettings, MatmulExecutor, MatmulIndexTable, MatmulReading,
    MatmulRoutineSettings, MatmulTensors, MatmulWorkspace, NoDequantizer, TensorDequantizer,
    UnitRegistersMatmulRoutineSettings,
    tensor::{PlainTensor, StoredTensor},
};
#[cfg(feature = "tiled")]
use cubek_microkernel::matmul::MatmulRowsKind;

/// Top-level matrix multiplication operation.
///
/// Configured with a [`MatmulStrategy`], an optional caller-owned [`MatmulWorkspace`] (for
/// last-arrival hypercube launches), and a caller-explicit [`MatmulReading`] mode.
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

    /// Attaches a caller-owned [`MatmulWorkspace`] for workspace-backed routines (such as
    /// last-arrival hypercube matmul).
    #[cfg(feature = "tiled")]
    pub fn with_workspace(mut self, workspace: MatmulWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }

    /// Configures caller-explicit lossy input rounding (`MatmulReading::RoundedTf32` or
    /// `MatmulReading::AsStored`).
    #[cfg(feature = "tiled")]
    pub fn with_reading(mut self, reading: MatmulReading) -> Self {
        self.reading = reading;
        self
    }

    /// Executes `out = lhs · rhs` on `client` over [`StoredTensor`] inputs and a [`PlainTensor`]
    /// output.
    #[cfg(feature = "tiled")]
    pub fn execute(
        &self,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
    ) -> Result<(), MatmulError> {
        self.execute_with_dequantizer(client, lhs, rhs, out, &NoDequantizer)
    }

    /// Executes `out = lhs · rhs` on `client`, using `dequantizer` if a packed input requires
    /// external framework dequantization.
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
    #[cfg(feature = "tiled")]
    pub fn execute_indexed(
        &self,
        client: &Client,
        lhs: PlainTensor,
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
        MatmulExecutor::execute_tensors(&tensors, &self.strategy, &NoDequantizer)
    }

    /// Executes a pre-validated [`MatmulTensors`] bundle directly.
    #[cfg(feature = "tiled")]
    pub fn execute_tensors(&self, tensors: &MatmulTensors) -> Result<(), MatmulError> {
        MatmulExecutor::execute_tensors(tensors, &self.strategy, &NoDequantizer)
    }

    /// Executes `out = lhs · rhs` over low-level [`InputBinding`] / [`TensorBinding`] bindings and
    /// [`MatmulElems`] (supporting both `tiled` and `multi-level` strategies).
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

    #[cfg(feature = "tiled")]
    fn attach_options(&self, mut tensors: MatmulTensors) -> MatmulTensors {
        tensors = tensors.with_reading(self.reading);
        if let Some(workspace) = self.workspace.clone() {
            tensors = tensors.with_workspace(workspace);
        }
        tensors
    }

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
                self.execute_tiled_bindings(client, lhs, rhs, out, dtypes, &self.strategy)
            }
            MatmulStrategy::Heuristic => {
                self.execute_heuristic_bindings(client, lhs, rhs, out, dtypes)
            }
        }
    }

    #[cfg(feature = "tiled")]
    #[allow(clippy::result_large_err)]
    fn execute_tiled_bindings(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &MatmulElems,
        strategy: &MatmulStrategy,
    ) -> Result<(), MatmulSetupError> {
        let hw = cubek_std::Hardware::from_client(client);
        let lhs_stored = stored_from_input_binding(
            client,
            &hw,
            lhs,
            dtypes.lhs_global,
            cubek_microkernel::matmul::MatmulOperand::Lhs.dimensions(),
        )?;
        let rhs_stored = stored_from_input_binding(
            client,
            &hw,
            rhs,
            dtypes.rhs_global,
            cubek_microkernel::matmul::MatmulOperand::Rhs.dimensions(),
        )?;
        let out_plain = PlainTensor::new(out, dtypes.acc_global);
        let reading = match self.reading {
            MatmulReading::RoundedTf32 => MatmulReading::RoundedTf32,
            MatmulReading::AsStored => {
                use cubecl::ir::{ElemType, FloatKind};
                if dtypes.lhs_register == ElemType::Float(FloatKind::TF32)
                    && dtypes.rhs_register == ElemType::Float(FloatKind::TF32)
                {
                    MatmulReading::RoundedTf32
                } else {
                    MatmulReading::AsStored
                }
            }
        };
        let mut tensors = MatmulTensors::writing_into(
            client,
            lhs_stored,
            rhs_stored,
            out_plain,
            MatmulRowsKind::Tiled,
        )
        .map_err(MatmulSetupError::from)?
        .with_reading(reading);
        if let Some(workspace) = self.workspace.clone() {
            tensors = tensors.with_workspace(workspace);
        }
        MatmulExecutor::execute_tensors(&tensors, strategy, &NoDequantizer).map_err(|err| match err
        {
            MatmulError::Declined(decline) => MatmulSetupError::from(decline),
            MatmulError::Setup(setup) => setup,
            other => MatmulSetupError::InvalidConfig(Box::new(other.to_string())),
        })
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
            let staged = MatmulStrategy::Configured(MatmulRoutineSettings::CubeStaged(
                CubeStagedMatmulRoutineSettings::DEFAULT,
            ));
            let floor = MatmulStrategy::Configured(MatmulRoutineSettings::UnitRegisters(
                UnitRegistersMatmulRoutineSettings::DEFAULT,
            ));
            let (first_lhs, first_rhs, first_out) = (lhs.clone(), rhs.clone(), out.clone());
            return launch_with_fallback(
                dtypes,
                move |dtypes| {
                    self.execute_tiled_bindings(
                        client, first_lhs, first_rhs, first_out, dtypes, &staged,
                    )
                },
                move |dtypes| self.execute_tiled_bindings(client, lhs, rhs, out, dtypes, &floor),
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
        let (first_lhs, first_rhs, first_out) = (lhs.clone(), rhs.clone(), out.clone());
        let staged = MatmulStrategy::Configured(MatmulRoutineSettings::CubeStaged(
            CubeStagedMatmulRoutineSettings::DEFAULT,
        ));
        let floor = MatmulStrategy::Configured(MatmulRoutineSettings::UnitRegisters(
            UnitRegistersMatmulRoutineSettings::DEFAULT,
        ));
        launch_with_fallback(
            dtypes,
            move |dtypes| {
                self.execute_tiled_bindings(
                    client, first_lhs, first_rhs, first_out, dtypes, &staged,
                )
            },
            move |dtypes| self.execute_tiled_bindings(client, lhs, rhs, out, dtypes, &floor),
        )
    }
}

#[cfg(feature = "tiled")]
#[allow(clippy::result_large_err)]
fn stored_from_input_binding(
    client: &Client,
    hw: &cubek_std::Hardware,
    binding: InputBinding,
    elem: cubecl::ir::ElemType,
    dimensions: [cubecl::tile::Dimension; 2],
) -> Result<StoredTensor, MatmulSetupError> {
    match binding {
        InputBinding::Normal(data, _) => Ok(StoredTensor::plain(PlainTensor::new(data, elem))),
        InputBinding::Quantized {
            data,
            scale,
            scheme,
            ..
        } => {
            let scale_dtype = scheme
                .levels()
                .next()
                .map(|level| level.dtype)
                .ok_or_else(|| {
                    MatmulSetupError::InvalidConfig(Box::new(
                        "quantized input binding has no scale level",
                    ))
                })?;
            let scale_elem = cubecl::ir::ElemType::from_scale_dtype(scale_dtype);
            let scales = PlainTensor::new(scale, scale_elem);
            StoredTensor::of_quantized(client, hw, data, scheme, scales, None, dimensions)
                .map_err(MatmulSetupError::from)
        }
    }
}

/// Runs `first`, falling back to `fallback` on recoverable unavailability, invalid config, or
/// vectorization refusal, restoring `dtypes` before calling `fallback`. Never swallows
/// [`MatmulSetupError::Broken`].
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
