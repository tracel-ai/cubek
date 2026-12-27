//! Internal matmul execution engine ([`MatmulExecutor`]), operand dequantization helper
//! ([`decode_operand`]), and default no-op dequantizer ([`NoTensorDequantizer`]).

use crate::definition::{MatmulElems, MatmulSetupError};
use crate::error::MatmulError;
use crate::kernels::prepared::{MatmulSettingLauncher, workspace_policy_of};
use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use crate::kernels::workspace_sizer::WorkspaceSizer;
use crate::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutineSettings,
    CubeStagedWgmmaMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings,
    HypercubeShuffleLastArrivalMatmulRoutineSettings, MatmulDequantizer, MatmulKey, MatmulRace,
    MatmulReading, MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors, MatmulWorkspace,
    MatmulWorkspaceBytes, NO_FRAMEWORK_DEQUANTIZE, PlaneShuffleMatmulRoutineSettings,
    TensorDequantizer, UnitRegistersMatmulRoutineSettings, UnitWholeKMatmulRoutineSettings,
};
use crate::strategy::{MatmulKernel, MatmulStrategy};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::{ROUTINE_LISTS_NO_SETTING, first_served};
use cubek_std::{Hardware, InputBinding};

/// Declined when a storage-tiled packed input cannot be decoded by [`MatmulDequantizer`]
/// (external framework dequantizers only read plain row-major buffers).
const TILED_INPUT_UNDECODED: Decline = Decline::Unserved {
    why: "storage-tiled packed input could not be decoded on this device",
};

/// Declined when [`MatmulKernel::BlockScaledTensorCores`] is requested for inputs or hardware that
/// do not support a block-scaled tensor-core instruction.
pub const BLOCK_SCALED_TENSOR_CORES_UNSERVED: Decline = Decline::Unserved {
    why: "BlockScaledTensorCores multiplies two packed inputs, their words along k, on a GPU with a \
          block-scaled tensor-core instruction of their format",
};

/// Default crate-private [`TensorDequantizer`] that declines every framework dequantization
/// request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoTensorDequantizer;

impl TensorDequantizer for NoTensorDequantizer {
    fn dequantize(&self, _: MatmulOperand, _: ElemType) -> Result<PlainTensor, Decline> {
        Err(NO_FRAMEWORK_DEQUANTIZE)
    }
}

/// Decodes one packed [`StoredTensor`] into a [`PlainTensor`] of `out_elem`, trying
/// [`MatmulDequantizer`] first and falling back to `dequantizer` unless the input is
/// storage-tiled or the decode hit [`Decline::Broken`].
pub fn decode_operand(
    hw: &Hardware,
    client: &Client,
    input: &StoredTensor,
    out_elem: ElemType,
    operand: MatmulOperand,
    dequantizer: &dyn TensorDequantizer,
) -> Result<PlainTensor, Decline> {
    if input.read() == StoredRead::Float {
        return Ok(input.values().clone());
    }
    let matrix = input.clone().renamed(M, N);
    let laid_along_k = matrix.dimensions()[0] == K;
    match MatmulDequantizer::launch_on(
        hw,
        client,
        matrix,
        out_elem,
        &MatmulDequantizer::for_hardware(hw),
    ) {
        Ok(handle) => Ok(orient_decoded(handle, laid_along_k)),
        Err(broken) if broken.is_broken() => Err(broken),
        Err(_) if input.values().is_tiled() => Err(TILED_INPUT_UNDECODED),
        Err(_) => dequantizer.dequantize(operand, out_elem),
    }
}

/// Executes tiled matmul launches according to a [`MatmulStrategy`], propagating
/// [`Decline::Broken`] immediately without falling back.
pub struct MatmulExecutor;

impl MatmulExecutor {
    /// Bounds scratch buffer byte sizes required across every
    /// [`HypercubeLastArrivalMatmulRoutineSettings`] setting that admits `key` on `hw`.
    pub fn workspace_bytes(hw: &Hardware, key: &MatmulKey) -> Option<MatmulWorkspaceBytes> {
        static SIZER: WorkspaceSizer = WorkspaceSizer::new();
        SIZER.size(hw, key)
    }

    /// Bounds scratch buffer byte sizes required across every last-arrival setting that admits
    /// `problem` on `hw`.
    pub fn workspace_bytes_for_problem(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        let staged = HypercubeLastArrivalMatmulRoutineSettings::max_workspace_bytes(hw, problem);
        let shuffle =
            HypercubeShuffleLastArrivalMatmulRoutineSettings::max_workspace_bytes(hw, problem);
        match (staged, shuffle) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// Executes `tensors` under `strategy`, using `dequantizer` if an unsupported packed scheme
    /// must be materialized before contracting.
    pub fn execute_tensors(
        tensors: &MatmulTensors,
        strategy: &MatmulStrategy,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), MatmulError> {
        let hw = Hardware::from_client(tensors.client());
        match strategy {
            MatmulStrategy::Heuristic => Self::execute_heuristic(&hw, tensors, dequantizer)?,
            MatmulStrategy::Specific(kernel) => {
                Self::execute_specific(&hw, tensors, *kernel, dequantizer)?
            }
            MatmulStrategy::Configured(settings) => {
                MatmulSettingLauncher::launch(&hw, tensors, *settings)?;
            }
            #[cfg(feature = "multi-level")]
            MatmulStrategy::MultiLevel(_) => {
                return Err(MatmulError::UnsupportedLayout(
                    "multi-level strategy requires execute_bindings, not MatmulTensors",
                ));
            }
        }
        Ok(())
    }

    /// Converts low-level [`InputBinding`] / [`TensorBinding`] operands into [`MatmulTensors`]
    /// and executes them under a tiled `strategy`.
    #[allow(clippy::result_large_err, clippy::too_many_arguments)]
    pub fn execute_tiled_bindings(
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &MatmulElems,
        strategy: &MatmulStrategy,
        reading: MatmulReading,
        workspace: Option<MatmulWorkspace>,
    ) -> Result<(), MatmulSetupError> {
        let hw = Hardware::from_client(client);
        let lhs_stored = stored_from_input_binding(
            client,
            &hw,
            lhs,
            dtypes.lhs_global,
            MatmulOperand::Lhs.dimensions(),
        )?;
        let rhs_stored = stored_from_input_binding(
            client,
            &hw,
            rhs,
            dtypes.rhs_global,
            MatmulOperand::Rhs.dimensions(),
        )?;
        let out_plain = PlainTensor::new(out, dtypes.acc_global);
        let mut tensors = MatmulTensors::writing_into(
            client,
            lhs_stored,
            rhs_stored,
            out_plain,
            MatmulRowsKind::Tiled,
        )
        .map_err(MatmulSetupError::from)?
        .with_reading(reading.or_asked_by(dtypes));
        if let Some(workspace) = workspace {
            tensors = tensors.with_workspace(workspace);
        }
        Self::execute_tensors(&tensors, strategy, &NoTensorDequantizer)
            .map_err(matmul_error_to_setup)
    }

    /// Runs the heuristic fallback chain:
    /// - Float inputs: `PlaneShuffle` (first served) -> `CubeStaged` (default) -> `UnitRegisters`
    ///   (default).
    /// - Streamed packed inputs at 1 row: `PlaneShuffle` (packed) -> decode -> float heuristic.
    /// - Streamed packed inputs at >1 row or unread schemes: decode -> float heuristic.
    ///
    /// Stops immediately on any [`Decline::Broken`].
    pub fn execute_heuristic(
        hw: &Hardware,
        tensors: &MatmulTensors,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), Decline> {
        let is_packed =
            tensors.lhs().read() != StoredRead::Float || tensors.rhs().read() != StoredRead::Float;
        if !is_packed {
            return Self::execute_float_heuristic(hw, tensors);
        }

        let key = MatmulKey::from_tensors(tensors);
        let streamed = MatmulRace::from_key(hw, &key).is_some();
        if streamed && key.streamed_rows() == Some(1) {
            match Self::launch_plane_shuffle_first_served(hw, tensors) {
                Ok(()) => return Ok(()),
                Err(broken) if broken.is_broken() => return Err(broken),
                Err(_) => {}
            }
        }

        let decoded = Self::decode_both(hw, tensors, dequantizer)?;
        Self::execute_float_heuristic(hw, &decoded)
    }
}

impl MatmulExecutor {
    fn execute_float_heuristic(hw: &Hardware, tensors: &MatmulTensors) -> Result<(), Decline> {
        let attempts = [Self::launch_plane_shuffle_first_served(hw, tensors)];
        match first_served(attempts, ROUTINE_LISTS_NO_SETTING) {
            Ok(()) => return Ok(()),
            Err(broken) if broken.is_broken() => return Err(broken),
            Err(_) => {}
        }
        match MatmulSettingLauncher::launch(
            hw,
            tensors,
            MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT),
        ) {
            Ok(()) => return Ok(()),
            Err(broken) if broken.is_broken() => return Err(broken),
            Err(_) => {}
        }
        MatmulSettingLauncher::launch(
            hw,
            tensors,
            MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT),
        )
    }

    fn execute_specific(
        hw: &Hardware,
        tensors: &MatmulTensors,
        kernel: MatmulKernel,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), Decline> {
        match kernel {
            MatmulKernel::UnitRegisters => Self::execute_unit_registers(hw, tensors, dequantizer),
            MatmulKernel::UnitWholeK => Self::launch_first_served_in(
                hw,
                tensors,
                MatmulRowsKind::Whole,
                UnitWholeKMatmulRoutineSettings::list(hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            ),
            MatmulKernel::PlaneShuffle => Self::launch_plane_shuffle_first_served(hw, tensors),
            MatmulKernel::CubeShuffle => Self::launch_cube_shuffle_first_served(hw, tensors),
            MatmulKernel::CubeStaged => Self::launch_cube_staged_first_served(hw, tensors),
            MatmulKernel::CubeStagedFiller => {
                Self::launch_cube_staged_filler_first_served(hw, tensors)
            }
            MatmulKernel::CubeStagedTmaStored => {
                Self::launch_cube_staged_tma_stored_first_served(hw, tensors)
            }
            MatmulKernel::CubeStagedWgmma => Self::launch_first_served_in(
                hw,
                tensors,
                MatmulRowsKind::Tiled,
                CubeStagedWgmmaMatmulRoutineSettings::list(hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            ),
            MatmulKernel::HypercubeLastArrival => {
                Self::launch_hypercube_last_arrival_first_served(hw, tensors)
            }
            MatmulKernel::HypercubeShuffleLastArrival => Self::launch_first_served_in(
                hw,
                tensors,
                MatmulRowsKind::Whole,
                HypercubeShuffleLastArrivalMatmulRoutineSettings::packed_list(hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            ),
            MatmulKernel::BlockScaledTensorCores => Self::execute_block_scaled(hw, tensors),
        }
    }

    fn execute_unit_registers(
        hw: &Hardware,
        tensors: &MatmulTensors,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), Decline> {
        let is_packed =
            tensors.lhs().read() != StoredRead::Float || tensors.rhs().read() != StoredRead::Float;
        let settings =
            MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT);
        if is_packed {
            let decoded = Self::decode_both(hw, tensors, dequantizer)?;
            return MatmulSettingLauncher::launch(hw, &decoded, settings);
        }
        MatmulSettingLauncher::launch(hw, tensors, settings)
    }

    fn execute_block_scaled(hw: &Hardware, tensors: &MatmulTensors) -> Result<(), Decline> {
        let key = MatmulKey::from_tensors(tensors);
        if !MatmulRace::block_scaled_supported(hw, &key) {
            return Err(BLOCK_SCALED_TENSOR_CORES_UNSERVED);
        }
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Tiled)?;
        let problem = tensors.problem();
        if let Some((setting, prepared)) =
            CubeStagedMatmulRoutineSettings::first_served_block_scaled(hw, &problem)?
        {
            return MatmulSettingLauncher::wrap(hw, setting.into(), prepared).launch(&tensors);
        }
        let settings = CubeStagedTmaStoredMatmulRoutineSettings::block_scaled_list(hw)
            .into_iter()
            .map(MatmulRoutineSettings::from);
        first_served(
            settings.map(|s| {
                let prepared = MatmulSettingLauncher::prepare(hw, &problem, s)?;
                prepared.launch(&tensors)
            }),
            BLOCK_SCALED_TENSOR_CORES_UNSERVED,
        )
    }

    fn launch_plane_shuffle_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Whole)?;
        let problem = tensors.problem();
        let settings: Vec<MatmulRoutineSettings> = match problem.inputs.rhs.packing() {
            Some(_) => PlaneShuffleMatmulRoutineSettings::packed_list(hw),
            None => PlaneShuffleMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from)
        .collect();
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_cube_shuffle_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Whole)?;
        let problem = tensors.problem();
        let settings: Vec<MatmulRoutineSettings> = match problem.inputs.rhs.packing() {
            Some(_) => CubeShuffleMatmulRoutineSettings::packed_list(hw),
            None => CubeShuffleMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from)
        .collect();
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_cube_staged_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Tiled)?;
        let problem = tensors.problem();
        let packings = problem.packings();
        if packings.lhs.is_some() && packings.rhs.is_some() {
            if let Some((setting, prepared)) =
                CubeStagedMatmulRoutineSettings::first_served_block_scaled(hw, &problem)?
            {
                return MatmulSettingLauncher::wrap(hw, setting.into(), prepared).launch(&tensors);
            }
            let packed = CubeStagedMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from);
            return Self::prepare_and_launch_first_served(hw, &tensors, &problem, packed);
        }
        let settings = match packings != MatmulOperands::all(None) {
            true => CubeStagedMatmulRoutineSettings::packed_list(hw),
            false => CubeStagedMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from);
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_cube_staged_filler_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Tiled)?;
        let problem = tensors.problem();
        let settings = match problem.packings() != MatmulOperands::all(None) {
            true => CubeStagedFillerMatmulRoutineSettings::packed_list(hw),
            false => CubeStagedFillerMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from);
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_cube_staged_tma_stored_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Tiled)?;
        let problem = tensors.problem();
        let settings = match problem.packings() != MatmulOperands::all(None) {
            true => CubeStagedTmaStoredMatmulRoutineSettings::block_scaled_list(hw),
            false => CubeStagedTmaStoredMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from);
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_hypercube_last_arrival_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(MatmulRowsKind::Tiled)?;
        let problem = tensors.problem();
        let packings = problem.packings();
        if packings.lhs.is_some() && packings.rhs.is_some() {
            if let Some((setting, prepared)) =
                HypercubeLastArrivalMatmulRoutineSettings::first_served_block_scaled(
                    hw,
                    &problem,
                    workspace_policy_of(&problem),
                )?
            {
                return MatmulSettingLauncher::wrap(hw, setting.into(), prepared).launch(&tensors);
            }
            let packed = HypercubeLastArrivalMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from);
            return Self::prepare_and_launch_first_served(hw, &tensors, &problem, packed);
        }
        let settings = match packings != MatmulOperands::all(None) {
            true => HypercubeLastArrivalMatmulRoutineSettings::packed_list(hw),
            false => HypercubeLastArrivalMatmulRoutineSettings::list(hw),
        }
        .into_iter()
        .map(MatmulRoutineSettings::from);
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn launch_first_served_in(
        hw: &Hardware,
        tensors: &MatmulTensors,
        rows_kind: MatmulRowsKind,
        settings: impl IntoIterator<Item = MatmulRoutineSettings>,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(rows_kind)?;
        let problem = tensors.problem();
        Self::prepare_and_launch_first_served(hw, &tensors, &problem, settings)
    }

    fn prepare_and_launch_first_served(
        hw: &Hardware,
        tensors: &MatmulTensors,
        problem: &MatmulRoutineProblem,
        settings: impl IntoIterator<Item = MatmulRoutineSettings>,
    ) -> Result<(), Decline> {
        let prepared = first_served(
            settings
                .into_iter()
                .map(|s| MatmulSettingLauncher::prepare(hw, problem, s)),
            ROUTINE_LISTS_NO_SETTING,
        )?;
        prepared.launch(tensors)
    }

    fn decode_both(
        hw: &Hardware,
        tensors: &MatmulTensors,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<MatmulTensors, Decline> {
        let out_elem = tensors.out().elem();
        let lhs = decode_operand(
            hw,
            tensors.client(),
            tensors.lhs(),
            out_elem,
            MatmulOperand::Lhs,
            dequantizer,
        )?;
        let rhs = decode_operand(
            hw,
            tensors.client(),
            tensors.rhs(),
            out_elem,
            MatmulOperand::Rhs,
            dequantizer,
        )?;
        tensors.with_inputs(
            StoredTensor::plain(lhs),
            StoredTensor::plain(rhs),
            MatmulRowsKind::Tiled,
        )
    }
}

fn orient_decoded(handle: cubecl::std::tensor::TensorHandle, laid_along_k: bool) -> PlainTensor {
    let decoded = PlainTensor::from_handle(handle);
    match laid_along_k {
        true => decoded,
        false => decoded.transposed(),
    }
}

#[allow(clippy::result_large_err)]
fn matmul_error_to_setup(err: MatmulError) -> MatmulSetupError {
    match err {
        MatmulError::Declined(decline) => MatmulSetupError::from(decline),
        MatmulError::Setup(setup) => setup,
        other => MatmulSetupError::InvalidConfig(Box::new(other.to_string())),
    }
}

#[allow(clippy::result_large_err)]
fn stored_from_input_binding(
    client: &Client,
    hw: &Hardware,
    binding: InputBinding,
    elem: ElemType,
    dimensions: [Dimension; 2],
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
            let scale_elem = ElemType::from_scale_dtype(scale_dtype);
            let scales = PlainTensor::new(scale, scale_elem);
            StoredTensor::of_quantized(client, hw, data, scheme, scales, None, dimensions)
                .map_err(MatmulSetupError::from)
        }
    }
}
