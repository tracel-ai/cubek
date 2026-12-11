//! Crate-private matmul execution engine ([`MatmulExecutor`]) and operand dequantization
//! helper ([`decode_operand`]).

use crate::error::MatmulError;
use crate::kernels::prepared::MatmulSettingLauncher;
use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use crate::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine,
    CubeStagedMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedWgmmaMatmulRoutine, HypercubeLastArrivalMatmulRoutine, MatmulKey, MatmulRace,
    MatmulRoutine, MatmulRoutineSettings, MatmulTensors, PlaneDequantizeMatmulRoutine,
    PlaneShuffleMatmulRoutine, TensorDequantizer, UnitRegistersMatmulRoutineSettings,
    UnitWholeKMatmulRoutine,
};
use crate::strategy::{MatmulKernel, MatmulStrategy};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::{ROUTINE_LISTS_NO_SETTING, first_served};

/// Declined when a storage-tiled packed input cannot be decoded by [`PlaneDequantizeMatmulRoutine`]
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

/// Decodes one packed [`StoredTensor`] into a [`PlainTensor`] of `out_elem`, trying
/// [`PlaneDequantizeMatmulRoutine`] first and falling back to `dequantizer` unless the input is
/// storage-tiled or the decode hit [`Decline::Broken`].
pub(crate) fn decode_operand(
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
    match PlaneDequantizeMatmulRoutine::launch_on(
        hw,
        client,
        matrix,
        out_elem,
        &PlaneDequantizeMatmulRoutine::SETTINGS,
    ) {
        Ok(handle) => {
            let decoded = PlainTensor::from_handle(handle);
            Ok(match laid_along_k {
                true => decoded,
                false => decoded.transposed(),
            })
        }
        Err(broken) if broken.is_broken() => Err(broken),
        Err(_) if input.values().is_tiled() => Err(TILED_INPUT_UNDECODED),
        Err(_) => dequantizer.dequantize(operand, out_elem),
    }
}

/// Executes tiled matmul launches according to a [`MatmulStrategy`], propagating
/// [`Decline::Broken`] immediately without falling back.
pub(crate) struct MatmulExecutor;

impl MatmulExecutor {
    /// Executes `tensors` under `strategy`, using `dequantizer` if an unsupported packed scheme
    /// must be materialized before contracting.
    pub(crate) fn execute_tensors(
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

    /// Runs the heuristic fallback chain:
    /// - Float inputs: `PlaneShuffle` (first served) -> `CubeStaged` (default) -> `UnitRegisters`
    ///   (default).
    /// - Streamed packed inputs at 1 row: `PlaneShuffle` (packed) -> decode -> float heuristic.
    /// - Streamed packed inputs at >1 row or unread schemes: decode -> float heuristic.
    ///
    /// Stops immediately on any [`Decline::Broken`].
    pub(crate) fn execute_heuristic(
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
            match Self::launch_first_served::<PlaneShuffleMatmulRoutine, _, _>(hw, tensors) {
                Ok(()) => return Ok(()),
                Err(broken) if broken.is_broken() => return Err(broken),
                Err(_) => {}
            }
        }

        let decoded = Self::decode_both(hw, tensors, dequantizer)?;
        Self::execute_float_heuristic(hw, &decoded)
    }

    fn execute_float_heuristic(hw: &Hardware, tensors: &MatmulTensors) -> Result<(), Decline> {
        let attempts = [Self::launch_first_served::<PlaneShuffleMatmulRoutine, _, _>(hw, tensors)];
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
        let is_packed =
            tensors.lhs().read() != StoredRead::Float || tensors.rhs().read() != StoredRead::Float;
        match kernel {
            MatmulKernel::UnitRegisters => {
                if is_packed {
                    let decoded = Self::decode_both(hw, tensors, dequantizer)?;
                    MatmulSettingLauncher::launch(
                        hw,
                        &decoded,
                        MatmulRoutineSettings::UnitRegisters(
                            UnitRegistersMatmulRoutineSettings::DEFAULT,
                        ),
                    )
                } else {
                    MatmulSettingLauncher::launch(
                        hw,
                        tensors,
                        MatmulRoutineSettings::UnitRegisters(
                            UnitRegistersMatmulRoutineSettings::DEFAULT,
                        ),
                    )
                }
            }
            MatmulKernel::UnitWholeK => {
                Self::launch_first_served::<UnitWholeKMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::PlaneShuffle => {
                Self::launch_first_served::<PlaneShuffleMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::CubeShuffle => {
                Self::launch_first_served::<CubeShuffleMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::CubeStaged => {
                Self::launch_first_served::<CubeStagedMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::CubeStagedFiller => {
                Self::launch_first_served::<CubeStagedFillerMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::CubeStagedTmaStored => {
                Self::launch_first_served::<CubeStagedTmaStoredMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::CubeStagedWgmma => {
                Self::launch_first_served::<CubeStagedWgmmaMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::HypercubeLastArrival => {
                Self::launch_first_served::<HypercubeLastArrivalMatmulRoutine, _, _>(hw, tensors)
            }
            MatmulKernel::BlockScaledTensorCores => {
                let key = MatmulKey::from_tensors(tensors);
                if !MatmulRace::block_scaled_supported(hw, &key) {
                    return Err(BLOCK_SCALED_TENSOR_CORES_UNSERVED);
                }
                let settings: Vec<MatmulRoutineSettings> =
                    CubeStagedMatmulRoutine::block_scaled_settings(hw)
                        .into_iter()
                        .map(MatmulRoutineSettings::from)
                        .chain(
                            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                                .into_iter()
                                .map(MatmulRoutineSettings::from),
                        )
                        .collect();
                first_served(
                    settings
                        .into_iter()
                        .map(|s| MatmulSettingLauncher::launch(hw, tensors, s)),
                    BLOCK_SCALED_TENSOR_CORES_UNSERVED,
                )
            }
        }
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

    fn launch_first_served<R, Mk, SM>(hw: &Hardware, tensors: &MatmulTensors) -> Result<(), Decline>
    where
        R: MatmulRoutine<Mk, SM>,
        Mk: MatmulMicrokernel,
    {
        let tensors = tensors.as_rows_kind(R::ROWS_KIND)?;
        let (blueprint, grid) = R::prepare_first_served(hw, &tensors.problem())?;
        R::dispatch_into_buffer(&tensors, blueprint, grid)
    }
}
