//! Public region-handoff matmul facade ([`MatmulRegion`], [`MatmulRegionStrategy`]) for fused
//! consumers such as `cubek-swiglu`.

use crate::kernels::{
    CubeStagedRegionMatmulRoutine, CubeStagedRegionMatmulRoutineSettings, CubeStagedRegionProblem,
    MatmulRegionPrepared, MatmulRegionSpec, MatmulRoutineProblem,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Strategy for region-handoff matmul launches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MatmulRegionStrategy {
    /// Pick the first region-handoff setting that serves the product on the device.
    #[default]
    Heuristic,
    /// Run a specific [`CubeStagedRegionMatmulRoutineSettings`] configuration.
    Specific(CubeStagedRegionMatmulRoutineSettings),
}

/// Entry point for matmuls that drain each cube's tile box whole into shared memory and hand the
/// region to a caller-supplied [`DestinationLaunch`](cubecl::tile::launch::DestinationLaunch).
///
/// # Assumptions
///
/// - `product.roles` matches the column-role layout of the weight tensor bound at dispatch.
/// - `spec` accurately states the destination buffer's alignment, byte start offset, and any
///   additional cube shared memory reserved by the consumer.
///
/// # Guarantees
///
/// - All output vectorization and extra shared-memory checks run inside [`prepare`](Self::prepare)
///   with zero post-prepare mutation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MatmulRegion {
    strategy: MatmulRegionStrategy,
}

impl MatmulRegion {
    /// Creates a region-handoff matmul operation configured with `strategy`.
    pub fn new(strategy: MatmulRegionStrategy) -> Self {
        Self { strategy }
    }

    /// Lists every region-handoff setting worth racing on `hw` (float, packed, and block-scaled).
    pub fn settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        CubeStagedRegionMatmulRoutine::all_settings(hw)
    }

    /// Lists every block-scaled region-handoff setting worth racing on `hw`, including the
    /// extended `M >= 32` and large-`M` whole-box shapes.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        CubeStagedRegionMatmulRoutine::block_scaled_extended_settings(hw)
    }

    /// Prepares a region-handoff matmul for `product` and `spec` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `hw` lacks TMA support for a setting with `filling_planes > 0`,
    /// shared memory (including `spec.extra_shared_memory_bytes`) exceeds the device budget, or the
    /// configured setting declines `product`.
    pub fn prepare(
        &self,
        hw: &Hardware,
        product: &MatmulRoutineProblem,
        spec: MatmulRegionSpec,
    ) -> Result<MatmulRegionPrepared, Decline> {
        let problem = CubeStagedRegionProblem {
            product: product.clone(),
            spec,
        };
        let (blueprint, grid) = match self.strategy {
            MatmulRegionStrategy::Heuristic => {
                CubeStagedRegionMatmulRoutine::prepare_first_served(hw, &problem)?
            }
            MatmulRegionStrategy::Specific(settings) => {
                CubeStagedRegionMatmulRoutine::prepare(hw, &problem, &settings)?
            }
        };
        Ok(MatmulRegionPrepared::new(blueprint, grid))
    }
}
