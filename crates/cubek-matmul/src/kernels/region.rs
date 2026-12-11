//! Public region-handoff matmul facade ([`MatmulRegion`], [`MatmulRegionStrategy`],
//! [`MatmulRegionPrepared`]) for fused consumers such as `cubek-swiglu`.

use crate::kernels::{
    CubeStagedRegionMatmulRoutine, CubeStagedRegionMatmulRoutineBlueprint,
    CubeStagedRegionMatmulRoutineSettings, CubeStagedRegionProblem, MatmulRegionBinding,
    MatmulRegionOutput, MatmulRegionSpec, MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{Decline, DestinationLaunch};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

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
/// region to a caller-supplied [`DestinationLaunch`] (e.g., fused gated SwiGLU).
///
/// Output vectorization and extra shared-memory reservations are passed via [`MatmulRegionSpec`]
/// into [`prepare`](Self::prepare), so all validation happens before launch with zero post-prepare
/// mutation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MatmulRegion {
    strategy: MatmulRegionStrategy,
}

impl MatmulRegion {
    /// Creates a region-handoff matmul operation configured with `strategy`.
    pub fn new(strategy: MatmulRegionStrategy) -> Self {
        Self { strategy }
    }

    /// Lists every region-handoff setting worth racing on `hw` (float and block-scaled).
    pub fn settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        let mut list = CubeStagedRegionMatmulRoutine::settings(hw);
        list.extend(CubeStagedRegionMatmulRoutine::block_scaled_settings(hw));
        list
    }

    /// Prepares a region-handoff matmul for `product` and `spec` on `hw`.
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
        Ok(MatmulRegionPrepared { blueprint, grid })
    }
}

/// Prepared region-handoff matmul launch.
///
/// Two prepared region launches compare equal when their compiled blueprint and cube dimensions
/// match.
#[derive(Debug, Clone)]
pub struct MatmulRegionPrepared {
    blueprint: CubeStagedRegionMatmulRoutineBlueprint,
    grid: Grid,
}

impl PartialEq for MatmulRegionPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.blueprint == other.blueprint && self.grid.launch.cube_dim == other.grid.launch.cube_dim
    }
}

impl Eq for MatmulRegionPrepared {}

impl MatmulRegionPrepared {
    /// Prepared blueprint.
    pub fn blueprint(&self) -> &CubeStagedRegionMatmulRoutineBlueprint {
        &self.blueprint
    }

    /// Prepared launch grid (including any `extra_shared_memory_bytes` requested in
    /// [`MatmulRegionSpec`]).
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Rows covered by one cube's drained shared-memory box.
    pub fn cube_box_row_count(&self) -> usize {
        self.blueprint.partitioning.rows() as usize
    }

    /// Columns per role covered by one cube's drained shared-memory box.
    pub fn cube_box_col_count(&self) -> usize {
        self.blueprint.partitioning.columns() as usize
    }

    /// Cost estimate of this prepared region launch on `product` and `spec`.
    pub fn estimate(
        &self,
        product: &MatmulRoutineProblem,
        spec: MatmulRegionSpec,
    ) -> KernelEstimate {
        let problem = CubeStagedRegionProblem {
            product: product.clone(),
            spec,
        };
        let mut estimate = KernelEstimate::from(&self.grid);
        CubeStagedRegionMatmulRoutine::estimate(
            &problem,
            &self.blueprint,
            &self.grid,
            &mut estimate,
        );
        estimate
    }

    /// Launches this prepared region matmul, constructing the destination operand via `sink`.
    pub fn dispatch<O: DestinationLaunch>(
        self,
        tensors: &MatmulTensors<MatmulRegionOutput>,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        CubeStagedRegionMatmulRoutine::dispatch::<O>(tensors, self.blueprint, self.grid, sink)
    }
}
