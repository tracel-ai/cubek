//! Prepared region-handoff matmul launch ([`MatmulRegionPrepared`]).

use crate::kernels::{
    CubeStagedRegionMatmulRoutine, CubeStagedRegionMatmulRoutineBlueprint, CubeStagedRegionProblem,
    MatmulRegionBinding, MatmulRegionOutput, MatmulRegionSpec, MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{Decline, DestinationLaunch};
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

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
    ///
    /// # Assumptions
    ///
    /// - `tensors` states the same problem and column roles that this launch was prepared on.
    ///
    /// # Guarantees
    ///
    /// - Launches the kernel once without allocating temporary buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if the blueprint was prepared for different column roles or
    /// fails TMA descriptor binding.
    pub fn dispatch<O: DestinationLaunch>(
        self,
        tensors: &MatmulTensors<MatmulRegionOutput>,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        CubeStagedRegionMatmulRoutine::dispatch::<O>(tensors, self.blueprint, self.grid, sink)
    }
}

impl MatmulRegionPrepared {
    pub(crate) fn new(blueprint: CubeStagedRegionMatmulRoutineBlueprint, grid: Grid) -> Self {
        Self { blueprint, grid }
    }
}
