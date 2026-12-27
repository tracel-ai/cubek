//! Prepared region-handoff matmul launch ([`MatmulRegionPrepared`]) backed by `cubek-compose`.

use crate::kernels::region::{MatmulRegionProblem, region_sink_contract};
use crate::kernels::{
    CubeStagedRegionMatmulRoutineSettings, MatmulRegionBinding, MatmulRegionOutput,
    MatmulRegionSpec, MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{Decline, DestinationLaunch};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, LaunchOperands, PreparedLaunch, WorkspacePolicy,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Breakable, Grid};

const REGION_PREPARED_META: &str =
    "a prepared region launch carries tiled-contraction binding metadata";

/// Prepared region-handoff matmul launch.
///
/// Two prepared region launches compare equal when their compiled blueprint and cube dimensions
/// match.
#[derive(Debug, Clone)]
pub struct MatmulRegionPrepared {
    hw: Hardware,
    settings: CubeStagedRegionMatmulRoutineSettings,
    prepared: PreparedLaunch,
}

impl PartialEq for MatmulRegionPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.prepared.blueprint() == other.prepared.blueprint()
            && self.prepared.grid().launch.cube_dim == other.prepared.grid().launch.cube_dim
    }
}

impl Eq for MatmulRegionPrepared {}

impl MatmulRegionPrepared {
    /// Prepared composition blueprint.
    pub fn blueprint(&self) -> &CompositionBlueprint {
        self.prepared.blueprint()
    }

    /// Underlying [`PreparedLaunch`].
    pub fn prepared_launch(&self) -> &PreparedLaunch {
        &self.prepared
    }

    /// Prepared launch grid.
    pub fn grid(&self) -> &Grid {
        self.prepared.grid()
    }

    /// Rows covered by one cube's drained shared-memory box.
    pub fn cube_box_row_count(&self) -> usize {
        self.prepared
            .contract_meta()
            .expect(REGION_PREPARED_META)
            .box_row_count
    }

    /// Columns per role covered by one cube's drained shared-memory box.
    pub fn cube_box_col_count(&self) -> usize {
        self.prepared
            .contract_meta()
            .expect(REGION_PREPARED_META)
            .box_col_count
    }

    /// Cost estimate of this prepared region launch on `product` and `spec`.
    pub fn estimate(
        &self,
        product: &MatmulRoutineProblem,
        spec: MatmulRegionSpec,
    ) -> KernelEstimate {
        if let Some(estimate) = self.prepared.estimate() {
            return estimate.clone();
        }
        let problem = MatmulRegionProblem { product, spec };
        let contract = region_sink_contract(spec);
        PreparedLaunch::prepare_composable_estimated(
            &self.hw,
            &problem,
            &self.settings.scope_settings(),
            WorkspacePolicy::Absent,
            Some(&contract),
        )
        .ok()
        .and_then(|estimated| estimated.estimate().cloned())
        .unwrap_or_else(|| KernelEstimate::from(self.prepared.grid()))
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
    /// Returns [`Decline::Broken`] if the launch was prepared for different column roles or fails
    /// TMA/operand binding.
    pub fn dispatch<O: DestinationLaunch>(
        self,
        tensors: &MatmulTensors<MatmulRegionOutput>,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        let Some(meta) = self.prepared.contract_meta() else {
            return Breakable::broken(REGION_PREPARED_META);
        };
        let binding = tensors.bind_region_handoff_prepared(&self.prepared)?;
        let out = sink(binding.out);
        self.prepared.execute::<O>(
            tensors.client(),
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                elements: meta.kernel_elements,
                output_width_count: self.prepared.width(),
            },
            out,
            None,
        )
    }
}

impl MatmulRegionPrepared {
    pub(crate) fn new(
        hw: Hardware,
        settings: CubeStagedRegionMatmulRoutineSettings,
        prepared: PreparedLaunch,
    ) -> Self {
        Self {
            hw,
            settings,
            prepared,
        }
    }
}
