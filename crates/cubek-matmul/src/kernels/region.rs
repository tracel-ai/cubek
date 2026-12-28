//! Public region-handoff matmul facade ([`MatmulRegion`], [`MatmulRegionStrategy`]) routed through
//! `cubek-compose`.

use crate::kernels::problem_describer::MatmulProblemDescriber;
use crate::kernels::{
    CubeStagedRegionMatmulRoutineSettings, MatmulRegionPrepared, MatmulRegionSpec,
    MatmulRoutineProblem,
};
use cubecl::tile::launch::Decline;
use cubek_compose::{Composable, CompositionRecorder, PreparedLaunch, WorkspacePolicy};
use cubek_std::Hardware;
use cubek_std::routine::{ROUTINE_LISTS_NO_SETTING, first_served};
use cubek_std::sink::SinkContract;
use cubek_std::tensor::Placement;

/// Strategy for region-handoff matmul launches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MatmulRegionStrategy {
    /// Pick the first region-handoff setting that serves the product on the device.
    #[default]
    Heuristic,
    /// Run a specific [`CubeStagedRegionMatmulRoutineSettings`] configuration.
    Specific(CubeStagedRegionMatmulRoutineSettings),
}

/// Zero-allocation [`Composable`] wrapper pairing a borrowed [`MatmulRoutineProblem`] with a
/// destination [`MatmulRegionSpec`].
pub struct MatmulRegionProblem<'a> {
    pub product: &'a MatmulRoutineProblem,
    pub spec: MatmulRegionSpec,
}

impl MatmulRegionProblem<'_> {
    /// Builds the [`SinkContract`] for a region-handoff launch under `spec`.
    pub fn sink_contract(spec: MatmulRegionSpec) -> SinkContract {
        SinkContract {
            requires_uniform_control_flow: true,
            single_write_per_cell: true,
            allow_plane_group_region: true,
            requires_whole_planes: true,
            extra_shared_memory_bytes: spec.extra_shared_memory_bytes,
            require_region_handoff: true,
            ..SinkContract::default()
        }
    }
}

impl Composable for MatmulRegionProblem<'_> {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        MatmulProblemDescriber::describe(
            self.product,
            recorder,
            Some(Placement {
                elem_alignment: self.spec.output_alignment,
                start_bytes: self.spec.output_start_bytes,
            }),
        );
    }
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
        CubeStagedRegionMatmulRoutineSettings::all_list(hw)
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
        prepare_region(self.strategy, hw, product, spec)
    }
}

fn prepare_region(
    strategy: MatmulRegionStrategy,
    hw: &Hardware,
    product: &MatmulRoutineProblem,
    spec: MatmulRegionSpec,
) -> Result<MatmulRegionPrepared, Decline> {
    let problem = MatmulRegionProblem { product, spec };
    let contract = MatmulRegionProblem::sink_contract(spec);
    let (settings, prepared) = match strategy {
        MatmulRegionStrategy::Heuristic => {
            let candidates = match product.is_packed() {
                true => [
                    CubeStagedRegionMatmulRoutineSettings::block_scaled_list(hw),
                    CubeStagedRegionMatmulRoutineSettings::packed_list(hw),
                ]
                .concat(),
                false => CubeStagedRegionMatmulRoutineSettings::list(hw),
            };
            first_served(
                candidates.into_iter().map(|settings| {
                    PreparedLaunch::prepare_composable_with_contract(
                        hw,
                        &problem,
                        &settings.scope_settings(),
                        WorkspacePolicy::Absent,
                        Some(&contract),
                    )
                    .map(|prepared| (settings, prepared))
                }),
                ROUTINE_LISTS_NO_SETTING,
            )?
        }
        MatmulRegionStrategy::Specific(settings) => {
            let prepared = PreparedLaunch::prepare_composable_with_contract(
                hw,
                &problem,
                &settings.scope_settings(),
                WorkspacePolicy::Absent,
                Some(&contract),
            )?;
            (settings, prepared)
        }
    };
    Ok(MatmulRegionPrepared::new(hw.clone(), settings, prepared))
}
