//! [`UnitAttentionBackward`]: the unit walk owned by the queries, then the one owned by the keys.

use crate::kernels::binder::AttentionBackwardBinder;
use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
use crate::kernels::{
    AttentionBackwardLaunch, AttentionBackwardLhsGradProblem, AttentionBackwardProblem,
    AttentionBackwardRhsGradProblem, AttentionBackwardTensors,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{
    UnitColGradMicrokernelSettings, UnitDualContractGradSettings, UnitRowGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// The backward pass on unit-scope dual-contraction-grad stages: row-owned (`dQ`, `delta`), then
/// column-owned (`dK`, `dV`). This kind's floor: it asks nothing of the hardware, so it runs
/// everywhere.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitAttentionBackward;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitAttentionBackwardSettings {
    pub query_gradient: UnitRowGradMicrokernelSettings,
    pub key_gradient: UnitColGradMicrokernelSettings,
    /// Planes each launch groups its units in, a cube.
    pub planes: NonZeroUsize,
}

impl UnitAttentionBackwardSettings {
    pub const DEFAULT: Self = Self {
        query_gradient: UnitRowGradMicrokernelSettings::DEFAULT,
        key_gradient: UnitColGradMicrokernelSettings::DEFAULT,
        planes: NonZeroUsize::MIN.saturating_add(1),
    };
}

impl core::fmt::Display for UnitAttentionBackwardSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "unit-attention-backward query-gradient[{}] key-gradient[{}] planes={}",
            self.query_gradient, self.key_gradient, self.planes
        )
    }
}

/// What [`UnitAttentionBackward`] launches, in order.
#[derive(Debug, Clone)]
pub struct UnitAttentionBackwardBlueprint {
    pub queries: PreparedLaunch,
    pub keys: PreparedLaunch,
}

impl AttentionBackwardLaunch for UnitAttentionBackward {
    type Settings = UnitAttentionBackwardSettings;
    type Blueprint = UnitAttentionBackwardBlueprint;

    /// Each walk's microkernel's settings, the other's and the planes at their default, then a
    /// cube as full as the device holds ([`Hardware::full_cube_planes`]).
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings> {
        let lead = UnitAttentionBackwardSettings::DEFAULT;
        let queries = AttentionBackwardScheduleMapper::non_lead(
            UnitDualContractGradSettings::listed_row_microkernels(hw),
            |query_gradient| Self::Settings {
                query_gradient,
                ..lead
            },
        );
        let keys = AttentionBackwardScheduleMapper::non_lead(
            UnitDualContractGradSettings::listed_col_microkernels(hw),
            |key_gradient| Self::Settings {
                key_gradient,
                ..lead
            },
        );
        let full = Self::Settings {
            planes: NonZeroUsize::MIN.saturating_add(hw.full_cube_planes().saturating_sub(1)),
            ..lead
        };

        core::iter::once(lead)
            .chain(queries)
            .chain(keys)
            .chain([full])
            .collect()
    }

    fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &Self::Settings,
    ) -> Result<Self::Blueprint, Decline> {
        let lhs_problem = AttentionBackwardLhsGradProblem::from_problem(problem);
        let rhs_problem = AttentionBackwardRhsGradProblem::from_problem(problem);
        let queries = AttentionBackwardBinder::prepare_stage(
            hw,
            &lhs_problem,
            &AttentionBackwardScheduleMapper::map_unit_row(
                settings.query_gradient,
                settings.planes,
            ),
        )?;
        let keys = AttentionBackwardBinder::prepare_stage(
            hw,
            &rhs_problem,
            &AttentionBackwardScheduleMapper::map_unit_col(settings.key_gradient, settings.planes),
        )?;
        Ok(UnitAttentionBackwardBlueprint { queries, keys })
    }

    fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        blueprint: Self::Blueprint,
    ) -> Result<(), Decline> {
        AttentionBackwardBinder::bind_and_launch_row_grad(tensors, &blueprint.queries)?;
        AttentionBackwardBinder::bind_and_launch_col_grad(tensors, &blueprint.keys, None)?;
        Ok(())
    }

    fn estimates(
        _problem: &AttentionBackwardProblem,
        blueprint: &Self::Blueprint,
    ) -> Vec<KernelEstimate> {
        vec![
            AttentionBackwardBinder::estimate_stage(&blueprint.queries),
            AttentionBackwardBinder::estimate_stage(&blueprint.keys),
        ]
    }
}
