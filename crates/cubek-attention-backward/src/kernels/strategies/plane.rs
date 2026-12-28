//! [`PlaneFragmentAttentionBackward`]: the plane walk owned by the queries, then the one owned by
//! the keys.

use crate::kernels::binder::AttentionBackwardBinder;
use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
use crate::kernels::{
    AttentionBackwardLaunch, AttentionBackwardLhsGradProblem, AttentionBackwardProblem,
    AttentionBackwardRhsGradProblem, AttentionBackwardTensors,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{
    PlaneColGradMicrokernelSettings, PlaneDualContractGradSettings, PlaneRowGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// The backward pass on plane-scope fragment dual-contraction-grad stages: row-owned (`dQ`,
/// `delta`), then column-owned (`dK`, `dV`), both on the same planes per cube and the same ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneFragmentAttentionBackward;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentAttentionBackwardSettings {
    pub query_gradient: PlaneRowGradMicrokernelSettings,
    pub key_gradient: PlaneColGradMicrokernelSettings,
    /// Planes each launch groups in one cube.
    pub planes: NonZeroUsize,
    /// How a plane holds its stages.
    pub pipelining: Pipelining,
}

impl PlaneFragmentAttentionBackwardSettings {
    pub const DEFAULT: Self = Self {
        query_gradient: PlaneRowGradMicrokernelSettings::DEFAULT,
        key_gradient: PlaneColGradMicrokernelSettings::DEFAULT,
        planes: NonZeroUsize::MIN,
        pipelining: Pipelining::SINGLE,
    };
}

impl core::fmt::Display for PlaneFragmentAttentionBackwardSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-fragment-attention-backward query-gradient[{}] key-gradient[{}] planes={}{}",
            self.query_gradient, self.key_gradient, self.planes, self.pipelining
        )
    }
}

/// What [`PlaneFragmentAttentionBackward`] launches, in order.
#[derive(Debug, Clone)]
pub struct PlaneFragmentAttentionBackwardBlueprint {
    pub queries: PreparedLaunch,
    pub keys: PreparedLaunch,
}

impl AttentionBackwardLaunch for PlaneFragmentAttentionBackward {
    type Settings = PlaneFragmentAttentionBackwardSettings;
    type Blueprint = PlaneFragmentAttentionBackwardBlueprint;

    /// Each walk's microkernel's settings, the other's and the strategy's at their default, then
    /// two planes a cube, and two stages in flight.
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings> {
        let lead = PlaneFragmentAttentionBackwardSettings::DEFAULT;
        let queries = AttentionBackwardScheduleMapper::non_lead(
            PlaneDualContractGradSettings::listed_row_microkernels(hw),
            |query_gradient| Self::Settings {
                query_gradient,
                ..lead
            },
        );
        let keys = AttentionBackwardScheduleMapper::non_lead(
            PlaneDualContractGradSettings::listed_col_microkernels(hw),
            |key_gradient| Self::Settings {
                key_gradient,
                ..lead
            },
        );
        let rings = [Pipelining::DOUBLE].map(|pipelining| Self::Settings { pipelining, ..lead });
        // The lead's ring and two stages in flight, each with its fragments loaded ahead.
        let ahead = AttentionBackwardScheduleMapper::fragments_ahead(
            [lead.pipelining, Pipelining::DOUBLE],
            |pipelining| Self::Settings { pipelining, ..lead },
        );
        core::iter::once(lead)
            .chain(queries)
            .chain(keys)
            .chain([Self::Settings {
                planes: NonZeroUsize::MIN.saturating_add(1),
                ..lead
            }])
            .chain(rings)
            .chain(ahead)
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
            &AttentionBackwardScheduleMapper::map_plane_row(
                settings.query_gradient,
                settings.planes,
                settings.pipelining,
            ),
        )?;
        let keys = AttentionBackwardBinder::prepare_stage(
            hw,
            &rhs_problem,
            &AttentionBackwardScheduleMapper::map_plane_col(
                settings.key_gradient,
                settings.planes,
                settings.pipelining,
            ),
        )?;
        Ok(PlaneFragmentAttentionBackwardBlueprint { queries, keys })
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
