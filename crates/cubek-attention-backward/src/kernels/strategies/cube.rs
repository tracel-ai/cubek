//! [`CubeStagedAttentionBackward`]: the cube staged walk owned by the queries, then the one owned
//! by the keys, and a cast of the keys' sums where the key walk's heads are apart.

use crate::kernels::binder::AttentionBackwardBinder;
use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
use crate::kernels::{
    AttentionBackwardLaunch, AttentionBackwardLhsGradProblem, AttentionBackwardProblem,
    AttentionBackwardRhsGradProblem, AttentionBackwardTensors, KeyHeads, KeyHeadsBlueprint,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{
    CubeColGradMicrokernelSettings, CubeDualContractGradSettings, CubeRowGradMicrokernelSettings,
    PlaneColGradMicrokernelSettings, ScoreHolder,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// The backward pass on cube-staged dual-contraction-grad stages: row-owned (`dQ`, `delta`), then
/// column-owned (`dK`, `dV`) with group heads together, or atomic column-owned sums plus a plane
/// copy-cast with them apart. Both walks hold their stages on the same ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedAttentionBackward;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionBackwardSettings {
    pub query_gradient: CubeRowGradMicrokernelSettings,
    pub key_gradient: CubeColGradMicrokernelSettings,
    /// How a cube holds its stages.
    pub pipelining: Pipelining,
    /// How the key walk's cubes take the heads of a group.
    pub key_heads: KeyHeads,
}

impl CubeStagedAttentionBackwardSettings {
    pub const DEFAULT: Self = Self {
        query_gradient: CubeRowGradMicrokernelSettings::DEFAULT,
        key_gradient: CubeColGradMicrokernelSettings::DEFAULT,
        pipelining: Pipelining::SINGLE,
        key_heads: KeyHeads::Together,
    };
}

impl core::fmt::Display for CubeStagedAttentionBackwardSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-attention-backward query-gradient[{}] key-gradient[{}]{}{}",
            self.query_gradient, self.key_gradient, self.pipelining, self.key_heads
        )
    }
}

/// What [`CubeStagedAttentionBackward`] launches, in order: two stages with the key walk's heads
/// together, three with them apart.
#[derive(Debug, Clone)]
pub struct CubeStagedAttentionBackwardBlueprint {
    pub queries: PreparedLaunch,
    pub keys: KeyHeadsBlueprint<PreparedLaunch>,
}

impl AttentionBackwardLaunch for CubeStagedAttentionBackward {
    type Settings = CubeStagedAttentionBackwardSettings;
    type Blueprint = CubeStagedAttentionBackwardBlueprint;

    /// Each walk's microkernel's settings, the other's and the ring at their default, then two
    /// stages in flight, then each key walk holding its score with two stages in flight, then
    /// both walks holding theirs on the narrow key walks, then those with the key walk's heads
    /// apart.
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings> {
        let lead = CubeStagedAttentionBackwardSettings::DEFAULT;
        let queries = AttentionBackwardScheduleMapper::non_lead(
            CubeDualContractGradSettings::listed_row_microkernels(hw),
            |query_gradient| Self::Settings {
                query_gradient,
                ..lead
            },
        );
        let keys = AttentionBackwardScheduleMapper::non_lead(
            CubeDualContractGradSettings::listed_col_microkernels(hw),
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
        // A key walk holding its score in fragments runs nothing but its products between two
        // fills, so its next stage lands under them: each such setting with two stages in
        // flight.
        let score_holding = CubeDualContractGradSettings::listed_col_microkernels(hw)
            .into_iter()
            .filter(|key_gradient| key_gradient.holder() == ScoreHolder::Fragments)
            .map(|key_gradient| Self::Settings {
                key_gradient,
                pipelining: Pipelining::DOUBLE,
                ..lead
            });
        // Both walks holding their scores in fragments, with two stages in flight: every
        // query walk holding it with each narrow key walk holding it, one key fragment a plane on
        // two or four planes. Wider key walks and a ring of one stage never won once the stages
        // were swizzled, so they are left to the lists above.
        let queries_holding: Vec<_> = CubeDualContractGradSettings::listed_row_microkernels(hw)
            .into_iter()
            .filter(|query_gradient| query_gradient.holder() == ScoreHolder::Fragments)
            .collect();
        let narrow_keys = [(2, 2), (2, 4), (4, 2), (4, 4), (8, 4)].map(|(queries, planes)| {
            CubeColGradMicrokernelSettings {
                plane: PlaneColGradMicrokernelSettings::fragments(1, queries).score_in_fragments(),
                planes_along_keys: NonZeroUsize::MIN.saturating_add(planes - 1),
            }
        });
        let both = narrow_keys
            .into_iter()
            .flat_map(|key_gradient| {
                queries_holding
                    .iter()
                    .map(move |&query_gradient| Self::Settings {
                        query_gradient,
                        key_gradient,
                        pipelining: Pipelining::DOUBLE,
                        ..lead
                    })
            })
            .collect::<Vec<_>>();
        // Each of those with the key walk's heads apart: where the first keys' cube, walking every
        // head, is what the launch waits on, on devices with `f32` atomic adds.
        let has_atomic_add = hw
            .properties
            .atomic_type_usage(cubecl::ir::Type::atomic(AttentionBackwardProblem::SUM))
            .contains(cubecl::features::AtomicUsage::Add);
        let apart = has_atomic_add
            .then(|| {
                both.iter().map(|settings| Self::Settings {
                    key_heads: KeyHeads::Apart,
                    ..*settings
                })
            })
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        core::iter::once(lead)
            .chain(queries)
            .chain(keys)
            .chain(rings)
            .chain(ahead)
            .chain(score_holding)
            .chain(both)
            .chain(apart)
            .collect()
    }

    fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &Self::Settings,
    ) -> Result<Self::Blueprint, Decline> {
        let queries = AttentionBackwardBinder::prepare_stage(
            hw,
            &AttentionBackwardLhsGradProblem::from_problem(problem),
            &AttentionBackwardScheduleMapper::map_cube_row(
                settings.query_gradient,
                settings.pipelining,
            ),
        )?;
        let keys_launch = AttentionBackwardBinder::prepare_stage(
            hw,
            &AttentionBackwardRhsGradProblem::from_problem(problem),
            &AttentionBackwardScheduleMapper::map_cube_col(
                settings.key_gradient,
                settings.pipelining,
                settings.key_heads,
            ),
        )?;
        let keys = AttentionBackwardBinder::prepare_key_heads(
            hw,
            problem,
            settings.key_heads,
            keys_launch,
        )?;
        Ok(CubeStagedAttentionBackwardBlueprint { queries, keys })
    }

    fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        blueprint: Self::Blueprint,
    ) -> Result<(), Decline> {
        AttentionBackwardBinder::bind_and_launch_row_grad(tensors, &blueprint.queries)?;
        AttentionBackwardBinder::dispatch_key_heads(&blueprint.keys, tensors, |walk, sums| {
            AttentionBackwardBinder::bind_and_launch_col_grad(tensors, walk, sums)
        })
    }

    fn estimates(
        _problem: &AttentionBackwardProblem,
        blueprint: &Self::Blueprint,
    ) -> Vec<KernelEstimate> {
        core::iter::once(AttentionBackwardBinder::estimate_stage(&blueprint.queries))
            .chain(
                AttentionBackwardBinder::key_heads_estimates(&blueprint.keys)
                    .into_iter()
                    .flatten(),
            )
            .collect()
    }
}
