//! [`HypercubeAttentionBackward`]: the delta stage, the hypercube joint walk, and the casts out
//! of the sums it added into.

use crate::kernels::binder::AttentionBackwardBinder;
use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
use crate::kernels::{
    AttentionBackwardCopyCastProblem, AttentionBackwardDeltaProblem,
    AttentionBackwardJointGradProblem, AttentionBackwardLaunch, AttentionBackwardProblem,
    AttentionBackwardTensors, KeyGradientSums, KeyHeads, KeyHeadsBlueprint, QueryGradientSum,
    fragments_ahead,
};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{
    HypercubeColGradMicrokernelSettings, HypercubeDualContractGradSettings,
    PlaneRowDotMicrokernelSettings, ScoreHolder,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// The backward pass that walks the tiles once, owned by the keys: standalone plane row-dot
/// (`delta`), then hypercube joint gradient (`dK`, `dV`, atomic `dQ`) with group heads together or
/// apart (followed by a paired key/value copy-cast when apart), then a plane copy-cast draining
/// the query gradient sum. A device without `f32` atomic adds declines it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeAttentionBackward;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeAttentionBackwardSettings {
    pub delta: PlaneRowDotMicrokernelSettings,
    pub key_gradient: HypercubeColGradMicrokernelSettings,
    /// How a cube holds its stages.
    pub pipelining: Pipelining,
    /// How the key walk's cubes take the heads of a group.
    pub key_heads: KeyHeads,
}

impl HypercubeAttentionBackwardSettings {
    pub const DEFAULT: Self = Self {
        delta: PlaneRowDotMicrokernelSettings::DEFAULT,
        key_gradient: HypercubeColGradMicrokernelSettings::DEFAULT,
        pipelining: Pipelining::SINGLE,
        key_heads: KeyHeads::Together,
    };
}

impl core::fmt::Display for HypercubeAttentionBackwardSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "hypercube-attention-backward delta[{}] key-gradient[{}]{}{}",
            self.delta, self.key_gradient, self.pipelining, self.key_heads
        )
    }
}

/// What [`HypercubeAttentionBackward`] launches, in order: three stages with the key walk's heads
/// together, four with them apart.
#[derive(Debug, Clone)]
pub struct HypercubeAttentionBackwardBlueprint {
    pub delta: PreparedLaunch,
    pub keys: KeyHeadsBlueprint<PreparedLaunch>,
    pub cast_queries: PreparedLaunch,
}

impl AttentionBackwardLaunch for HypercubeAttentionBackward {
    type Settings = HypercubeAttentionBackwardSettings;
    type Blueprint = HypercubeAttentionBackwardBlueprint;

    /// The key walk's microkernel's settings at the default ring, then two stages in flight, then
    /// each key walk holding its score on them, then some of those with the key walk's heads
    /// apart.
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings> {
        let lead = HypercubeAttentionBackwardSettings::DEFAULT;
        let keys = HypercubeDualContractGradSettings::listed_microkernels(hw)
            .into_iter()
            .skip(1)
            .map(|key_gradient| Self::Settings {
                key_gradient,
                ..lead
            });
        let rings = [Pipelining::DOUBLE].map(|pipelining| Self::Settings { pipelining, ..lead });
        // The lead's ring and two stages in flight, each with its fragments loaded ahead.
        let ahead = fragments_ahead([lead.pipelining, Pipelining::DOUBLE], |pipelining| {
            Self::Settings { pipelining, ..lead }
        });
        // A key walk holding its score in fragments runs nothing but its products between two
        // fills, so its next stage lands under them: each such setting with two stages in flight.
        let score_holding = HypercubeDualContractGradSettings::listed_microkernels(hw)
            .into_iter()
            .filter(|key_gradient| key_gradient.holder() == ScoreHolder::Fragments)
            .flat_map(|key_gradient| {
                [Pipelining::DOUBLE].map(|pipelining| Self::Settings {
                    key_gradient,
                    pipelining,
                    ..lead
                })
            })
            .collect::<Vec<_>>();
        // The key walk's heads apart, on the score-holding settings with two stages in flight: a
        // launch of few cubes, each holding a whole group, leaves most of the device idle while
        // the last ones run.
        let apart = score_holding
            .iter()
            .filter(|settings| settings.pipelining == Pipelining::DOUBLE)
            .map(|settings| Self::Settings {
                key_heads: KeyHeads::Apart,
                ..*settings
            })
            .collect::<Vec<_>>();
        core::iter::once(lead)
            .chain(keys)
            .chain(rings)
            .chain(ahead)
            .chain(score_holding)
            .chain(apart)
            .collect()
    }

    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_NO_ATOMIC_ADD`](crate::kernels::ATTENTION_BACKWARD_NO_ATOMIC_ADD) on a
    /// device without `f32` atomic adds, and what any stage declines.
    fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &Self::Settings,
    ) -> Result<Self::Blueprint, Decline> {
        // The key walk first: it is what declines a device without atomic adds.
        let joint_problem = AttentionBackwardJointGradProblem::from_problem(problem);
        let keys_launch = AttentionBackwardBinder::prepare_stage(
            hw,
            &joint_problem,
            &AttentionBackwardScheduleMapper::map_hypercube_joint(
                settings.key_gradient,
                settings.pipelining,
                settings.key_heads,
            ),
        )?;
        let keys = match settings.key_heads {
            KeyHeads::Together => KeyHeadsBlueprint::Together(keys_launch),
            KeyHeads::Apart => {
                let cast_keys = AttentionBackwardBinder::prepare_stage(
                    hw,
                    &AttentionBackwardCopyCastProblem::key_gradients(problem),
                    &AttentionBackwardScheduleMapper::map_copy_cast(),
                )?;
                KeyHeadsBlueprint::Apart {
                    sums: keys_launch,
                    cast: cast_keys,
                }
            }
        };
        let delta = AttentionBackwardBinder::prepare_stage(
            hw,
            &AttentionBackwardDeltaProblem::from_problem(problem),
            &AttentionBackwardScheduleMapper::map_delta(settings.delta),
        )?;
        let cast_queries = AttentionBackwardBinder::prepare_stage(
            hw,
            &AttentionBackwardCopyCastProblem::query_gradient(problem),
            &AttentionBackwardScheduleMapper::map_copy_cast(),
        )?;
        Ok(HypercubeAttentionBackwardBlueprint {
            delta,
            keys,
            cast_queries,
        })
    }

    fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        blueprint: Self::Blueprint,
    ) -> Result<(), Decline> {
        let query_sum = QueryGradientSum::zeros(tensors);
        AttentionBackwardBinder::bind_and_launch_delta(tensors, &blueprint.delta)?;
        match &blueprint.keys {
            KeyHeadsBlueprint::Together(walk) => {
                AttentionBackwardBinder::bind_and_launch_joint_grad(
                    tensors, walk, None, &query_sum,
                )?;
            }
            KeyHeadsBlueprint::Apart { sums: walk, cast } => {
                let sums = KeyGradientSums::zeros(tensors);
                AttentionBackwardBinder::bind_and_launch_joint_grad(
                    tensors,
                    walk,
                    Some(&sums),
                    &query_sum,
                )?;
                AttentionBackwardBinder::bind_and_launch_cast_keys(tensors, cast, &sums)?;
            }
        }
        AttentionBackwardBinder::bind_and_launch_cast_query(
            tensors,
            &blueprint.cast_queries,
            &query_sum,
        )?;
        Ok(())
    }

    fn estimates(
        _problem: &AttentionBackwardProblem,
        blueprint: &Self::Blueprint,
    ) -> Vec<KernelEstimate> {
        let delta = AttentionBackwardBinder::estimate_stage(&blueprint.delta);
        let cast_queries = AttentionBackwardBinder::estimate_stage(&blueprint.cast_queries);
        match &blueprint.keys {
            KeyHeadsBlueprint::Together(walk) => vec![
                delta,
                AttentionBackwardBinder::estimate_stage(walk),
                cast_queries,
            ],
            KeyHeadsBlueprint::Apart { sums: walk, cast } => vec![
                delta,
                AttentionBackwardBinder::estimate_stage(walk),
                AttentionBackwardBinder::estimate_stage(cast),
                cast_queries,
            ],
        }
    }
}
