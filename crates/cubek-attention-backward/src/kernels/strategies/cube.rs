//! [`CubeStagedAttentionBackward`]: the cube staged walk owned by the queries, then the one owned
//! by the keys, and a cast of the keys' sums where the key walk's heads are apart.

use crate::kernels::{
    AttentionBackwardLaunch, AttentionBackwardProblem, AttentionBackwardTensors,
    CastKeyGradientRoutine, CubeStagedKeyGradientRoutine, CubeStagedKeyGradientSumRoutine,
    CubeStagedKeyWalkBlueprint, CubeStagedKeyWalkSettings, CubeStagedQueryGradientBlueprint,
    CubeStagedQueryGradientRoutine, CubeStagedQueryGradientRoutineSettings, KeyGradientSums,
    KeyHeads, KeyHeadsBlueprint, fragments_ahead,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::attention::plane::ScoreHolder;
use cubek_microkernel::attention_backward::key_gradient::cube::{
    CubeKeyGradientMicrokernel, CubeKeyGradientMicrokernelSettings,
};
use cubek_microkernel::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernelSettings;
use cubek_microkernel::attention_backward::query_gradient::cube::{
    CubeQueryGradientMicrokernel, CubeQueryGradientMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};

/// The backward pass on the cube staged routines: [`CubeStagedQueryGradientRoutine`], then
/// [`CubeStagedKeyGradientRoutine`] with the heads of a group together, or
/// [`CubeStagedKeyGradientSumRoutine`] and [`CastKeyGradientRoutine`] with them apart. Both walks
/// hold their stages on the same ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedAttentionBackward;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionBackwardSettings {
    pub query_gradient: CubeQueryGradientMicrokernelSettings,
    pub key_gradient: CubeKeyGradientMicrokernelSettings,
    /// How a cube holds its stages.
    pub pipelining: Pipelining,
    /// How the key walk's cubes take the heads of a group.
    pub key_heads: KeyHeads,
}

impl CubeStagedAttentionBackwardSettings {
    pub const DEFAULT: Self = Self {
        query_gradient: CubeQueryGradientMicrokernelSettings::DEFAULT,
        key_gradient: CubeKeyGradientMicrokernelSettings::DEFAULT,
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

/// What [`CubeStagedAttentionBackward`] launches, in order: two routines with the key walk's
/// heads together, three with them apart.
#[derive(Debug, Clone)]
pub struct CubeStagedAttentionBackwardBlueprint {
    pub queries: CubeStagedQueryGradientBlueprint,
    pub keys: KeyHeadsBlueprint<CubeStagedKeyWalkBlueprint>,
}

impl AttentionBackwardLaunch for CubeStagedAttentionBackward {
    type Settings = CubeStagedAttentionBackwardSettings;
    type Blueprint = CubeStagedAttentionBackwardBlueprint;

    /// Each walk's microkernel's settings, the other's and the ring at their default, then two
    /// stages in flight, then each key walk holding its score with two stages in
    /// flight, then both walks holding theirs on the narrow key walks, then those with the key walk's heads apart.
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings> {
        let lead = CubeStagedAttentionBackwardSettings::DEFAULT;
        let queries = CubeQueryGradientMicrokernel::settings(hw)
            .into_iter()
            .skip(1)
            .map(|query_gradient| Self::Settings {
                query_gradient,
                ..lead
            });
        let keys = CubeKeyGradientMicrokernel::settings(hw)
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
        // fills, so its next stage lands under them: each such setting with two stages in
        // flight.
        let score_holding = CubeKeyGradientMicrokernel::settings(hw)
            .into_iter()
            .filter(|key_gradient| key_gradient.holder() == ScoreHolder::Fragments)
            .map(|key_gradient| Self::Settings {
                key_gradient,
                pipelining: Pipelining::DOUBLE,
                ..lead
            });
        // Both walks holding their scores in fragments, with two stages in flight: every
        // query walk holding it with each narrow key walk holding it, one key fragment a plane on two or four
        // planes. Wider key walks and a ring of one stage never won once the stages were swizzled,
        // so they are left to the lists above.
        let queries_holding: Vec<_> = CubeQueryGradientMicrokernel::settings(hw)
            .into_iter()
            .filter(|query_gradient| query_gradient.holder() == ScoreHolder::Fragments)
            .collect();
        let narrow_keys = [(2, 2), (2, 4), (4, 2), (4, 4), (8, 4)].map(|(queries, planes)| {
            CubeKeyGradientMicrokernelSettings {
                plane: PlaneKeyGradientMicrokernelSettings::fragments(1, queries)
                    .score_in_fragments(),
                planes_along_keys: NonZeroUsize::new(planes).unwrap(),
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
        let apart = match has_atomic_add {
            true => both
                .iter()
                .map(|settings| Self::Settings {
                    key_heads: KeyHeads::Apart,
                    ..*settings
                })
                .collect::<Vec<_>>(),
            false => Vec::new(),
        };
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
        let queries = CubeStagedQueryGradientRoutine.prepare(
            hw,
            problem,
            &CubeStagedQueryGradientRoutineSettings {
                microkernel: settings.query_gradient,
                pipelining: settings.pipelining,
            },
        )?;
        let keys = CubeStagedKeyWalkSettings {
            microkernel: settings.key_gradient,
            pipelining: settings.pipelining,
        };
        let keys = match settings.key_heads {
            KeyHeads::Together => KeyHeadsBlueprint::Together(
                CubeStagedKeyGradientRoutine.prepare(hw, problem, &keys)?,
            ),
            KeyHeads::Apart => KeyHeadsBlueprint::apart(
                CubeStagedKeyGradientSumRoutine.prepare(hw, problem, &keys)?,
            ),
        };
        Ok(CubeStagedAttentionBackwardBlueprint { queries, keys })
    }

    fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        blueprint: Self::Blueprint,
    ) -> Result<(), Decline> {
        CubeStagedQueryGradientRoutine.dispatch(tensors, &blueprint.queries)?;
        match &blueprint.keys {
            KeyHeadsBlueprint::Together(walk) => {
                CubeStagedKeyGradientRoutine.dispatch(tensors, walk)?
            }
            KeyHeadsBlueprint::Apart { sums: walk, cast } => {
                let sums = KeyGradientSums::zeros(tensors);
                CubeStagedKeyGradientSumRoutine.dispatch(tensors, walk, &sums)?;
                CastKeyGradientRoutine.dispatch(tensors, cast, &sums)?;
            }
        }
        Ok(())
    }

    fn estimates(
        problem: &AttentionBackwardProblem,
        blueprint: &Self::Blueprint,
    ) -> Vec<KernelEstimate> {
        let queries = CubeStagedQueryGradientRoutine.estimate(problem, &blueprint.queries);
        match &blueprint.keys {
            KeyHeadsBlueprint::Together(walk) => vec![
                queries,
                CubeStagedKeyGradientRoutine.estimate(problem, walk),
            ],
            KeyHeadsBlueprint::Apart { sums: walk, cast } => vec![
                queries,
                CubeStagedKeyGradientSumRoutine.estimate(problem, walk),
                CastKeyGradientRoutine.estimate(problem, cast),
            ],
        }
    }
}
