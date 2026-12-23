//! One attention kernel at one setting, as a caller that measures the kernels races it
//! ([`AttentionCandidate`]).

use crate::kernels::{
    AttentionEstimate, AttentionExecutor, AttentionKernel, AttentionKey, AttentionLaunchPreparer,
    AttentionPrepared, AttentionRace, AttentionRoutineSettings, AttentionTensors,
    AttentionWorkspaceBytes,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use std::sync::Arc;

/// One attention kernel at one setting, prepared for the device it was listed for: what a caller
/// that measures the kernels races, keyed by [`AttentionKey`], each problem prepared once by every
/// clone.
///
/// # Assumptions
///
/// The device it was listed for is the tensors' device.
///
/// # Guarantees
///
/// - [`admit`](Self::admit), [`prepare`](Self::prepare) and [`estimate`](Self::estimate) read
///   nothing off the device, and answer the same for the same key.
/// - [`launch`](Self::launch) allocates nothing, and launched again on the same tensors writes the
///   same output and leaves the workspace's counters at zero.
/// - A launch whose workspace is absent or too small declines it as unsupported while preparing,
///   before anything is launched.
/// - [`prepare`](Self::prepare), [`estimate`](Self::estimate) and
///   [`workspace_bytes`](Self::workspace_bytes) answer `None` where the kernel does not serve the
///   problem, and a broken preparation as an error: a caller racing candidates skips the first and
///   reports the second.
#[derive(Debug, Clone)]
pub struct AttentionCandidate {
    hw: Hardware,
    settings: AttentionRoutineSettings,
    preparer: Arc<AttentionLaunchPreparer>,
}

impl AttentionCandidate {
    /// Every kernel at every setting it lists on `hw`, each kernel's lead first.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        AttentionExecutor::candidates(hw, &AttentionKernel::ALL)
    }

    /// The kernels `race` measures at every setting each lists on `hw`, each kernel's lead first.
    pub fn list_for(hw: &Hardware, race: AttentionRace) -> Vec<Self> {
        AttentionExecutor::candidates(hw, race.kernels())
    }

    /// The setting this candidate launches its kernel at, which names it.
    pub fn settings(&self) -> &AttentionRoutineSettings {
        &self.settings
    }

    /// The launches this candidate prepares for the problem `key` describes, or the first reason
    /// it refuses the key.
    ///
    /// # Errors
    ///
    /// Why the key describes no problem, else why the launches do not serve it, a
    /// [`Decline::Broken`] met while preparing included.
    pub fn admit(&self, key: &AttentionKey) -> Result<AttentionPrepared, Decline> {
        AttentionExecutor::admit_keyed(&self.hw, &self.settings, &self.preparer, key)
            .map(|(_, prepared)| prepared)
    }

    /// The launches this candidate prepares for the problem `key` describes: `None` where they do
    /// not serve it.
    ///
    /// # Errors
    ///
    /// A [`Decline::Broken`] met while preparing.
    pub fn prepare(&self, key: &AttentionKey) -> Result<Option<AttentionPrepared>, Decline> {
        AttentionExecutor::served(self.admit(key))
    }

    /// What the launches this candidate prepares for the problem `key` describes are estimated to
    /// cost: `None` where they do not serve it.
    ///
    /// # Errors
    ///
    /// A [`Decline::Broken`] met while preparing.
    pub fn estimate(&self, key: &AttentionKey) -> Result<Option<AttentionEstimate>, Decline> {
        let admitted =
            AttentionExecutor::admit_keyed(&self.hw, &self.settings, &self.preparer, key);
        Ok(AttentionExecutor::served(admitted)?
            .map(|(problem, prepared)| AttentionExecutor::estimated(&problem, &prepared)))
    }

    /// The workspace this candidate's launches keep on `tensors`, as prepared on a workspace of
    /// any size: what a caller racing candidates covers. `None` where they do not serve them.
    ///
    /// # Errors
    ///
    /// A [`Decline::Broken`] met while preparing.
    pub fn workspace_bytes(
        &self,
        tensors: &AttentionTensors,
    ) -> Result<Option<AttentionWorkspaceBytes>, Decline> {
        AttentionExecutor::candidate_workspace_bytes(
            &self.hw,
            &self.settings,
            &self.preparer,
            tensors,
        )
    }

    /// The attention `tensors` state, written into their output by this candidate's launches.
    ///
    /// # Errors
    ///
    /// Why the launches do not serve the tensors, or a [`Decline::Broken`] met launching them.
    pub fn launch(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        AttentionExecutor::launch_candidate(&self.hw, &self.settings, &self.preparer, tensors)
    }
}

impl AttentionCandidate {
    /// `settings` listed for `hw`, preparing nothing yet.
    pub(crate) fn new(hw: &Hardware, settings: AttentionRoutineSettings) -> Self {
        Self {
            hw: hw.clone(),
            settings,
            preparer: Arc::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{offering, qwen_key};
    use crate::kernels::{
        ATTENTION_GROUP_UNEVEN, AttentionKeyElements, AttentionRoutineProblem, AttentionVisibility,
        CubeStagedAttentionRoutine, CubeStagedAttentionRoutineSettings, QueryDimension,
        QueryLayout, QueryPlacement, ScoreScale,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::attention::cube::CubeStagedAttentionMicrokernel;
    use cubek_std::devices::{self, DescribedCard};
    use cubek_std::microkernel::Microkernel;
    use cubek_std::routine::{EstimatedProblem, Routine};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A causal `f16` prompt of `seq` positions, `heads` query heads over `kv_heads` key heads of
    /// dim 128, one batch, with a workspace.
    fn key(heads: usize, kv_heads: usize, seq: usize) -> AttentionKey {
        let visibility = AttentionVisibility::Causal {
            queries: QueryPlacement::Last,
        };
        let biased = false;
        AttentionKey::new(
            AttentionKeyElements::one(F16),
            heads,
            kv_heads,
            128,
            128,
            seq,
            seq,
            1,
            visibility,
            ScoreScale::Standard,
            None,
            false,
            biased,
            QueryLayout::Dense {
                dimension: QueryDimension::new(seq, visibility),
            },
            true,
        )
    }

    /// The decode step of [`key`]'s attention: one query over `keys`, with a workspace.
    fn decode(keys: usize) -> AttentionKey {
        AttentionKey {
            has_workspace: true,
            ..qwen_key(1, keys)
        }
    }

    #[test]
    fn a_candidate_per_setting_the_lead_first() {
        let hw = devices::m2_pro();
        let listed: Vec<_> = AttentionCandidate::list(&hw)
            .into_iter()
            .filter_map(|candidate| match *candidate.settings() {
                AttentionRoutineSettings::CubeStaged(settings) => Some(settings),
                _ => None,
            })
            .collect();

        assert_eq!(listed, CubeStagedAttentionRoutine::settings(&hw));
    }

    /// A key whose query heads do not split over its key heads is declined by every candidate,
    /// which prepares no launch for it.
    #[test]
    fn an_uneven_group_prepares_no_launch() {
        let uneven = key(6, 4, 2048);
        for candidate in AttentionCandidate::list(&devices::m2_pro()) {
            let settings = candidate.settings();
            assert_eq!(candidate.prepare(&uneven), Ok(None), "{settings}");
        }
    }

    /// A partial shuffle's estimate holds its merge, which reads the slots once, and its partial
    /// launch reads one stream fewer than the shuffle that merges on the last arrival.
    #[test]
    fn a_split_estimate_counts_its_merge_apart() {
        let hw = offering(devices::h100(), 16);
        let lead = |kernel| AttentionExecutor::candidates(&hw, &[kernel]).swap_remove(0);
        let (partial, arrival) = (
            lead(AttentionKernel::HypercubeShufflePartial),
            lead(AttentionKernel::HypercubeLastArrivalShuffle),
        );

        let split = partial
            .estimate(&decode(512))
            .expect("nothing should be broken")
            .expect("the h100 should serve the shuffle partial");
        let merged = arrival
            .estimate(&decode(512))
            .expect("nothing should be broken")
            .expect("the h100 should serve the last-arrival shuffle");

        let reads = |estimate: &AttentionEstimate| {
            let staging = estimate.attention.staging.as_ref();
            staging.expect("a staged launch").reads.len()
        };
        assert_eq!(reads(&merged), reads(&split) + 1);
        assert!(merged.merge.is_none());
        let merge = split.merge.expect("a partial launch should be merged");
        assert_eq!(merge.staging.expect("a staged merge").reads.len(), 1);
    }

    /// A partial shuffle serves no device lacking its plane shuffle: listed for another device, its
    /// estimate is none.
    #[test]
    fn a_split_estimate_is_none_where_it_does_not_serve() {
        let h100 = offering(devices::h100(), 16);
        let lead =
            AttentionExecutor::candidates(&h100, &[AttentionKernel::HypercubeShufflePartial])
                .swap_remove(0);
        let unlisted = AttentionCandidate::new(&devices::wgpu_no_subgroups(), *lead.settings());

        let estimate = unlisted.estimate(&decode(512));

        assert_eq!(estimate.map(|estimate| estimate.is_none()), Ok(true));
    }

    /// A preparation its launches decline as unsupported, a partial launch on no workspace, is no
    /// candidate for the key, and the race goes on.
    #[test]
    fn an_unsupported_preparation_is_none() {
        let hw = offering(devices::h100(), 16);
        let partial =
            AttentionExecutor::candidates(&hw, &[AttentionKernel::HypercubeShufflePartial])
                .swap_remove(0);

        let prepared = partial.prepare(&qwen_key(1, 512));

        assert_eq!(prepared, Ok(None));
    }

    /// Every candidate's estimate on a prompt and on a decode step: each owner down the walk set
    /// its own part, and the cubes perform at least what the problem asks.
    #[test]
    fn every_estimate_performs_its_problem_whole() {
        let hw = offering(devices::m2_pro(), 8);
        for candidate in AttentionCandidate::list(&hw) {
            for key in [key(32, 8, 512), decode(4096)] {
                let settings = candidate.settings();
                let Some(estimate) = candidate.estimate(&key).expect("nothing should be broken")
                else {
                    continue;
                };
                let attention = estimate.attention;
                assert!(attention.work.is_some(), "{settings}: no work");
                let staging = attention
                    .staging
                    .unwrap_or_else(|| panic!("{settings}: no staging"));
                assert!(
                    staging.stages > 0 && !staging.reads.is_empty(),
                    "{settings}"
                );
                let performed = staging.operations * attention.cubes.expect("a static grid") as f64;
                let problem = AttentionRoutineProblem::try_from(&key).expect("an even group");
                let useful = problem.demand().compute_ops as f64;
                assert!(performed >= useful, "{settings}: {performed} < {useful}");
            }
        }
    }

    /// Every kernel listed estimates a prompt or a decode step.
    #[test]
    fn every_listed_kernel_estimates_a_prompt_or_a_decode_step() {
        let hw = offering(devices::m2_pro(), 8);
        let keys = [key(32, 8, 512), decode(4096)];
        let candidates = AttentionCandidate::list(&hw);
        let estimates = |candidate: &AttentionCandidate| {
            keys.iter().any(|key| {
                let estimate = candidate.estimate(key).expect("nothing should be broken");
                estimate.is_some()
            })
        };
        let estimated: std::collections::HashSet<_> = candidates
            .iter()
            .filter(|candidate| estimates(candidate))
            .map(|candidate| candidate.settings().kernel())
            .collect();
        for candidate in &candidates {
            let kernel = candidate.settings().kernel();
            assert!(
                estimated.contains(&kernel),
                "{kernel} estimates neither key"
            );
        }
    }

    #[test]
    fn admit_names_an_uneven_group() {
        let uneven = key(6, 4, 2048);
        let candidates = AttentionCandidate::list(&devices::m2_pro());
        assert!(!candidates.is_empty());
        for candidate in candidates {
            assert_eq!(candidate.admit(&uneven), Err(ATTENTION_GROUP_UNEVEN));
        }
    }

    #[test]
    fn admit_names_the_tile_instruction_a_card_lacks() {
        let settings = CubeStagedAttentionRoutineSettings::DEFAULT;
        let bare = devices::without_matrix_instructions(devices::h100());
        let staged = |hw: &Hardware| AttentionCandidate::new(hw, settings.into());

        let admitted = staged(&offering(devices::h100(), 16)).admit(&qwen_key(1, 2048));
        let refused = staged(&bare).admit(&qwen_key(1, 2048));

        assert!(admitted.is_ok(), "{admitted:?}");
        let unserved = Decline::DeviceLacks {
            why: CubeStagedAttentionMicrokernel::decline(&settings.microkernel),
        };
        assert_eq!(refused, Err(unserved));
    }

    /// Preparing a key twice prepares the same launches.
    #[test]
    fn preparing_twice_prepares_the_same_launch() {
        let hw = offering(devices::m2_pro(), 8);
        let key = key(32, 8, 512);
        for candidate in AttentionCandidate::list(&hw) {
            let fresh = AttentionCandidate::new(&hw, *candidate.settings());

            assert_eq!(
                candidate.prepare(&key),
                fresh.prepare(&key),
                "{}",
                candidate.settings()
            );
        }
    }

    /// Every case a candidate takes on a described card says how it computes.
    #[test]
    fn every_accepted_candidate_on_a_described_card_says_its_instruction() {
        let keys = [qwen_key(1, 2048), qwen_key(256, 256)];
        for card in DescribedCard::ALL {
            for candidate in AttentionCandidate::list(&card.to_hardware()) {
                for key in &keys {
                    let accepted = candidate.admit(key).is_ok();
                    let estimate = candidate.estimate(key).expect("nothing breaks");
                    let says = estimate.is_some_and(|estimate| estimate.attention.work.is_some());
                    assert_eq!(says, accepted, "{card:?} {key:?}");
                }
            }
        }
    }
}
