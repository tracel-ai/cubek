//! What runs an attention under a strategy, and prepares, estimates and launches its candidates
//! ([`AttentionExecutor`]).

use crate::kernels::{
    ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_SHORT, AttentionBinder, AttentionBlueprint,
    AttentionCacheLayout, AttentionCandidate, AttentionEstimate, AttentionKernel, AttentionKey,
    AttentionLaunchPreparer, AttentionPrepared, AttentionPreparedBlueprint, AttentionRace,
    AttentionRoutine, AttentionRoutineProblem, AttentionRoutineSettings, AttentionTensors,
    AttentionWorkspaceArgs, AttentionWorkspaceBytes, AttentionWorkspaceSlots,
    CubeShuffleAttentionRoutine, CubeStagedAttentionRoutine,
    HypercubeFragmentPartialAttentionRoutine, HypercubeLastArrivalShuffleAttentionRoutine,
    HypercubeShufflePartialAttentionRoutine, HypercubeStreamFragmentAttentionRoutine,
    PartialAttentionRoutine, PlaneSplitKeysMergeRoutine, PreparedQueryRead, PreparedSplitKeys,
    UnitAttentionRoutine,
};
use crate::strategy::AttentionStrategy;
use core::fmt::{Display, Formatter};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{EstimatedProblem, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};

/// A strategy naming a kernel that reads no packed cache, over a packed cache.
pub const PACKED_PIN_UNREAD: Decline = Decline::Unserved {
    why: "of the attention kernels, only the hypercube last-arrival shuffle, the hypercube \
          shuffle partial and the cube staged read a packed cache",
};

/// What a strategy tries for a call: a kernel at its lead, or a kernel at one setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionStep {
    Lead(AttentionKernel),
    Launch(AttentionRoutineSettings),
}

/// The step as the record of every strategy writes it: `name@lead`, or the settings.
impl Display for AttentionStep {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Lead(kernel) => write!(f, "{kernel}@lead"),
            Self::Launch(settings) => write!(f, "{settings}"),
        }
    }
}

/// What the cache a call reads is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheKind {
    Float,
    Packed,
}

impl CacheKind {
    /// The cache `problem` reads.
    pub fn of(problem: &AttentionRoutineProblem) -> Self {
        match problem.cache {
            AttentionCacheLayout::Packed(_) => Self::Packed,
            AttentionCacheLayout::Sequences | AttentionCacheLayout::Pages { .. } => Self::Float,
        }
    }

    /// The kernels that read this cache as it lies.
    pub fn readers(self) -> &'static [AttentionKernel] {
        match self {
            Self::Float => &AttentionKernel::ALL,
            Self::Packed => &AttentionKernel::PACKED_READERS,
        }
    }
}

/// Runs an attention under a strategy, and prepares, estimates and launches its candidates: every
/// decision of [`Attention`](crate::Attention), [`AttentionCandidate`] and [`AttentionPrepared`].
///
/// # Guarantees
///
/// - Preparing reads nothing off the device and allocates nothing on it.
/// - A launch allocates nothing, and launches nothing after a [`Decline::Broken`].
pub struct AttentionExecutor;

impl AttentionExecutor {
    /// The steps `strategy` tries, in order, for a call racing as `race` over a cache of `cache`.
    ///
    /// # Errors
    ///
    /// [`PACKED_PIN_UNREAD`] where `strategy` names a kernel that does not read `cache`.
    pub fn steps(
        strategy: &AttentionStrategy,
        race: AttentionRace,
        cache: CacheKind,
    ) -> Result<Vec<AttentionStep>, Decline> {
        let readers = cache.readers();
        match strategy {
            AttentionStrategy::Heuristic => Ok(core::iter::successors(
                Some(race.lead()),
                |kernel: &AttentionKernel| kernel.instead_by_rule(),
            )
            .filter(|kernel| readers.contains(kernel))
            .map(AttentionStep::Lead)
            .collect()),
            AttentionStrategy::Specific(kernel) => {
                Self::pinned(readers, *kernel, AttentionStep::Lead(*kernel))
            }
            AttentionStrategy::Configured(settings) => {
                Self::pinned(readers, settings.kernel(), AttentionStep::Launch(*settings))
            }
        }
    }

    /// The attention `tensors` state, under `strategy`: the first step that serves.
    ///
    /// # Errors
    ///
    /// The first [`Decline::Broken`], else the last step's decline, or the steps' own.
    pub fn execute(
        strategy: &AttentionStrategy,
        tensors: &AttentionTensors,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(tensors.client());
        let problem = tensors.problem();
        let steps = Self::steps(
            strategy,
            AttentionRace::from_problem(problem),
            CacheKind::of(problem),
        )?;
        first_served(
            steps.iter().map(|step| {
                Self::prepare_step(&hw, *step, problem)
                    .and_then(|prepared| prepared.launch(tensors))
            }),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// The workspace covering every step `strategy` can run on `tensors`, each prepared as on a
    /// workspace of any size: zero where none keeps anything there, or none prepares.
    pub fn workspace_bytes(
        strategy: &AttentionStrategy,
        tensors: &AttentionTensors,
    ) -> AttentionWorkspaceBytes {
        let hw = Hardware::from_client(tensors.client());
        let problem = AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
            ..tensors.problem().clone()
        };
        let steps = Self::steps(
            strategy,
            AttentionRace::from_problem(&problem),
            CacheKind::of(&problem),
        )
        .unwrap_or_default();
        steps
            .into_iter()
            .filter_map(|step| Self::prepare_step(&hw, step, &problem).ok())
            .map(|prepared| Self::required(&problem, &prepared))
            .fold(
                AttentionWorkspaceBytes::ZERO,
                AttentionWorkspaceBytes::covering,
            )
    }

    /// A candidate for every setting each of `kernels` lists on `hw`, each kernel's lead first.
    pub fn candidates(hw: &Hardware, kernels: &[AttentionKernel]) -> Vec<AttentionCandidate> {
        kernels
            .iter()
            .flat_map(|kernel| Self::settings(hw, *kernel))
            .map(|settings| AttentionCandidate::new(hw, settings))
            .collect()
    }

    /// The settings `kernel` lists on `hw`, its lead first.
    pub fn settings(hw: &Hardware, kernel: AttentionKernel) -> Vec<AttentionRoutineSettings> {
        match kernel {
            AttentionKernel::Unit => Self::listed::<UnitAttentionRoutine>(hw, Into::into),
            AttentionKernel::CubeStaged => {
                Self::listed::<CubeStagedAttentionRoutine>(hw, Into::into)
            }
            AttentionKernel::CubeShuffle => {
                Self::listed::<CubeShuffleAttentionRoutine>(hw, Into::into)
            }
            AttentionKernel::HypercubeLastArrivalShuffle => {
                Self::listed::<HypercubeLastArrivalShuffleAttentionRoutine>(
                    hw,
                    AttentionRoutineSettings::HypercubeLastArrivalShuffle,
                )
            }
            AttentionKernel::HypercubeShufflePartial => {
                Self::listed::<HypercubeShufflePartialAttentionRoutine>(
                    hw,
                    AttentionRoutineSettings::HypercubeShufflePartial,
                )
            }
            AttentionKernel::HypercubeFragmentPartial => {
                Self::listed::<HypercubeFragmentPartialAttentionRoutine>(hw, Into::into)
            }
            AttentionKernel::HypercubeStreamFragment => {
                Self::listed::<HypercubeStreamFragmentAttentionRoutine>(hw, Into::into)
            }
        }
    }

    /// The launches `settings` prepare for `problem` on `hw`: the kernel, the merge after a
    /// partial one, and how the query is read.
    ///
    /// # Errors
    ///
    /// Why a launch cannot run `problem` there, [`ATTENTION_WORKSPACE_ABSENT`] and
    /// [`ATTENTION_WORKSPACE_SHORT`] included.
    pub fn prepare(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        problem: &AttentionRoutineProblem,
    ) -> Result<AttentionPrepared, Decline> {
        match settings {
            AttentionRoutineSettings::Unit(settings) => {
                Self::prepare_one::<UnitAttentionRoutine, _, _>(hw, problem, settings, |launch| {
                    AttentionPreparedBlueprint::Unit(Box::new(launch))
                })
            }
            AttentionRoutineSettings::CubeStaged(settings) => {
                Self::prepare_one::<CubeStagedAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |launch| AttentionPreparedBlueprint::CubeStaged(Box::new(launch)),
                )
            }
            AttentionRoutineSettings::CubeShuffle(settings) => {
                Self::prepare_one::<CubeShuffleAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |launch| AttentionPreparedBlueprint::CubeShuffle(Box::new(launch)),
                )
            }
            AttentionRoutineSettings::HypercubeLastArrivalShuffle(settings) => {
                Self::prepare_one::<HypercubeLastArrivalShuffleAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |launch| {
                        AttentionPreparedBlueprint::HypercubeLastArrivalShuffle(Box::new(launch))
                    },
                )
            }
            AttentionRoutineSettings::HypercubeShufflePartial(settings) => {
                Self::prepare_split::<HypercubeShufflePartialAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |split| AttentionPreparedBlueprint::HypercubeShufflePartial(Box::new(split)),
                )
            }
            AttentionRoutineSettings::HypercubeFragmentPartial(settings) => {
                Self::prepare_split::<HypercubeFragmentPartialAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |split| AttentionPreparedBlueprint::HypercubeFragmentPartial(Box::new(split)),
                )
            }
            AttentionRoutineSettings::HypercubeStreamFragment(settings) => {
                Self::prepare_one::<HypercubeStreamFragmentAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    |launch| AttentionPreparedBlueprint::HypercubeStreamFragment(Box::new(launch)),
                )
            }
        }
    }

    /// The launches `kernel` prepares for `problem` on `hw` at the first setting it lists that
    /// serves: its lead.
    ///
    /// # Errors
    ///
    /// The first [`Decline::Broken`], else the last setting's decline, or
    /// [`ROUTINE_LISTS_NO_SETTING`].
    pub fn lead(
        hw: &Hardware,
        kernel: AttentionKernel,
        problem: &AttentionRoutineProblem,
    ) -> Result<AttentionPrepared, Decline> {
        first_served(
            Self::settings(hw, kernel)
                .iter()
                .map(|settings| Self::prepare(hw, settings, problem)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// What the launches `settings` prepare for the problem `key` describes are estimated to
    /// cost, `None` where they do not serve it.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a preparation.
    pub fn estimate(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        preparer: &AttentionLaunchPreparer,
        key: &AttentionKey,
    ) -> Result<Option<AttentionEstimate>, Decline> {
        let Ok(problem) = AttentionRoutineProblem::try_from(key) else {
            return Ok(None);
        };
        let prepared = Self::served(preparer.prepare(hw, settings, &problem))?;
        Ok(prepared.map(|prepared| Self::estimated(&problem, &prepared)))
    }

    /// The workspace the launches `settings` prepare for `tensors` keep, prepared as on a
    /// workspace of any size, `None` where they do not serve them.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a preparation.
    pub fn candidate_workspace_bytes(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        preparer: &AttentionLaunchPreparer,
        tensors: &AttentionTensors,
    ) -> Result<Option<AttentionWorkspaceBytes>, Decline> {
        let problem = AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
            ..tensors.problem().clone()
        };
        let prepared = Self::served(preparer.prepare(hw, settings, &problem))?;
        Ok(prepared.map(|prepared| Self::required(&problem, &prepared)))
    }

    /// The attention `tensors` state, written by the launches `settings` prepare.
    ///
    /// # Errors
    ///
    /// Why the launches do not serve `tensors`, or the [`Decline::Broken`] of a launch.
    pub fn launch_candidate(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        preparer: &AttentionLaunchPreparer,
        tensors: &AttentionTensors,
    ) -> Result<(), Decline> {
        preparer
            .prepare(hw, settings, tensors.problem())
            .and_then(|prepared| prepared.launch(tensors))
    }

    /// The launches `blueprint` holds on `tensors`: the query converted where `query` says, then
    /// the kernel, and the merge after a partial one, each keeping in the workspace what `slots`
    /// state.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a launch, which launches nothing after it.
    pub fn launch(
        query: PreparedQueryRead,
        slots: AttentionWorkspaceSlots,
        blueprint: &AttentionPreparedBlueprint,
        tensors: &AttentionTensors,
    ) -> Result<(), Decline> {
        let binder = AttentionBinder::new(tensors);
        let args = binder.workspace_args(slots, query)?;
        binder.convert_query(&args);
        match blueprint {
            AttentionPreparedBlueprint::Unit(launch) => {
                Self::dispatch_one::<UnitAttentionRoutine, _, _>(tensors, &args, launch)
            }
            AttentionPreparedBlueprint::CubeStaged(launch) => {
                Self::dispatch_one::<CubeStagedAttentionRoutine, _, _>(tensors, &args, launch)
            }
            AttentionPreparedBlueprint::CubeShuffle(launch) => {
                Self::dispatch_one::<CubeShuffleAttentionRoutine, _, _>(tensors, &args, launch)
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalShuffle(launch) => {
                Self::dispatch_one::<HypercubeLastArrivalShuffleAttentionRoutine, _, _>(
                    tensors, &args, launch,
                )
            }
            AttentionPreparedBlueprint::HypercubeShufflePartial(split) => {
                Self::dispatch_split::<HypercubeShufflePartialAttentionRoutine, _, _>(
                    tensors, &args, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeFragmentPartial(split) => {
                Self::dispatch_split::<HypercubeFragmentPartialAttentionRoutine, _, _>(
                    tensors, &args, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeStreamFragment(launch) => {
                Self::dispatch_one::<HypercubeStreamFragmentAttentionRoutine, _, _>(
                    tensors, &args, launch,
                )
            }
        }
    }

    /// What the launches `prepared` holds for `problem` are estimated to cost.
    pub fn estimated(
        problem: &AttentionRoutineProblem,
        prepared: &AttentionPrepared,
    ) -> AttentionEstimate {
        match prepared.blueprint() {
            AttentionPreparedBlueprint::Unit(launch) => {
                Self::estimate_one::<UnitAttentionRoutine>(problem, launch)
            }
            AttentionPreparedBlueprint::CubeStaged(launch) => {
                Self::estimate_one::<CubeStagedAttentionRoutine>(problem, launch)
            }
            AttentionPreparedBlueprint::CubeShuffle(launch) => {
                Self::estimate_one::<CubeShuffleAttentionRoutine>(problem, launch)
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalShuffle(launch) => {
                Self::estimate_one::<HypercubeLastArrivalShuffleAttentionRoutine>(problem, launch)
            }
            AttentionPreparedBlueprint::HypercubeShufflePartial(split) => {
                Self::estimate_split::<HypercubeShufflePartialAttentionRoutine>(problem, split)
            }
            AttentionPreparedBlueprint::HypercubeFragmentPartial(split) => {
                Self::estimate_split::<HypercubeFragmentPartialAttentionRoutine>(problem, split)
            }
            AttentionPreparedBlueprint::HypercubeStreamFragment(launch) => {
                Self::estimate_one::<HypercubeStreamFragmentAttentionRoutine>(problem, launch)
            }
        }
    }
}

impl AttentionExecutor {
    /// `step` alone where `kernel` reads the cache, whose `readers` are named.
    fn pinned(
        readers: &[AttentionKernel],
        kernel: AttentionKernel,
        step: AttentionStep,
    ) -> Result<Vec<AttentionStep>, Decline> {
        match readers.contains(&kernel) {
            true => Ok(vec![step]),
            false => Err(PACKED_PIN_UNREAD),
        }
    }

    /// The launches `step` prepares for `problem` on `hw`.
    fn prepare_step(
        hw: &Hardware,
        step: AttentionStep,
        problem: &AttentionRoutineProblem,
    ) -> Result<AttentionPrepared, Decline> {
        match step {
            AttentionStep::Lead(kernel) => Self::lead(hw, kernel, problem),
            AttentionStep::Launch(settings) => Self::prepare(hw, &settings, problem),
        }
    }

    /// The prepared launches where they serve, `None` where they decline as unsupported.
    fn served(
        prepared: Result<AttentionPrepared, Decline>,
    ) -> Result<Option<AttentionPrepared>, Decline> {
        match prepared {
            Ok(prepared) => Ok(Some(prepared)),
            Err(broken) if broken.is_broken() => Err(broken),
            Err(_) => Ok(None),
        }
    }

    /// The settings routine `R` lists on `hw`, each as `into` names it.
    fn listed<R: Routine>(
        hw: &Hardware,
        into: impl Fn(R::Settings) -> AttentionRoutineSettings,
    ) -> Vec<AttentionRoutineSettings> {
        R::settings(hw).into_iter().map(into).collect()
    }

    /// The workspace `prepared`'s launches keep for `problem`.
    fn required(
        problem: &AttentionRoutineProblem,
        prepared: &AttentionPrepared,
    ) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            query_bytes: prepared.query().bytes(problem),
            ..prepared.slots().bytes(problem)
        }
    }

    /// How a launch of `blueprint` for `problem` reads its query.
    fn query_read<M: AttentionMicrokernel, SM>(
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> PreparedQueryRead {
        let served = blueprint.microkernel.served(&problem.work_item());
        PreparedQueryRead::of(problem, served.elements.get(AttentionOperand::Query))
    }

    /// The launches reading the query as `query` says and keeping `slots`, where `problem`'s
    /// workspace holds what they keep.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_WORKSPACE_ABSENT`] and [`ATTENTION_WORKSPACE_SHORT`].
    fn kept(
        problem: &AttentionRoutineProblem,
        query: PreparedQueryRead,
        slots: AttentionWorkspaceSlots,
        blueprint: AttentionPreparedBlueprint,
    ) -> Result<AttentionPrepared, Decline> {
        let prepared = AttentionPrepared::new(query, slots, blueprint);
        let required = Self::required(problem, &prepared);
        match (required == AttentionWorkspaceBytes::ZERO, problem.workspace) {
            (true, _) => Ok(prepared),
            (false, None) => Err(ATTENTION_WORKSPACE_ABSENT),
            (false, Some(capacity)) => match capacity.fits(required) {
                true => Ok(prepared),
                false => Err(ATTENTION_WORKSPACE_SHORT),
            },
        }
    }

    /// Routine `R`'s one launch for `problem` at `settings`, held as `held` says.
    fn prepare_one<R, M, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &R::Settings,
        held: impl FnOnce((AttentionBlueprint<M, SM>, Grid)) -> AttentionPreparedBlueprint,
    ) -> Result<AttentionPrepared, Decline>
    where
        R: AttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let (blueprint, grid) = R::prepare(hw, problem, settings)?;
        let query = Self::query_read(problem, &blueprint);
        let slots = R::workspace_slots(problem, &blueprint);
        Self::kept(problem, query, slots, held((blueprint, grid)))
    }

    /// Partial routine `R`'s launch for `problem` at `settings`, then the merge of its partials,
    /// held as `held` says.
    fn prepare_split<R, M, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &R::Settings,
        held: impl FnOnce(PreparedSplitKeys<AttentionBlueprint<M, SM>>) -> AttentionPreparedBlueprint,
    ) -> Result<AttentionPrepared, Decline>
    where
        R: PartialAttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let (blueprint, grid) = R::prepare(hw, problem, settings)?;
        let merge = PlaneSplitKeysMergeRoutine.prepare(
            hw,
            problem,
            R::merge_shape(problem, &blueprint),
            R::slot_width(&blueprint),
        )?;
        let query = Self::query_read(problem, &blueprint);
        let slots = R::workspace_slots(problem, &blueprint);
        let split = PreparedSplitKeys {
            partial: (blueprint, grid),
            merge,
        };
        Self::kept(problem, query, slots, held(split))
    }

    /// Routine `R`'s launch of `launch` over `tensors`.
    fn dispatch_one<R, M, SM>(
        tensors: &AttentionTensors,
        args: &AttentionWorkspaceArgs,
        launch: &(AttentionBlueprint<M, SM>, Grid),
    ) -> Result<(), Decline>
    where
        R: AttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
        AttentionBlueprint<M, SM>: Clone,
    {
        let (blueprint, grid) = launch.clone();
        R::dispatch(tensors, args, blueprint, grid)
    }

    /// Partial routine `R`'s launch over `tensors`, then the merge of its partials.
    fn dispatch_split<R, M, SM>(
        tensors: &AttentionTensors,
        args: &AttentionWorkspaceArgs,
        split: &PreparedSplitKeys<AttentionBlueprint<M, SM>>,
    ) -> Result<(), Decline>
    where
        R: PartialAttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
        AttentionBlueprint<M, SM>: Clone,
    {
        Self::dispatch_one::<R, M, SM>(tensors, args, &split.partial)?;
        PlaneSplitKeysMergeRoutine.dispatch(tensors, args, split.merge.clone())
    }

    /// The estimate of routine `R`'s launch `launch` for `problem`, its demand the problem's.
    fn kernel_estimate<R: Routine<Problem = AttentionRoutineProblem>>(
        problem: &AttentionRoutineProblem,
        (blueprint, grid): &(R::Blueprint, Grid),
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(grid);
        R::estimate(problem, blueprint, grid, &mut estimate);
        estimate.demand = Some(problem.demand());
        estimate
    }

    /// The estimate of routine `R`'s one launch for `problem`.
    fn estimate_one<R: Routine<Problem = AttentionRoutineProblem>>(
        problem: &AttentionRoutineProblem,
        launch: &(R::Blueprint, Grid),
    ) -> AttentionEstimate {
        AttentionEstimate {
            query: None,
            attention: Self::kernel_estimate::<R>(problem, launch),
            merge: None,
        }
    }

    /// The estimate of partial routine `R`'s launch for `problem`, and the merge's after it.
    fn estimate_split<R: Routine<Problem = AttentionRoutineProblem>>(
        problem: &AttentionRoutineProblem,
        split: &PreparedSplitKeys<R::Blueprint>,
    ) -> AttentionEstimate {
        AttentionEstimate {
            query: None,
            attention: Self::kernel_estimate::<R>(problem, &split.partial),
            merge: Some(PlaneSplitKeysMergeRoutine.estimate(problem, &split.merge)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::qwen;
    use crate::kernels::{
        CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
        HypercubeFragmentPartialAttentionRoutineSettings, HypercubeShuffleAttentionRoutineSettings,
        HypercubeStreamFragmentAttentionRoutineSettings, UnitAttentionRoutineSettings,
    };
    use cubek_std::devices;

    const RACES: [(&str, AttentionRace); 2] = [
        ("one query", AttentionRace::OneQuery),
        ("many queries", AttentionRace::ManyQueries),
    ];
    const CACHES: [(&str, CacheKind); 2] =
        [("float", CacheKind::Float), ("packed", CacheKind::Packed)];

    /// One setting of every kernel: its default.
    fn defaults() -> [AttentionRoutineSettings; 7] {
        [
            UnitAttentionRoutineSettings::DEFAULT.into(),
            CubeStagedAttentionRoutineSettings::DEFAULT.into(),
            CubeShuffleAttentionRoutineSettings::DEFAULT.into(),
            AttentionRoutineSettings::HypercubeLastArrivalShuffle(
                HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            ),
            AttentionRoutineSettings::HypercubeShufflePartial(
                HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            ),
            HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT.into(),
            HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT.into(),
        ]
    }

    /// Every strategy: the heuristic, every kernel pinned, and every kernel at its default.
    fn strategies() -> Vec<AttentionStrategy> {
        let pins = AttentionKernel::ALL.map(AttentionStrategy::Specific);
        let configured = defaults().map(AttentionStrategy::Configured);
        [AttentionStrategy::Heuristic]
            .into_iter()
            .chain(pins)
            .chain(configured)
            .collect()
    }

    /// What `strategy` tries, one line: its steps, or why it refuses.
    fn line(strategy: &AttentionStrategy, race: AttentionRace, cache: CacheKind) -> String {
        let name = match strategy {
            AttentionStrategy::Heuristic => "heuristic".to_string(),
            AttentionStrategy::Specific(kernel) => format!("specific({kernel})"),
            AttentionStrategy::Configured(settings) => format!("configured({settings})"),
        };
        let steps = match AttentionExecutor::steps(strategy, race, cache) {
            Ok(steps) => steps
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            Err(decline) => format!("refused: {decline}"),
        };
        format!("{name}: {steps}\n")
    }

    /// Every strategy against every cache and race, one line each.
    fn render_all() -> String {
        let mut out = String::new();
        for (cache_name, cache) in CACHES {
            for (race_name, race) in RACES {
                out.push_str(&format!("# {cache_name} cache, {race_name}\n"));
                for strategy in strategies() {
                    out.push_str(&line(&strategy, race, cache));
                }
                out.push('\n');
            }
        }
        out
    }

    /// Every strategy's steps for every kind of call are the ones `plans.txt` records: a line that
    /// moves is a kernel that runs where it did not, or stops running where it did. Rewrite the
    /// file with `CUBEK_WRITE_PLANS=1` and review the diff.
    #[test]
    fn every_plan_is_the_one_written_down() {
        let written = render_all();
        if std::env::var_os("CUBEK_WRITE_PLANS").is_some() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/kernels/executor/plans.txt"
            );
            std::fs::write(path, &written).expect("plans.txt should be writable");
            return;
        }
        assert_eq!(
            written,
            include_str!("executor/plans.txt"),
            "a plan changed; rewrite plans.txt with CUBEK_WRITE_PLANS=1 and review the diff"
        );
    }

    /// Over a float cache, the heuristic of either race ends on the unit routine.
    #[test]
    fn every_float_heuristic_chain_ends_on_the_unit_routine() {
        for (_, race) in RACES {
            let steps =
                AttentionExecutor::steps(&AttentionStrategy::Heuristic, race, CacheKind::Float)
                    .expect("a float cache should be read by every kernel");

            assert_eq!(
                steps.last(),
                Some(&AttentionStep::Lead(AttentionKernel::Unit))
            );
        }
    }

    /// A configured setting is the one step, with nothing after it.
    #[test]
    fn a_configured_setting_runs_alone() {
        for settings in defaults() {
            let strategy = AttentionStrategy::Configured(settings);

            let steps =
                AttentionExecutor::steps(&strategy, AttentionRace::OneQuery, CacheKind::Float);

            assert_eq!(steps, Ok(vec![AttentionStep::Launch(settings)]));
        }
    }

    /// A kernel that reads no packed cache, pinned over one, declines.
    #[test]
    fn a_pin_of_a_float_kernel_over_a_packed_cache_declines() {
        let strategy = AttentionStrategy::Specific(AttentionKernel::Unit);

        let steps = AttentionExecutor::steps(&strategy, AttentionRace::OneQuery, CacheKind::Packed);

        assert_eq!(steps, Err(PACKED_PIN_UNREAD));
    }

    /// Over a packed cache, the heuristic of either race runs only the kernels that read it.
    #[test]
    fn the_packed_chain_holds_only_readers() {
        for (_, race) in RACES {
            let steps =
                AttentionExecutor::steps(&AttentionStrategy::Heuristic, race, CacheKind::Packed)
                    .expect("the heuristic should never refuse");

            assert!(!steps.is_empty(), "{race:?}");
            for step in steps {
                let AttentionStep::Lead(kernel) = step else {
                    panic!("the heuristic should run leads, not {step}");
                };
                assert!(
                    AttentionKernel::PACKED_READERS.contains(&kernel),
                    "{kernel}"
                );
            }
        }
    }

    /// The workspace a strategy covers holds what each step's launches keep, as prepared on a
    /// workspace of any size.
    #[test]
    fn the_workspace_covers_every_step() {
        let hw = crate::kernels::test_support::offering(devices::h100(), 16);
        for problem in [qwen(1, 4096), qwen(512, 512)] {
            let problem = AttentionRoutineProblem {
                workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
                ..problem
            };
            let race = AttentionRace::from_problem(&problem);
            let steps =
                AttentionExecutor::steps(&AttentionStrategy::Heuristic, race, CacheKind::Float)
                    .expect("a float cache should be read by every kernel");
            let prepared: Vec<_> = steps
                .into_iter()
                .filter_map(|step| AttentionExecutor::prepare_step(&hw, step, &problem).ok())
                .collect();
            let covering = prepared
                .iter()
                .map(|prepared| AttentionExecutor::required(&problem, prepared))
                .fold(
                    AttentionWorkspaceBytes::ZERO,
                    AttentionWorkspaceBytes::covering,
                );

            for step in &prepared {
                let required = AttentionExecutor::required(&problem, step);
                assert!(covering.fits(required), "{required:?} past {covering:?}");
                assert!(
                    AttentionExecutor::kept(
                        &AttentionRoutineProblem {
                            workspace: Some(covering),
                            ..problem.clone()
                        },
                        step.query(),
                        step.slots(),
                        step.blueprint().clone(),
                    )
                    .is_ok()
                );
            }
        }
    }
}
