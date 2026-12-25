//! What runs an attention under a strategy, and prepares, estimates and launches its candidates
//! ([`AttentionExecutor`]).

use crate::kernels::{
    AttentionBinder, AttentionBlueprint, AttentionCacheLayout, AttentionCandidate,
    AttentionEstimate, AttentionKernel, AttentionKey, AttentionLaunchPreparer, AttentionPrepared,
    AttentionPreparedBlueprint, AttentionRace, AttentionRoutine, AttentionRoutineProblem,
    AttentionRoutineSettings, AttentionTensors, AttentionWorkspaceArgs, AttentionWorkspaceBytes,
    AttentionWorkspaceView, CubeShuffleAttentionRoutine, CubeStagedAttentionRoutine,
    CubeStagedIntegerAttentionRoutine, CubeStagedRegistersAttentionRoutine,
    HypercubeFragmentPartialAttentionRoutine, HypercubeLastArrivalFragmentAttentionRoutine,
    HypercubeLastArrivalShuffleAttentionRoutine, HypercubeShufflePartialAttentionRoutine,
    HypercubeStreamFragmentAttentionRoutine, OperandBinding, PartialAttentionRoutine,
    PlaneSplitKeysMergeAttentionRoutine, PreparedQueryRead, PreparedSplitKeys,
    UnitAttentionRoutine, UnitConvertQueryAttentionProblem, UnitConvertQueryAttentionRoutine,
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
          shuffle partial, the cube staged and the cube staged registers read a packed cache",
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
    pub fn from_problem(problem: &AttentionRoutineProblem) -> Self {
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
            CacheKind::from_problem(problem),
        )?;
        first_served(
            steps.iter().map(|step| {
                Self::prepare_step(&hw, *step, problem)
                    .and_then(|prepared| prepared.launch(tensors))
            }),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// The workspace covering every step `strategy` can run on `problem` on `hw`, each prepared as
    /// on a workspace of any size: zero where none keeps anything there, or none prepares.
    pub fn workspace_bytes_for_problem(
        hw: &Hardware,
        strategy: &AttentionStrategy,
        problem: &AttentionRoutineProblem,
    ) -> AttentionWorkspaceBytes {
        let problem = problem.unbounded();
        let steps = Self::steps(
            strategy,
            AttentionRace::from_problem(&problem),
            CacheKind::from_problem(&problem),
        )
        .unwrap_or_default();
        steps
            .into_iter()
            .filter_map(|step| Self::prepare_step(hw, step, &problem).ok())
            .map(|prepared| prepared.workspace_bytes())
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
            AttentionKernel::CubeStagedInteger => {
                Self::listed::<CubeStagedIntegerAttentionRoutine>(hw, Into::into)
            }
            AttentionKernel::CubeStagedRegisters => {
                Self::listed::<CubeStagedRegistersAttentionRoutine>(hw, Into::into)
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
            AttentionKernel::HypercubeLastArrivalFragment => {
                Self::listed::<HypercubeLastArrivalFragmentAttentionRoutine>(hw, Into::into)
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
                Self::prepare_one::<UnitAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::Unit,
                )
            }
            AttentionRoutineSettings::CubeStaged(settings) => {
                Self::prepare_one::<CubeStagedAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::CubeStaged,
                )
            }
            AttentionRoutineSettings::CubeStagedInteger(settings) => {
                Self::prepare_one::<CubeStagedIntegerAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::CubeStagedInteger,
                )
            }
            AttentionRoutineSettings::CubeStagedRegisters(settings) => {
                Self::prepare_one::<CubeStagedRegistersAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::CubeStagedRegisters,
                )
            }
            AttentionRoutineSettings::CubeShuffle(settings) => {
                Self::prepare_one::<CubeShuffleAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::CubeShuffle,
                )
            }
            AttentionRoutineSettings::HypercubeLastArrivalShuffle(settings) => {
                Self::prepare_one::<HypercubeLastArrivalShuffleAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::HypercubeLastArrivalShuffle,
                )
            }
            AttentionRoutineSettings::HypercubeShufflePartial(settings) => {
                Self::prepare_split::<HypercubeShufflePartialAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::HypercubeShufflePartial,
                )
            }
            AttentionRoutineSettings::HypercubeFragmentPartial(settings) => {
                Self::prepare_split::<HypercubeFragmentPartialAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::HypercubeFragmentPartial,
                )
            }
            AttentionRoutineSettings::HypercubeLastArrivalFragment(settings) => {
                Self::prepare_one::<HypercubeLastArrivalFragmentAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::HypercubeLastArrivalFragment,
                )
            }
            AttentionRoutineSettings::HypercubeStreamFragment(settings) => {
                Self::prepare_one::<HypercubeStreamFragmentAttentionRoutine, _, _>(
                    hw,
                    problem,
                    settings,
                    AttentionPreparedBlueprint::HypercubeStreamFragment,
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

    /// The launches `settings` prepare for the problem `key` describes, paired with that problem,
    /// each problem prepared once by `preparer`: `None` where they do not serve it.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a preparation.
    pub fn prepare_keyed(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        preparer: &AttentionLaunchPreparer,
        key: &AttentionKey,
    ) -> Result<Option<(AttentionRoutineProblem, AttentionPrepared)>, Decline> {
        Self::keyed(hw, settings, preparer, key)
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
        let prepared =
            Self::served(preparer.prepare(hw, settings, &tensors.problem().unbounded()))?;
        Ok(prepared.map(|prepared| prepared.workspace_bytes()))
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

    /// The launches `prepared` holds on `tensors`: the query converted where it says, then the
    /// kernel, and the merge after a partial one, every one bound before the first runs.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a binding, which runs nothing.
    pub fn launch(prepared: &AttentionPrepared, tensors: &AttentionTensors) -> Result<(), Decline> {
        let binder = AttentionBinder::new(tensors);
        let query = prepared.query();
        match prepared.blueprint() {
            AttentionPreparedBlueprint::Unit(launch) => {
                Self::launch_one::<UnitAttentionRoutine, _, _>(&binder, query, launch)
            }
            AttentionPreparedBlueprint::CubeStaged(launch) => {
                Self::launch_one::<CubeStagedAttentionRoutine, _, _>(&binder, query, launch)
            }
            AttentionPreparedBlueprint::CubeStagedInteger(launch) => {
                Self::launch_one::<CubeStagedIntegerAttentionRoutine, _, _>(&binder, query, launch)
            }
            AttentionPreparedBlueprint::CubeStagedRegisters(launch) => {
                Self::launch_one::<CubeStagedRegistersAttentionRoutine, _, _>(
                    &binder, query, launch,
                )
            }
            AttentionPreparedBlueprint::CubeShuffle(launch) => {
                Self::launch_one::<CubeShuffleAttentionRoutine, _, _>(&binder, query, launch)
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalShuffle(launch) => {
                Self::launch_one::<HypercubeLastArrivalShuffleAttentionRoutine, _, _>(
                    &binder, query, launch,
                )
            }
            AttentionPreparedBlueprint::HypercubeShufflePartial(split) => {
                Self::launch_split::<HypercubeShufflePartialAttentionRoutine, _, _>(
                    &binder, query, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeFragmentPartial(split) => {
                Self::launch_split::<HypercubeFragmentPartialAttentionRoutine, _, _>(
                    &binder, query, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalFragment(launch) => {
                Self::launch_one::<HypercubeLastArrivalFragmentAttentionRoutine, _, _>(
                    &binder, query, launch,
                )
            }
            AttentionPreparedBlueprint::HypercubeStreamFragment(launch) => {
                Self::launch_one::<HypercubeStreamFragmentAttentionRoutine, _, _>(
                    &binder, query, launch,
                )
            }
        }
    }

    /// What the launches `prepared` holds for `problem` are estimated to cost.
    pub fn estimated(
        problem: &AttentionRoutineProblem,
        prepared: &AttentionPrepared,
    ) -> AttentionEstimate {
        let query = prepared.query().estimate();
        match prepared.blueprint() {
            AttentionPreparedBlueprint::Unit(launch) => {
                Self::estimate_one::<UnitAttentionRoutine>(problem, query, launch)
            }
            AttentionPreparedBlueprint::CubeStaged(launch) => {
                Self::estimate_one::<CubeStagedAttentionRoutine>(problem, query, launch)
            }
            AttentionPreparedBlueprint::CubeStagedInteger(launch) => {
                Self::estimate_one::<CubeStagedIntegerAttentionRoutine>(problem, query, launch)
            }
            AttentionPreparedBlueprint::CubeStagedRegisters(launch) => {
                Self::estimate_one::<CubeStagedRegistersAttentionRoutine>(problem, query, launch)
            }
            AttentionPreparedBlueprint::CubeShuffle(launch) => {
                Self::estimate_one::<CubeShuffleAttentionRoutine>(problem, query, launch)
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalShuffle(launch) => {
                Self::estimate_one::<HypercubeLastArrivalShuffleAttentionRoutine>(
                    problem, query, launch,
                )
            }
            AttentionPreparedBlueprint::HypercubeShufflePartial(split) => {
                Self::estimate_split::<HypercubeShufflePartialAttentionRoutine, _, _>(
                    problem, query, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeFragmentPartial(split) => {
                Self::estimate_split::<HypercubeFragmentPartialAttentionRoutine, _, _>(
                    problem, query, split,
                )
            }
            AttentionPreparedBlueprint::HypercubeLastArrivalFragment(launch) => {
                Self::estimate_one::<HypercubeLastArrivalFragmentAttentionRoutine>(
                    problem, query, launch,
                )
            }
            AttentionPreparedBlueprint::HypercubeStreamFragment(launch) => {
                Self::estimate_one::<HypercubeStreamFragmentAttentionRoutine>(
                    problem, query, launch,
                )
            }
        }
    }

    /// The estimate of routine `R`'s `launch` for `problem`: the grid's, then the routine's own
    /// parts, its demand the problem's.
    pub fn launch_estimate<R: Routine>(
        problem: &R::Problem,
        (blueprint, grid): &(R::Blueprint, Grid),
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(grid);
        R::estimate(problem, blueprint, grid, &mut estimate);
        estimate.demand = Some(problem.demand());
        estimate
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

    /// The problem `key` describes and the launches `settings` prepare for it, each problem
    /// prepared once by `preparer`: `None` where the key describes no problem or the launches do
    /// not serve it.
    ///
    /// # Errors
    ///
    /// The [`Decline::Broken`] of a preparation.
    fn keyed(
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        preparer: &AttentionLaunchPreparer,
        key: &AttentionKey,
    ) -> Result<Option<(AttentionRoutineProblem, AttentionPrepared)>, Decline> {
        let Ok(problem) = AttentionRoutineProblem::try_from(key) else {
            return Ok(None);
        };
        let prepared = Self::served(preparer.prepare(hw, settings, &problem))?;
        Ok(prepared.map(|prepared| (problem, prepared)))
    }

    /// The settings routine `R` lists on `hw`, each as `into` names it.
    fn listed<R: Routine>(
        hw: &Hardware,
        into: impl Fn(R::Settings) -> AttentionRoutineSettings,
    ) -> Vec<AttentionRoutineSettings> {
        R::settings(hw).into_iter().map(into).collect()
    }

    /// How a launch of `blueprint` for `problem` on `hw` reads its query: where it lies where its
    /// microkernel serves it at its stored element or it is bound as `f32` words, decoded as read;
    /// converted ahead otherwise.
    ///
    /// # Errors
    ///
    /// What the conversion routine declines.
    fn query_read<M: AttentionMicrokernel, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> Result<PreparedQueryRead, Decline> {
        let served = blueprint.microkernel.served(&problem.work_item());
        let (stored, served) = (
            problem.elements.query,
            served.elements.get(AttentionOperand::Query),
        );
        match OperandBinding::of(AttentionOperand::Query, stored, served) {
            OperandBinding::ConvertedQuery(target) => Self::converted(
                hw,
                UnitConvertQueryAttentionProblem::for_query(problem, target),
            ),
            OperandBinding::Plain(_) | OperandBinding::PackedWords(_) => {
                Ok(PreparedQueryRead::AsStored)
            }
        }
    }

    /// The query read converted ahead, as the conversion routine prepares `conversion` on `hw`.
    ///
    /// # Errors
    ///
    /// What the conversion routine declines.
    fn converted(
        hw: &Hardware,
        conversion: UnitConvertQueryAttentionProblem,
    ) -> Result<PreparedQueryRead, Decline> {
        let launch = UnitConvertQueryAttentionRoutine::prepare_first_served(hw, &conversion)?;
        // Held whatever workspace it was checked against: two reads compare as launches.
        let conversion = UnitConvertQueryAttentionProblem {
            workspace: None,
            ..conversion
        };
        Ok(PreparedQueryRead::Converted(Box::new((conversion, launch))))
    }

    /// How a launch of routine `R`'s `blueprint` for `problem` on `hw` reads its query, and the
    /// bytes it keeps in the workspace: the routine and the conversion declined their own shares.
    ///
    /// # Errors
    ///
    /// What the conversion routine declines.
    fn kept<R, M, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> Result<(PreparedQueryRead, AttentionWorkspaceBytes), Decline>
    where
        R: AttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let query = Self::query_read(hw, problem, blueprint)?;
        let required = AttentionWorkspaceBytes {
            query_bytes: query.workspace_bytes().query_bytes,
            ..R::Kept::bytes(problem, R::kept_shape(problem, blueprint))
        };
        Ok((query, required))
    }

    /// Routine `R`'s one launch for `problem` at `settings`, held as `held` says.
    fn prepare_one<R, M, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &R::Settings,
        held: impl FnOnce(Box<(AttentionBlueprint<M, SM>, Grid)>) -> AttentionPreparedBlueprint,
    ) -> Result<AttentionPrepared, Decline>
    where
        R: AttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let launch = R::prepare(hw, problem, settings)?;
        let (query, required) = Self::kept::<R, M, SM>(hw, problem, &launch.0)?;
        Ok(AttentionPrepared::new(
            query,
            required,
            held(Box::new(launch)),
        ))
    }

    /// Partial routine `R`'s launch for `problem` at `settings`, then the merge of its partials,
    /// held as `held` says.
    fn prepare_split<R, M, SM>(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &R::Settings,
        held: impl FnOnce(
            Box<PreparedSplitKeys<AttentionBlueprint<M, SM>>>,
        ) -> AttentionPreparedBlueprint,
    ) -> Result<AttentionPrepared, Decline>
    where
        R: PartialAttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let partial = R::prepare(hw, problem, settings)?;
        let merge_problem = R::merge_problem(problem, &partial.0);
        let merge = PlaneSplitKeysMergeAttentionRoutine::prepare_first_served(hw, &merge_problem)?;
        let (query, required) = Self::kept::<R, M, SM>(hw, problem, &partial.0)?;
        let split = PreparedSplitKeys {
            partial,
            merge: (merge_problem, merge),
        };
        Ok(AttentionPrepared::new(
            query,
            required,
            held(Box::new(split)),
        ))
    }

    /// Routine `R`'s launch of `launch` over the tensors `binder` binds, reading the query as
    /// `query` says: bound, then the query converted where `query` asks, then run.
    fn launch_one<R, M, SM>(
        binder: &AttentionBinder,
        query: &PreparedQueryRead,
        launch: &(AttentionBlueprint<M, SM>, Grid),
    ) -> Result<(), Decline>
    where
        R: AttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
        AttentionBlueprint<M, SM>: Clone,
    {
        let (blueprint, grid) = launch.clone();
        let kept = R::Kept::carve(
            binder,
            R::kept_shape(binder.tensors().problem(), &blueprint),
        )?;
        let (converted, convert) = binder.query_arg(query)?;
        let attention = R::bind(
            binder,
            AttentionWorkspaceArgs {
                kept,
                query: converted,
            },
            blueprint,
            grid,
        )?;
        convert();
        attention();
        Ok(())
    }

    /// Partial routine `R`'s launch over the tensors `binder` binds, then the merge of its
    /// partials, reading the query as `query` says: both bound, then the query converted where
    /// `query` asks, then both run.
    fn launch_split<R, M, SM>(
        binder: &AttentionBinder,
        query: &PreparedQueryRead,
        split: &PreparedSplitKeys<AttentionBlueprint<M, SM>>,
    ) -> Result<(), Decline>
    where
        R: PartialAttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
        AttentionBlueprint<M, SM>: Clone,
    {
        let (blueprint, grid) = split.partial.clone();
        let problem = binder.tensors().problem();
        let slots = R::Kept::carve(binder, R::kept_shape(problem, &blueprint))?;
        let (merge_problem, merge) = &split.merge;
        let merge = PlaneSplitKeysMergeAttentionRoutine::bind(
            binder,
            &slots,
            merge_problem,
            merge.clone(),
        )?;
        let (converted, convert) = binder.query_arg(query)?;
        let partial = R::bind(
            binder,
            AttentionWorkspaceArgs {
                kept: slots,
                query: converted,
            },
            blueprint,
            grid,
        )?;
        convert();
        partial();
        merge();
        Ok(())
    }

    /// The estimate of routine `R`'s one launch for `problem`, after `query`, the conversion's.
    fn estimate_one<R: Routine<Problem = AttentionRoutineProblem>>(
        problem: &AttentionRoutineProblem,
        query: Option<KernelEstimate>,
        launch: &(R::Blueprint, Grid),
    ) -> AttentionEstimate {
        AttentionEstimate {
            query,
            attention: Self::launch_estimate::<R>(problem, launch),
            merge: None,
        }
    }

    /// The estimate of partial routine `R`'s launch for `problem` after `query`, the conversion's,
    /// and the merge's after it.
    fn estimate_split<R, M, SM>(
        problem: &AttentionRoutineProblem,
        query: Option<KernelEstimate>,
        split: &PreparedSplitKeys<AttentionBlueprint<M, SM>>,
    ) -> AttentionEstimate
    where
        R: PartialAttentionRoutine<M, SM>,
        M: AttentionMicrokernel,
    {
        let (merge_problem, merge) = &split.merge;
        AttentionEstimate {
            query,
            attention: Self::launch_estimate::<R>(problem, &split.partial),
            merge: Some(
                Self::launch_estimate::<PlaneSplitKeysMergeAttentionRoutine>(merge_problem, merge),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{cached, offering, offering_fp8, qwen};
    use crate::kernels::{
        ATTENTION_EXTENT_EMPTY, ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_SHORT,
        CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
        CubeStagedIntegerAttentionRoutineSettings, CubeStagedRegistersAttentionRoutineSettings,
        HypercubeFragmentPartialAttentionRoutineSettings,
        HypercubeLastArrivalFragmentAttentionRoutineSettings,
        HypercubeShuffleAttentionRoutineSettings, HypercubeStreamFragmentAttentionRoutineSettings,
        KeyFixup, KvBitWidths, PackedLayout, UnitAttentionRoutineSettings,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const RACES: [AttentionRace; 2] = [AttentionRace::OneQuery, AttentionRace::ManyQueries];

    /// One setting of every kernel: its default.
    fn defaults() -> [AttentionRoutineSettings; 10] {
        [
            UnitAttentionRoutineSettings::DEFAULT.into(),
            CubeStagedAttentionRoutineSettings::DEFAULT.into(),
            CubeStagedIntegerAttentionRoutineSettings::DEFAULT.into(),
            CubeStagedRegistersAttentionRoutineSettings::DEFAULT.into(),
            CubeShuffleAttentionRoutineSettings::DEFAULT.into(),
            AttentionRoutineSettings::HypercubeLastArrivalShuffle(
                HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            ),
            AttentionRoutineSettings::HypercubeShufflePartial(
                HypercubeShuffleAttentionRoutineSettings::DEFAULT,
            ),
            HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT.into(),
            HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT.into(),
            HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT.into(),
        ]
    }

    /// The hypercube shuffle partial at its default.
    const PARTIAL: AttentionRoutineSettings = AttentionRoutineSettings::HypercubeShufflePartial(
        HypercubeShuffleAttentionRoutineSettings::DEFAULT,
    );

    /// Over a float cache, the heuristic of either race ends on the unit routine.
    #[test]
    fn every_float_heuristic_chain_ends_on_the_unit_routine() {
        for race in RACES {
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
        for race in RACES {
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

    /// The workspace `strategy` asks for `problem` on `hw` lets every step it runs prepare on it
    /// as on a workspace of any size; and that workspace.
    fn covering_lets_every_step_prepare(
        hw: &Hardware,
        strategy: &AttentionStrategy,
        problem: &AttentionRoutineProblem,
    ) -> AttentionWorkspaceBytes {
        let bytes = AttentionExecutor::workspace_bytes_for_problem(hw, strategy, problem);
        let held = AttentionRoutineProblem {
            workspace: Some(bytes),
            ..problem.clone()
        };
        let race = AttentionRace::from_problem(problem);
        let steps = AttentionExecutor::steps(strategy, race, CacheKind::from_problem(problem))
            .expect("the strategy should read the cache");
        for step in steps {
            let unbounded = AttentionExecutor::prepare_step(hw, step, &problem.unbounded());
            let fitted = AttentionExecutor::prepare_step(hw, step, &held);
            assert_eq!(fitted.ok(), unbounded.ok(), "{step}");
        }
        bytes
    }

    /// The heuristic's workspace on a decode step holds the slots and counters of the hypercube
    /// kernels it runs, and lets each prepare on it.
    #[test]
    fn the_heuristic_workspace_lets_every_step_prepare() {
        let hw = offering(devices::h100(), 16);

        let bytes =
            covering_lets_every_step_prepare(&hw, &AttentionStrategy::Heuristic, &qwen(1, 4096));

        assert!(
            bytes.partials_bytes > 0 && bytes.arrivals_bytes > 0,
            "{bytes:?}"
        );
    }

    /// The unit routine, pinned, keeps nothing in the workspace.
    #[test]
    fn a_pinned_unit_routine_keeps_nothing() {
        let hw = offering(devices::h100(), 16);
        let strategy = AttentionStrategy::Specific(AttentionKernel::Unit);

        let bytes = covering_lets_every_step_prepare(&hw, &strategy, &qwen(1, 4096));

        assert_eq!(bytes, AttentionWorkspaceBytes::ZERO);
    }

    /// A configured partial launch keeps its slots and no counter: its merge is a launch of its
    /// own.
    #[test]
    fn a_configured_partial_keeps_slots_and_no_counter() {
        let hw = offering(devices::h100(), 16);
        let strategy = AttentionStrategy::Configured(PARTIAL);

        let bytes = covering_lets_every_step_prepare(&hw, &strategy, &qwen(1, 4096));

        assert!(bytes.partials_bytes > 0, "{bytes:?}");
        assert_eq!((bytes.arrivals_bytes, bytes.query_bytes), (0, 0));
    }

    /// The stream routine, pinned, keeps the counters its last arrivals count in.
    #[test]
    fn a_pinned_stream_routine_keeps_counters() {
        let hw = offering(devices::h100(), 16);
        let strategy = AttentionStrategy::Specific(AttentionKernel::HypercubeStreamFragment);

        let bytes = covering_lets_every_step_prepare(&hw, &strategy, &qwen(512, 512));

        assert!(bytes.arrivals_bytes > 0, "{bytes:?}");
    }

    /// Over a packed cache, the heuristic's workspace covers the readers it runs.
    #[test]
    fn the_packed_heuristic_workspace_lets_every_reader_prepare() {
        let hw = offering(devices::h100(), 16);
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            }),
            ..qwen(1, 4096)
        };

        let bytes = covering_lets_every_step_prepare(&hw, &AttentionStrategy::Heuristic, &packed);

        assert!(bytes.partials_bytes > 0, "{bytes:?}");
    }

    /// A query the fragments read as `e4m3` is converted into the workspace, every value once.
    #[test]
    fn a_converted_query_is_counted_whole() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let strategy = AttentionStrategy::Specific(AttentionKernel::HypercubeFragmentPartial);
        let problem = cached(512, 4096, e4m3, e4m3);

        let bytes = covering_lets_every_step_prepare(&offering_fp8(), &strategy, &problem);

        assert_eq!(bytes.query_bytes, (32 * 512 * 128 * e4m3.size()) as u64);
    }

    /// A workspace one byte short of a partial launch's slots declines it.
    #[test]
    fn a_workspace_a_byte_short_declines() {
        let hw = offering(devices::h100(), 16);
        let problem = qwen(1, 4096);
        let bytes = AttentionExecutor::workspace_bytes_for_problem(
            &hw,
            &AttentionStrategy::Configured(PARTIAL),
            &problem,
        );
        let short = AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes {
                partials_bytes: bytes.partials_bytes - 1,
                ..bytes
            }),
            ..problem
        };

        let declined = AttentionExecutor::prepare(&hw, &PARTIAL, &short);

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_SHORT));
    }

    /// A partial kernel's launches prepare, its merge with them, wherever the partial launch alone
    /// prepares: at every setting, on devices whose cubes meet within a launch or not, at decode
    /// depths and on a prompt.
    #[test]
    fn a_split_prepares_wherever_its_partial_does() {
        let mut unmet = offering(devices::m2_pro(), 8);
        devices::features(&mut unmet).device_memory_scope = false;
        let problems = [qwen(1, 1), qwen(1, 100), qwen(1, 4096), qwen(512, 512)];
        for hw in [
            offering(devices::m2_pro(), 8),
            offering(devices::h100(), 16),
            unmet,
        ] {
            for problem in problems.iter().map(AttentionRoutineProblem::unbounded) {
                for settings in
                    AttentionExecutor::settings(&hw, AttentionKernel::HypercubeShufflePartial)
                {
                    let AttentionRoutineSettings::HypercubeShufflePartial(partial) = settings
                    else {
                        panic!("the shuffle partial lists its own settings");
                    };
                    let alone =
                        HypercubeShufflePartialAttentionRoutine::prepare(&hw, &problem, &partial);
                    let split = AttentionExecutor::prepare(&hw, &settings, &problem);
                    assert_eq!(
                        alone.is_ok(),
                        split.is_ok(),
                        "{settings}: {:?}",
                        split.err()
                    );
                }
                for settings in
                    AttentionExecutor::settings(&hw, AttentionKernel::HypercubeFragmentPartial)
                {
                    let AttentionRoutineSettings::HypercubeFragmentPartial(partial) = settings
                    else {
                        panic!("the fragment partial lists its own settings");
                    };
                    let alone =
                        HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, &partial);
                    let split = AttentionExecutor::prepare(&hw, &settings, &problem);
                    assert_eq!(
                        alone.is_ok(),
                        split.is_ok(),
                        "{settings}: {:?}",
                        split.err()
                    );
                }
            }
        }
    }

    /// A partial launch on no workspace declines it.
    #[test]
    fn a_partial_launch_without_a_workspace_declines() {
        let hw = offering(devices::h100(), 16);

        let declined = AttentionExecutor::prepare(&hw, &PARTIAL, &qwen(1, 4096));

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// A last-arrival launch on no workspace, which would hold its slots and counters, declines.
    #[test]
    fn a_last_arrival_launch_without_a_workspace_declines() {
        let hw = offering(devices::h100(), 16);
        let last_arrival = AttentionRoutineSettings::HypercubeLastArrivalShuffle(
            HypercubeShuffleAttentionRoutineSettings::DEFAULT,
        );

        let declined = AttentionExecutor::prepare(&hw, &last_arrival, &qwen(1, 4096));

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// A stream launch on no workspace, which would hold its runs' slots and its boxes' counters,
    /// declines.
    #[test]
    fn a_stream_launch_without_a_workspace_declines() {
        let hw = offering(devices::h100(), 16);
        let stream = HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT.into();

        let declined = AttentionExecutor::prepare(&hw, &stream, &qwen(512, 512));

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// A launch that converts its query into the workspace, and keeps nothing else there,
    /// declines on no workspace: the staged cube multiplying an `e4m3` cache on the FP8
    /// instruction beside an `f16` query, at the first setting that serves it.
    #[test]
    fn a_converting_launch_without_a_workspace_declines() {
        let hw = offering_fp8();
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let problem = cached(512, 4096, e4m3, e4m3);
        let (settings, prepared) = AttentionExecutor::settings(&hw, AttentionKernel::CubeStaged)
            .into_iter()
            .find_map(|settings| {
                let prepared = AttentionExecutor::prepare(&hw, &settings, &problem.unbounded());
                prepared.ok().map(|prepared| (settings, prepared))
            })
            .expect("a staged setting serves the FP8 cache");
        let kept = prepared.workspace_bytes();
        assert_eq!((kept.partials_bytes, kept.arrivals_bytes), (0, 0));
        assert!(kept.query_bytes > 0, "{settings} converts the query");

        let declined = AttentionExecutor::prepare(&hw, &settings, &problem);

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// Every kernel, pinned, declines a problem of no sequence as unsupported, the stream routine,
    /// whose grid is the device's and not the problem's, among them.
    #[test]
    fn every_kernel_declines_an_empty_problem() {
        let hw = offering(devices::h100(), 16);
        let empty = AttentionRoutineProblem {
            batch_count: 0,
            ..qwen(1, 4096).unbounded()
        };

        for kernel in AttentionKernel::ALL {
            let declined = AttentionExecutor::lead(&hw, kernel, &empty);

            assert_eq!(declined.err(), Some(ATTENTION_EXTENT_EMPTY), "{kernel}");
        }
    }
}
