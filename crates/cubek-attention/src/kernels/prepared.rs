//! The launches one attention kernel at one setting prepares for a problem ([`AttentionPrepared`]).

use crate::kernels::setting_launcher::AttentionSettingLauncher;
use crate::kernels::{
    AttentionEstimate, AttentionQueryCastProblem, AttentionRoutineProblem,
    AttentionRoutineSettings, AttentionSplitMergeProblem, AttentionTensors,
    AttentionWorkspaceBytes,
};
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_std::Hardware;
use cubek_std::routine::Grid;

/// The launches one attention kernel at one setting makes for a problem: the query converted where
/// its microkernel reads it at another element, then the kernel, and the split-keys merge after a
/// partial one. It serves comparisons and estimates; the candidate that prepared it launches it
/// ([`AttentionCandidate::launch`](crate::AttentionCandidate::launch)).
///
/// # Guarantees
///
/// Two prepared launches are equal where they compile the same kernels on the same cubes, read
/// the query alike and keep the same bytes in the workspace: a caller racing candidates measures
/// one of them for all.
#[derive(Clone, Debug)]
pub struct AttentionPrepared {
    hw: Hardware,
    settings: AttentionRoutineSettings,
    main: PreparedLaunch,
    query_cast: Option<(AttentionQueryCastProblem, PreparedLaunch)>,
    merge: Option<(AttentionSplitMergeProblem, PreparedLaunch)>,
    required: AttentionWorkspaceBytes,
}

impl PartialEq for AttentionPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.required == other.required
            && launches_alike(&self.main, &other.main)
            && self.main.dual_contract_meta() == other.main.dual_contract_meta()
            && optional_pair_alike(&self.query_cast, &other.query_cast)
            && optional_pair_alike(&self.merge, &other.merge)
    }
}

impl Eq for AttentionPrepared {}

impl AttentionPrepared {
    /// Prepares `settings` on `hw` for `problem`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `settings` declines `problem` on `hw`.
    pub fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: AttentionRoutineSettings,
    ) -> Result<Self, Decline> {
        AttentionSettingLauncher::prepare(hw, problem, settings)
    }

    /// Prepares `settings` on `hw` for `problem` with its analytical [`AttentionEstimate`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `settings` declines `problem` on `hw`.
    pub fn prepare_estimated(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: AttentionRoutineSettings,
    ) -> Result<Self, Decline> {
        AttentionSettingLauncher::prepare_estimated(hw, problem, settings)
    }

    /// What the launches are estimated to cost.
    ///
    /// # Assumptions
    ///
    /// `problem` is the problem the launches were prepared for.
    pub fn estimate(&self, problem: &AttentionRoutineProblem) -> AttentionEstimate {
        AttentionSettingLauncher::estimate(self, problem)
    }

    /// Returns whether two prepared handles share the exact same underlying cached forward
    /// [`PreparedLaunch`].
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.main.ptr_eq(&other.main)
    }

    /// Borrows the underlying forward [`PreparedLaunch`].
    pub fn prepared_launch(&self) -> &PreparedLaunch {
        &self.main
    }

    /// Launch grid resolved for the forward attention kernel.
    pub fn grid(&self) -> &Grid {
        self.main.grid()
    }
}

impl AttentionPrepared {
    pub(crate) fn new(
        hw: Hardware,
        settings: AttentionRoutineSettings,
        main: PreparedLaunch,
        query_cast: Option<(AttentionQueryCastProblem, PreparedLaunch)>,
        merge: Option<(AttentionSplitMergeProblem, PreparedLaunch)>,
        required: AttentionWorkspaceBytes,
    ) -> Self {
        Self {
            hw,
            settings,
            main,
            query_cast,
            merge,
            required,
        }
    }

    pub(crate) fn hardware(&self) -> &Hardware {
        &self.hw
    }

    pub(crate) const fn settings(&self) -> AttentionRoutineSettings {
        self.settings
    }

    pub(crate) fn query_cast(&self) -> Option<&(AttentionQueryCastProblem, PreparedLaunch)> {
        self.query_cast.as_ref()
    }

    pub(crate) fn merge(&self) -> Option<&(AttentionSplitMergeProblem, PreparedLaunch)> {
        self.merge.as_ref()
    }

    pub(crate) const fn workspace_bytes(&self) -> AttentionWorkspaceBytes {
        self.required
    }

    /// Dispatches all prepared stages onto `tensors`, binding every stage before running the
    /// first.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] when workspace carving or binding fails.
    pub(crate) fn launch(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        AttentionSettingLauncher::launch_prepared(self, tensors)
    }
}

fn launches_alike(this: &PreparedLaunch, that: &PreparedLaunch) -> bool {
    this.blueprint() == that.blueprint()
        && this.grid().launch.cube_dim == that.grid().launch.cube_dim
        && this.width() == that.width()
}

fn optional_pair_alike<P: PartialEq>(
    this: &Option<(P, PreparedLaunch)>,
    that: &Option<(P, PreparedLaunch)>,
) -> bool {
    match (this.as_ref(), that.as_ref()) {
        (None, None) => true,
        (Some((p0, l0)), Some((p1, l1))) => p0 == p1 && launches_alike(l0, l1),
        _ => false,
    }
}
