//! The launches one attention kernel at one setting prepares for a problem ([`AttentionPrepared`]).

use crate::kernels::{
    AttentionEstimate, AttentionExecutor, AttentionRoutineProblem, AttentionTensors,
    AttentionWorkspaceBytes, CubeShuffleAttentionRoutineBlueprint,
    CubeStagedAttentionRoutineBlueprint, CubeStagedIntegerAttentionRoutineBlueprint,
    CubeStagedRegistersAttentionRoutineBlueprint,
    HypercubeFragmentPartialAttentionRoutineBlueprint,
    HypercubeLastArrivalFragmentAttentionRoutineBlueprint,
    HypercubeLastArrivalShuffleAttentionRoutineBlueprint,
    HypercubeShufflePartialAttentionRoutineBlueprint,
    HypercubeStreamFragmentAttentionRoutineBlueprint, PlaneSplitKeysMergeAttentionBlueprint,
    PlaneSplitKeysMergeAttentionProblem, UnitAttentionRoutineBlueprint,
    UnitConvertQueryAttentionBlueprint, UnitConvertQueryAttentionProblem,
    UnitConvertQueryAttentionRoutine,
};
use cubecl::tile::launch::Decline;
use cubek_std::microkernel::KernelEstimate;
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
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionPrepared {
    query: PreparedQueryRead,
    /// The bytes the launches keep in the workspace, held beside the blueprint so a comparison or
    /// a caller covering the workspace reads them without the routine.
    required: AttentionWorkspaceBytes,
    blueprint: AttentionPreparedBlueprint,
}

impl AttentionPrepared {
    /// What the launches are estimated to cost.
    ///
    /// # Assumptions
    ///
    /// `problem` is the problem the launches were prepared for.
    pub fn estimate(&self, problem: &AttentionRoutineProblem) -> AttentionEstimate {
        AttentionExecutor::estimated(problem, self)
    }
}

impl AttentionPrepared {
    /// The launches of `blueprint`, reading the query as `query` says and keeping `required` in
    /// the workspace.
    pub(crate) fn new(
        query: PreparedQueryRead,
        required: AttentionWorkspaceBytes,
        blueprint: AttentionPreparedBlueprint,
    ) -> Self {
        Self {
            query,
            required,
            blueprint,
        }
    }

    /// How the launches read the query.
    pub(crate) fn query(&self) -> &PreparedQueryRead {
        &self.query
    }

    /// The bytes the launches keep in the workspace, the converted query's included.
    pub(crate) fn workspace_bytes(&self) -> AttentionWorkspaceBytes {
        self.required
    }

    /// What the launches compile, and their grids.
    pub(crate) fn blueprint(&self) -> &AttentionPreparedBlueprint {
        &self.blueprint
    }

    /// The launches on `tensors`, every one bound before the first runs.
    ///
    /// # Assumptions
    ///
    /// The tensors state the problem these launches were prepared for.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where a launch finds false what its preparation claimed: nothing runs.
    pub(crate) fn launch(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        AttentionExecutor::launch(self, tensors)
    }
}

/// How a launch reads its query: where it lies, or converted ahead into the workspace, at the
/// element its microkernel serves it in, by the conversion routine's launch on its grid. The
/// conversion's problem is held with no workspace: its preparation checked the capacity.
#[derive(Clone, Debug)]
pub enum PreparedQueryRead {
    AsStored,
    Converted(
        Box<(
            UnitConvertQueryAttentionProblem,
            (UnitConvertQueryAttentionBlueprint, Grid),
        )>,
    ),
}

impl PreparedQueryRead {
    /// The workspace bytes the converted query takes: none where it is read as stored.
    pub fn workspace_bytes(&self) -> AttentionWorkspaceBytes {
        match self {
            Self::AsStored => AttentionWorkspaceBytes::ZERO,
            Self::Converted(conversion) => conversion.0.workspace_bytes(),
        }
    }

    /// The estimate of the conversion's launch, where the query is converted.
    pub fn estimate(&self) -> Option<KernelEstimate> {
        match self {
            Self::AsStored => None,
            Self::Converted(conversion) => Some(AttentionExecutor::launch_estimate::<
                UnitConvertQueryAttentionRoutine,
            >(&conversion.0, &conversion.1)),
        }
    }
}

/// Two conversions compared by their problems and as launches, with their cubes.
impl PartialEq for PreparedQueryRead {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::AsStored, Self::AsStored) => true,
            (Self::Converted(this), Self::Converted(that)) => {
                this.0 == that.0 && alike(&this.1, &that.1)
            }
            _ => false,
        }
    }
}

/// What one attention kernel at one setting compiles, and the grids it launches on: one launch, or
/// a partial launch and the split-keys merge after it.
#[derive(Clone, Debug)]
pub enum AttentionPreparedBlueprint {
    Unit(Box<(UnitAttentionRoutineBlueprint, Grid)>),
    CubeStaged(Box<(CubeStagedAttentionRoutineBlueprint, Grid)>),
    CubeStagedInteger(Box<(CubeStagedIntegerAttentionRoutineBlueprint, Grid)>),
    CubeStagedRegisters(Box<(CubeStagedRegistersAttentionRoutineBlueprint, Grid)>),
    CubeShuffle(Box<(CubeShuffleAttentionRoutineBlueprint, Grid)>),
    HypercubeLastArrivalShuffle(Box<(HypercubeLastArrivalShuffleAttentionRoutineBlueprint, Grid)>),
    HypercubeShufflePartial(
        Box<PreparedSplitKeys<HypercubeShufflePartialAttentionRoutineBlueprint>>,
    ),
    HypercubeLastArrivalFragment(
        Box<(HypercubeLastArrivalFragmentAttentionRoutineBlueprint, Grid)>,
    ),
    HypercubeFragmentPartial(
        Box<PreparedSplitKeys<HypercubeFragmentPartialAttentionRoutineBlueprint>>,
    ),
    HypercubeStreamFragment(Box<(HypercubeStreamFragmentAttentionRoutineBlueprint, Grid)>),
}

/// A partial launch, and the split-keys merge of the partials it leaves, with the merge's problem.
#[derive(Clone, Debug)]
pub struct PreparedSplitKeys<B> {
    pub partial: (B, Grid),
    pub merge: (
        PlaneSplitKeysMergeAttentionProblem,
        (PlaneSplitKeysMergeAttentionBlueprint, Grid),
    ),
}

/// Each blueprint compared with its cube ([`AttentionPrepared`]'s equality).
impl PartialEq for AttentionPreparedBlueprint {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unit(this), Self::Unit(that)) => alike(this, that),
            (Self::CubeStaged(this), Self::CubeStaged(that)) => alike(this, that),
            (Self::CubeStagedInteger(this), Self::CubeStagedInteger(that)) => alike(this, that),
            (Self::CubeStagedRegisters(this), Self::CubeStagedRegisters(that)) => alike(this, that),
            (Self::CubeShuffle(this), Self::CubeShuffle(that)) => alike(this, that),
            (Self::HypercubeLastArrivalShuffle(this), Self::HypercubeLastArrivalShuffle(that)) => {
                alike(this, that)
            }
            (Self::HypercubeShufflePartial(this), Self::HypercubeShufflePartial(that)) => {
                this == that
            }
            (
                Self::HypercubeLastArrivalFragment(this),
                Self::HypercubeLastArrivalFragment(that),
            ) => alike(this, that),
            (Self::HypercubeFragmentPartial(this), Self::HypercubeFragmentPartial(that)) => {
                this == that
            }
            (Self::HypercubeStreamFragment(this), Self::HypercubeStreamFragment(that)) => {
                alike(this, that)
            }
            _ => false,
        }
    }
}

/// Both launches compared with their cubes.
impl<B: PartialEq> PartialEq for PreparedSplitKeys<B> {
    fn eq(&self, other: &Self) -> bool {
        alike(&self.partial, &other.partial)
            && self.merge.0 == other.merge.0
            && alike(&self.merge.1, &other.merge.1)
    }
}

/// Whether two launches compile alike: their blueprints and the cubes they spawn.
fn alike<B: PartialEq>((this, this_grid): &(B, Grid), (that, that_grid): &(B, Grid)) -> bool {
    this == that && this_grid.launch.cube_dim == that_grid.launch.cube_dim
}
