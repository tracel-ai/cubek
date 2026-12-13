//! The launches one attention kernel at one setting prepares for a problem ([`AttentionPrepared`]).

use crate::kernels::{
    AttentionExecutor, AttentionRoutineProblem, AttentionTensors, AttentionWorkspaceSlots,
    CubeShuffleAttentionRoutineBlueprint, CubeStagedAttentionRoutineBlueprint,
    HypercubeFragmentPartialAttentionRoutineBlueprint, HypercubeShuffleAttentionRoutineBlueprint,
    HypercubeStreamFragmentAttentionRoutineBlueprint, PlaneSplitKeysMergeBlueprint, QueryLayout,
    UnitAttentionRoutineBlueprint,
};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::AttentionOperand;
use cubek_std::routine::Grid;

/// The launches one attention kernel at one setting makes for a problem: the query converted where
/// its microkernel reads it at another element, then the kernel, and the split-keys merge after a
/// partial one. Two prepared launches compile alike where they are equal.
///
/// # Guarantees
///
/// Every launch makes the same launches, in the same order, and allocates nothing.
#[derive(Clone, Debug)]
pub struct AttentionPrepared {
    query: PreparedQueryRead,
    slots: AttentionWorkspaceSlots,
    blueprint: AttentionPreparedBlueprint,
}

impl AttentionPrepared {
    /// The launches on `tensors`.
    ///
    /// # Assumptions
    ///
    /// The tensors state the problem these launches were prepared for.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where a launch finds false what its preparation claimed: no launch
    /// runs after it.
    pub fn launch(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        AttentionExecutor::launch(self.query, self.slots, &self.blueprint, tensors)
    }
}

impl AttentionPrepared {
    /// The launches of `blueprint`, reading the query as `query` says and keeping `slots` in the
    /// workspace.
    pub(crate) fn new(
        query: PreparedQueryRead,
        slots: AttentionWorkspaceSlots,
        blueprint: AttentionPreparedBlueprint,
    ) -> Self {
        Self {
            query,
            slots,
            blueprint,
        }
    }

    /// How the launches read the query.
    pub(crate) fn query(&self) -> PreparedQueryRead {
        self.query
    }

    /// What the launches keep in the workspace beside the converted query.
    pub(crate) fn slots(&self) -> AttentionWorkspaceSlots {
        self.slots
    }

    /// What the launches compile, and their grids.
    pub(crate) fn blueprint(&self) -> &AttentionPreparedBlueprint {
        &self.blueprint
    }
}

/// Two launches compile alike where their blueprints and cubes do: the cube is kept out of a
/// blueprint, two settings preparing one blueprint can still launch different cubes, and the count
/// of cubes is a runtime value.
impl PartialEq for AttentionPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.query == other.query && self.slots == other.slots && self.blueprint == other.blueprint
    }
}

/// How a launch reads its query: where it lies, or converted ahead into the workspace at the
/// element its microkernel serves it in, where it is not bound as words of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedQueryRead {
    AsStored,
    Converted { served: ElemType },
}

impl PreparedQueryRead {
    /// How a launch of `problem` reads a query its microkernel serves at `served`: a query of
    /// `f32` words is bound as words and decoded as read, any other is converted ahead.
    pub fn of(problem: &AttentionRoutineProblem, served: ElemType) -> Self {
        let stored = problem.elements.query;
        match (stored, served == stored) {
            (_, true) => Self::AsStored,
            (ElemType::Float(_), false) if stored.size() == size_of::<u32>() => Self::AsStored,
            _ => Self::Converted { served },
        }
    }

    /// The element the query is converted to, where it is.
    pub fn served(self) -> Option<ElemType> {
        match self {
            Self::AsStored => None,
            Self::Converted { served } => Some(served),
        }
    }

    /// The workspace bytes the converted query of `problem` takes: every value it holds once,
    /// queries end to end counted once and not once a sequence.
    pub fn bytes(self, problem: &AttentionRoutineProblem) -> u64 {
        let Some(served) = self.served() else {
            return 0;
        };
        let values = match problem.queries {
            QueryLayout::EndToEnd { total_count } => {
                problem.heads() * total_count * problem.head_dim_count
            }
            QueryLayout::Dense { .. } => problem.elements_of(AttentionOperand::Query),
        };
        (values * served.size()) as u64
    }
}

/// What one attention kernel at one setting compiles, and the grids it launches on: one launch, or
/// a partial launch and the split-keys merge after it.
#[derive(Clone, Debug)]
pub enum AttentionPreparedBlueprint {
    Unit(Box<(UnitAttentionRoutineBlueprint, Grid)>),
    CubeStaged(Box<(CubeStagedAttentionRoutineBlueprint, Grid)>),
    CubeShuffle(Box<(CubeShuffleAttentionRoutineBlueprint, Grid)>),
    HypercubeLastArrivalShuffle(Box<(HypercubeShuffleAttentionRoutineBlueprint, Grid)>),
    HypercubeShufflePartial(Box<PreparedSplitKeys<HypercubeShuffleAttentionRoutineBlueprint>>),
    HypercubeFragmentPartial(
        Box<PreparedSplitKeys<HypercubeFragmentPartialAttentionRoutineBlueprint>>,
    ),
    HypercubeStreamFragment(Box<(HypercubeStreamFragmentAttentionRoutineBlueprint, Grid)>),
}

/// A partial launch, and the split-keys merge of the partials it leaves.
#[derive(Clone, Debug)]
pub struct PreparedSplitKeys<B> {
    pub partial: (B, Grid),
    pub merge: PlaneSplitKeysMergeBlueprint,
}

/// Each blueprint compared with its cube ([`AttentionPrepared`]'s equality).
impl PartialEq for AttentionPreparedBlueprint {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unit(this), Self::Unit(that)) => alike(this, that),
            (Self::CubeStaged(this), Self::CubeStaged(that)) => alike(this, that),
            (Self::CubeShuffle(this), Self::CubeShuffle(that)) => alike(this, that),
            (Self::HypercubeLastArrivalShuffle(this), Self::HypercubeLastArrivalShuffle(that)) => {
                alike(this, that)
            }
            (Self::HypercubeShufflePartial(this), Self::HypercubeShufflePartial(that)) => {
                this == that
            }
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
        let (merge, other_merge) = (&self.merge, &other.merge);
        alike(&self.partial, &other.partial)
            && (merge.merge, merge.slot_width, merge.launch.cube_dim)
                == (
                    other_merge.merge,
                    other_merge.slot_width,
                    other_merge.launch.cube_dim,
                )
    }
}

/// Whether two launches compile alike: their blueprints and the cubes they spawn.
fn alike<B: PartialEq>((this, this_grid): &(B, Grid), (that, that_grid): &(B, Grid)) -> bool {
    this == that && this_grid.launch.cube_dim == that_grid.launch.cube_dim
}
