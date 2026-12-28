use crate::kernels::AttentionRoutineProblem;
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;

/// How the slots of a box are merged into its queries of the output, by
/// [`PlaneOnlineSoftmaxMergeMicrokernel`](cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel)
/// either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HypercubeMerge {
    /// In the routine's own launch, by the last of the box's cubes to count itself in: one
    /// launch, but one plane merges a whole box while the rest of the device has nothing left to
    /// do. Needs a device where one cube's stores reach another within a launch.
    LastArrival,
    /// By a second launch, the split-keys merge
    /// ([`PlaneSplitKeysMergeAttentionRoutine`](crate::kernels::PlaneSplitKeysMergeAttentionRoutine)), one plane a
    /// query of a head: every query is merged at once, and no cube counts itself in anywhere. The
    /// routine leaves its partials, and the prepared launches run the merge after it.
    SecondLaunch,
}

/// What a merge on the last arrival declines on a device where one cube's stores do not reach
/// another within a launch: the last cube of a box reads what the others stored.
pub const HYPERCUBE_CUBES_UNMET: Decline = HypercubeOnlineSoftmaxMergeMicrokernel::CUBES_UNMET;

/// What a split-keys hypercube routine declines when asked to place one cube on a box: a single
/// cube walking a box's keys is a cube routine's job.
pub const HYPERCUBE_ONE_CUBE: Decline = Decline::Unserved {
    why: "splitting a box's keys across cubes takes at least two cubes along the keys",
};

impl HypercubeMerge {
    /// Widest preferred vector width (in sum scalars) for contiguous partial-slot reads and writes
    /// (`4 × f32 = 128-bit` accesses).
    pub(crate) const SLOT_WIDTH_SCALARS: usize = 4;

    /// Widest power-of-two vector width in `1..=Self::SLOT_WIDTH_SCALARS` admitted by `hw` for
    /// [`AttentionRoutineProblem::SUM`] that divides `plane_value_dim`.
    pub(crate) fn slot_width_for(hw: &Hardware, plane_value_dim: usize) -> usize {
        let ceiling = Self::SLOT_WIDTH_SCALARS.min(hw.vector_ceiling(AttentionRoutineProblem::SUM));
        [Self::SLOT_WIDTH_SCALARS, 2, 1]
            .into_iter()
            .find(|&width| width <= ceiling && plane_value_dim.is_multiple_of(width))
            .unwrap_or(1)
    }

    /// Whether `hw` can merge this way.
    ///
    /// # Errors
    ///
    /// [`HYPERCUBE_CUBES_UNMET`] for the last arrival where one cube's stores do not reach another
    /// within a launch.
    pub fn admits(&self, hw: &Hardware) -> Result<(), Decline> {
        match self {
            Self::LastArrival => HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw),
            Self::SecondLaunch => Ok(()),
        }
    }

    /// The queries one plane merging this way holds: a box's `box_queries` for the last arrival,
    /// one for a second launch.
    ///
    /// # Panics
    ///
    /// If `box_queries` is zero for the last arrival: a box holds a query.
    pub fn plane_queries_of_box(&self, box_queries: usize) -> NonZeroUsize {
        match self {
            Self::LastArrival => NonZeroUsize::new(box_queries).expect("a box holds a query"),
            Self::SecondLaunch => NonZeroUsize::MIN,
        }
    }

    /// Bytes of shared memory a cube holds to merge this way: the word a cube learns it came last
    /// in, for the last arrival.
    pub fn shared_memory(&self) -> usize {
        match self {
            Self::LastArrival => size_of::<u32>(),
            Self::SecondLaunch => 0,
        }
    }
}

impl core::fmt::Display for HypercubeMerge {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::LastArrival => "last-arrival",
            Self::SecondLaunch => "second-launch",
        })
    }
}
