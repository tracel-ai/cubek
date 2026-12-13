use crate::kernels::{AttentionRoutineProblem, AttentionWorkspaceSlots};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::hypercube::HypercubeAttentionMicrokernel;
use cubek_std::Hardware;

/// How the slots of a box are merged into its queries of the output, by
/// [`plane_split_keys_merge_microkernel()`](fn@cubek_microkernel::split_keys_merge::plane::plane_split_keys_merge_microkernel)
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
pub const HYPERCUBE_CUBES_UNMET: Decline = Decline::Unserved {
    why: "merging on the last arrival needs a device where one cube's stores reach another \
              within a launch",
};

impl HypercubeMerge {
    /// Whether `hw` can merge this way.
    ///
    /// # Errors
    ///
    /// [`HYPERCUBE_CUBES_UNMET`] for the last arrival where one cube's stores do not reach another
    /// within a launch.
    pub fn admits(&self, hw: &Hardware) -> Result<(), Decline> {
        match self {
            Self::LastArrival if !hw.properties.features.device_memory_scope => {
                Err(HYPERCUBE_CUBES_UNMET)
            }
            Self::LastArrival | Self::SecondLaunch => Ok(()),
        }
    }

    /// The queries one plane merging this way holds: a box's of `microkernel` for the last
    /// arrival, one for a second launch.
    pub fn seq_q(&self, microkernel: &HypercubeAttentionMicrokernel) -> usize {
        match self {
            Self::LastArrival => microkernel.cube.seq_q(),
            Self::SecondLaunch => 1,
        }
    }

    /// What a launch merging this way keeps in the workspace for `problem`: `split_count` slots a
    /// query, and for the last arrival a counter for every box of `box_query_count` queries.
    pub fn slots(
        &self,
        problem: &AttentionRoutineProblem,
        split_count: usize,
        box_query_count: usize,
    ) -> AttentionWorkspaceSlots {
        match self {
            Self::LastArrival => {
                AttentionWorkspaceSlots::arriving(problem, split_count, box_query_count)
            }
            Self::SecondLaunch => AttentionWorkspaceSlots::Partials { split_count },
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
