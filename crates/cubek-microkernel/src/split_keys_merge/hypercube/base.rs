mod microkernel;

use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;

/// The merge of a box of queries whose keys several cubes of one launch split: each cube counts
/// itself in at the box once its partial is stored, and the last to count merges every cube's
/// slots into the output with its plane merge, then leaves the box's counter at zero. No cube waits
/// on another.
///
/// # Assumptions
///
/// - One cube's stores reach another within the launch ([`runs_on`](Self::runs_on)).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeSplitKeysMergeMicrokernel {
    #[cube(comptime)]
    plane: PlaneSplitKeysMergeMicrokernel,
}

impl HypercubeSplitKeysMergeMicrokernel {
    /// What the merge declines on a device where one cube's stores do not reach another within a
    /// launch: the last cube of a box reads what the others stored.
    pub const CUBES_UNMET: Decline = Decline::Unserved {
        why: "the hypercube split-keys merge needs one cube's stores to reach another within a \
              launch (`device_memory_scope`)",
    };

    /// The merge of the cubes' slots by `plane`, its splits the cubes sharing a box and its
    /// queries a box's.
    #[cfg(feature = "testing")]
    pub fn from_plane(plane: PlaneSplitKeysMergeMicrokernel) -> Self {
        Self { plane }
    }

    /// The merge of `cubes` cubes' slots by a plane merge of `plane`'s units and value dim, each
    /// merging plane holding `queries` queries.
    pub fn over_cubes(
        plane: PlaneSplitKeysMergeMicrokernel,
        cubes: NonZeroUsize,
        queries: NonZeroUsize,
    ) -> Self {
        let plane =
            PlaneSplitKeysMergeMicrokernel::new(plane.units(), plane.val_dim(), cubes, queries);
        Self { plane }
    }

    /// The plane merge the last cube of a box runs.
    pub fn plane(&self) -> PlaneSplitKeysMergeMicrokernel {
        self.plane
    }

    /// Whether `hw` runs the merge.
    ///
    /// # Errors
    ///
    /// [`CUBES_UNMET`](Self::CUBES_UNMET) where one cube's stores do not reach another within a
    /// launch.
    pub fn runs_on(hw: &Hardware) -> Result<(), Decline> {
        match hw.properties.features.device_memory_scope {
            true => Ok(()),
            false => Err(Self::CUBES_UNMET),
        }
    }
}

#[cube]
impl HypercubeSplitKeysMergeMicrokernel {
    /// The cube that stored its partial of `slot_box`'s queries counting itself in at the box, and
    /// the last of the box's `active_cubes` cubes to count merging slots `0..active_cubes` into
    /// `out`, and into `logsumexp` where the caller asks for it, across its planes, each a strided
    /// share of the box's queries. Where there are `sinks`, one logit a query with no value laid
    /// out as `logsumexp`, the last cube's merge takes each in once. Run by the whole cube; its
    /// barriers span the cube, and its storage fences order the cubes' stores at device scope.
    ///
    /// # Assumptions
    ///
    /// - `1 <= active_cubes`, at most the plane merge's splits, the same on every cube of the box,
    ///   and exactly that many cubes call it after storing slots `0..active_cubes`.
    /// - `arrivals` holds one counter for each box, `slot_box.head_index` times the boxes along the
    ///   queries plus the box's place along them, zero before the launch.
    /// - The cube holds whole planes of the plane merge's units.
    ///
    /// # Guarantees
    ///
    /// - With one active cube, `arrivals` is untouched and the cube merges slot `0`.
    /// - Otherwise the last cube to arrive merges the box and leaves its counter at zero.
    #[allow(clippy::too_many_arguments)]
    pub fn merge<EA: Float, E: Float, N: Size>(
        &self,
        slot_box: &SlotBox,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        out: &mut Tensor<E>,
        logsumexp: ComptimeOption<&mut Tensor<EA>>,
        sinks: &ComptimeOption<&Tensor<EA>>,
        arrivals: &[Atomic<u32>],
        active_cubes: usize,
    ) {
        microkernel::hypercube_split_keys_merge_microkernel::<EA, E, N>(
            slot_box,
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            sinks,
            arrivals,
            active_cubes,
            comptime!(HypercubeSplitKeysMergeMicrokernel { plane: self.plane }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    /// A device whose atomics stop below device scope declines the merge; one that reaches it runs
    /// it.
    #[test]
    fn hypercube_merge_declines_without_device_scope() {
        let mut unmet = devices::h100();
        devices::features(&mut unmet).device_memory_scope = false;
        assert_eq!(
            HypercubeSplitKeysMergeMicrokernel::runs_on(&unmet),
            Err(HypercubeSplitKeysMergeMicrokernel::CUBES_UNMET)
        );
        let mut met = devices::h100();
        devices::features(&mut met).device_memory_scope = true;
        assert_eq!(HypercubeSplitKeysMergeMicrokernel::runs_on(&met), Ok(()));
    }
}
