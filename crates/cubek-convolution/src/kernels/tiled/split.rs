use super::tensors::BatchParts;
use super::{ConvRoutineKind, ConvTensors};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// Parts a weight gradient is cut into at most.
const MAX_PART_COUNT: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// A weight gradient whose batch is cut into parts, each contracted by `routine` on cubes of its
/// own, and summed: a small gradient of many output positions, which has too few elements to deal
/// to a device's cubes, is dealt to them by its positions too.
///
/// # Guarantees
///
/// - A convolution that is not cut, whether for its pass, its groups, its batch or its size, is
///   launched whole by `routine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SplitWeightGrad {
    /// The routine contracting each part.
    pub routine: ConvRoutineKind,
    /// Output positions one part holds at least: fewer pay for partial gradients that keep no
    /// further cube busy.
    pub part_position_count: NonZeroUsize,
}

impl SplitWeightGrad {
    /// `tensors` launched on `hw`, cut where that keeps more cubes busy.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the routine or the sum declines the convolution on `hw`.
    pub fn launch_on(&self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        match BatchParts::of(&tensors, self.part_position_count, MAX_PART_COUNT) {
            Some(parts) => {
                (self.routine.launch_on(hw, parts.tensors.clone())).and_then(|()| parts.sum())
            }
            None => self.routine.launch_on(hw, tensors),
        }
    }
}

impl core::fmt::Display for SplitWeightGrad {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "split{}_{}", self.part_position_count, self.routine)
    }
}
