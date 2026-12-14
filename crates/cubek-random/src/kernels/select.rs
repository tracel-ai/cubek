//! Which random routine fills an output, and at what settings.

use crate::kernels::{PlaneRandomRoutine, RandomKernel, RandomStrategy, UnitRandomRoutine};
use cubek_std::routine::Routine;
use cubek_std::{Hardware, UnitDispatch};

/// The kernel `strategy` runs on `hw`.
///
/// Where cubes spread over the device's workers, as on a GPU, the plane is the vector unit:
/// neighbouring lanes already store one contiguous stretch per draw, and the parallelism is the
/// grid. Where a core sweeps the units, as on a CPU runtime, two cores must never write the same
/// cache line, so each unit takes a run of its own.
pub fn select(strategy: RandomStrategy, hw: &Hardware) -> RandomKernel {
    match (strategy, hw.unit_dispatch()) {
        (RandomStrategy::Specific(kernel), _) => kernel,
        (RandomStrategy::Selected, UnitDispatch::Sweeping { .. }) => {
            RandomKernel::Unit(UnitRandomRoutine::settings(hw)[0])
        }
        (RandomStrategy::Selected, UnitDispatch::Spread) => {
            RandomKernel::Plane(PlaneRandomRoutine::settings(hw)[0])
        }
    }
}
