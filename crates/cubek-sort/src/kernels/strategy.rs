use crate::kernels::{SortTensors, UnitSortRoutine, UnitSortRoutineSettings, launch_sort_routine};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// How a sort picks its kernel: the routine the selector reads off the device, or one kernel named
/// outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SortStrategy {
    /// [`UnitSortRoutine`] at its default.
    #[default]
    Selected,
    /// Run exactly this kernel, for measuring it or holding it to another.
    Specific(SortKernel),
}

/// The sort kernels, each a routine at stated settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKernel {
    /// [`UnitSortRoutine`].
    Unit(UnitSortRoutineSettings),
}

impl SortKernel {
    /// `tensors` sorted by this kernel on `hw`.
    ///
    /// # Errors
    ///
    /// Why its routine cannot run the problem here.
    pub fn launch(&self, hw: &Hardware, tensors: &SortTensors) -> Result<(), Decline> {
        match self {
            Self::Unit(settings) => launch_sort_routine(&UnitSortRoutine, hw, tensors, settings),
        }
    }
}
