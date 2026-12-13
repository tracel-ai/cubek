//! What a caller can ask random for.

use crate::kernels::{
    PlaneRandomRoutine, PlaneRandomRoutineSettings, RandomTensor, UnitRandomRoutine,
    UnitRandomRoutineSettings, launch_random_routine,
};
use cubecl::prelude::LaunchArg;
use cubecl::tile::launch::Decline;
use cubek_microkernel::random::{Distribution, SeedsLaunch};
use cubek_std::Hardware;

/// How a draw picks its kernel: the routine the selector reads off the device, or one kernel named
/// outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RandomStrategy {
    /// [`PlaneRandomRoutine`] where cubes spread over the device's workers, [`UnitRandomRoutine`]
    /// where a core sweeps the units, each at its default.
    #[default]
    Selected,
    /// Run exactly this kernel, for measuring it or holding it to the other.
    Specific(RandomKernel),
}

/// The random kernels, each a routine at stated settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RandomKernel {
    /// [`PlaneRandomRoutine`].
    Plane(PlaneRandomRoutineSettings),
    /// [`UnitRandomRoutine`].
    Unit(UnitRandomRoutineSettings),
}

impl RandomKernel {
    /// `tensor` filled by this kernel on `hw` with draws of `D` at `args` off `seeds`.
    ///
    /// # Errors
    ///
    /// As [`launch_random_routine`].
    pub fn launch<D: Distribution>(
        &self,
        hw: &Hardware,
        tensor: &RandomTensor<D>,
        args: <D::Args as LaunchArg>::RuntimeArg,
        seeds: SeedsLaunch,
    ) -> Result<(), Decline> {
        match self {
            Self::Plane(settings) => launch_random_routine::<_, D>(
                &PlaneRandomRoutine,
                hw,
                tensor,
                settings,
                args,
                seeds,
            ),
            Self::Unit(settings) => {
                launch_random_routine::<_, D>(&UnitRandomRoutine, hw, tensor, settings, args, seeds)
            }
        }
    }
}
