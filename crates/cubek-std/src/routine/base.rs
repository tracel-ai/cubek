use core::fmt::{Debug, Display};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tune::Work;

use crate::Hardware;
use crate::microkernel::{KernelEstimate, Microkernel};
use crate::routine::Grid;

/// What should hold of a plan its routine prepared, and a launch is [`Broken`](Decline::Broken)
/// without.
pub const ADMITTED_PLAN_RUNS: &str =
    "the selector admitted this plan, so the tile engine launches it and binds its operands";

/// What [`Routine::prepare_first_served`] declines with for a routine listing no
/// setting.
pub const ROUTINE_LISTS_NO_SETTING: Decline = Decline::DeviceLacks {
    why: "the routine lists no setting on this device",
};

/// The first of `attempts` that is `Ok`, the rest never run; where any attempt returns
/// [`Decline::Broken`], that decline is returned at once without trying later attempts; where none
/// serves, the last decline, or `none` where there are no attempts.
///
/// # Errors
///
/// The first [`Decline::Broken`], else the last decline, or `none`.
pub fn first_served<T>(
    attempts: impl IntoIterator<Item = Result<T, Decline>>,
    none: Decline,
) -> Result<T, Decline> {
    first_serving(attempts).map_err(|declined| declined.unwrap_or(none))
}

/// [`first_served`] over attempts that always hold a floor, whose decline is the answer where no
/// attempt serves.
///
/// # Assumptions
///
/// `attempts` holds at least one attempt.
///
/// # Errors
///
/// The first [`Decline::Broken`], else the last decline.
///
/// # Panics
///
/// Where `attempts` is empty, against its Assumption.
pub fn first_served_on_floor<T>(
    attempts: impl IntoIterator<Item = Result<T, Decline>>,
) -> Result<T, Decline> {
    first_serving(attempts)
        .map_err(|declined| declined.expect("attempts that hold a floor are never empty"))
}

/// The one loop of both: the first attempt that serves, stopping at once on [`Decline::Broken`],
/// else the last decline, `None` where there were no attempts.
fn first_serving<T>(
    attempts: impl IntoIterator<Item = Result<T, Decline>>,
) -> Result<T, Option<Decline>> {
    let mut declined = None;
    for attempt in attempts {
        match attempt {
            Ok(served) => return Ok(served),
            Err(broken) if broken.is_broken() => return Err(Some(broken)),
            Err(why) => declined = Some(why),
        }
    }
    Err(declined)
}

/// How a family prepares a kernel written around one microkernel: the settings worth measuring
/// on a device, the widths its operands bind at, and for a problem at one setting the Blueprint
/// and Grid of one launch, or a Decline, and what that launch is estimated to cost. Its
/// implementors are field-less markers, so its functions take no `self`.
///
/// # Assumptions
///
/// [`estimate`](Self::estimate) is handed a blueprint and a grid that [`prepare`](Self::prepare)
/// returned for its problem.
///
/// # Guarantees
///
/// [`prepare`](Self::prepare) reads nothing off the device and allocates nothing on it, and
/// returns the same answer for the same description of the device, problem and settings.
pub trait Routine {
    /// The problem, as the host describes it.
    type Problem: Debug + Clone + EstimatedProblem;
    /// The microkernel whose work items this routine tiles the problem into.
    type Microkernel: Microkernel;
    /// The knobs a measurement settles; hold the microkernel's.
    type Settings: Debug + Clone + Display;
    /// Every compile-time decision of a launch: the end result of [`prepare`](Self::prepare).
    type Blueprint: Debug + Clone + PartialEq;
    /// How it places its microkernel's work items over a problem, which its own code's accesses
    /// are read off.
    type Partitioning: Debug + Clone;

    /// The settings worth measuring on this device, the one a caller gets by default first.
    fn settings(hw: &Hardware) -> Vec<Self::Settings>;

    /// Enqueue what the accesses this routine's own code makes under `partitioning` require of
    /// the operands' widths, then hand `vectorization` to `microkernel` with what it is placed
    /// in: the pass walks down as the kernel does.
    fn vectorize(
        microkernel: &Self::Microkernel,
        partitioning: &Self::Partitioning,
        vectorization: &mut Vectorization<<Self::Microkernel as Microkernel>::Operand>,
    );

    /// The launch for `problem` on this device: the best candidate, placed and vectorized, and the
    /// grid it spawns.
    ///
    /// # Errors
    ///
    /// Why it cannot run here.
    fn prepare(
        hw: &Hardware,
        problem: &Self::Problem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline>;

    /// The launch for `problem` at the first of the routine's own [`settings`](Self::settings)
    /// that prepares one on this device: what a caller naming the routine and no setting runs. A
    /// setting whose step does not tile the problem declines, and a shallower one further down
    /// the list often serves it.
    ///
    /// # Errors
    ///
    /// The last setting's decline, where none serves; [`ROUTINE_LISTS_NO_SETTING`] where the
    /// routine lists none.
    fn prepare_first_served(
        hw: &Hardware,
        problem: &Self::Problem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        first_served(
            Self::settings(hw)
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// Set in `estimate` the parts this routine owns of the kernel `blueprint` and `grid` describe
    /// for `problem`, then hand `estimate` to its microkernel: the pass walks down as the kernel
    /// does, every component setting its own part.
    fn estimate(
        problem: &Self::Problem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    );
}

/// A problem whose kernels are estimated against it: it states its own demand.
///
/// # Guarantees
///
/// [`demand`](Self::demand) reads only the problem.
pub trait EstimatedProblem {
    /// What the problem asks for, whichever routine runs it.
    fn demand(&self) -> Work;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_served_propagates_broken_without_falling_back() {
        let broken = Decline::Broken {
            condition: "invariant holds",
            cause: None,
        };
        let attempts = [Err(broken.clone()), Ok(42usize)];
        assert_eq!(
            first_served(attempts, ROUTINE_LISTS_NO_SETTING),
            Err(broken)
        );
    }
}
