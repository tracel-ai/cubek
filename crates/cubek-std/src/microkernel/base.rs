use core::fmt::{Debug, Display};
use cubecl::tile::launch::{Decline, Vectorization};

use crate::Hardware;
use crate::microkernel::{CubePlanes, KernelEstimate};

/// What one owner of a work item runs.
///
/// A value: the choice the hardware settled, sized by its settings, holding the microkernel it is
/// built from where it is built from one. Its scope is in its name.
pub trait Microkernel: Debug + Clone + PartialEq + Sized {
    /// What one owner is handed, as far as the choice of microkernel depends on it.
    type WorkItem: Debug + Clone;
    /// The knobs a measurement settles.
    type Settings: Debug + Clone + Display;
    /// How the family names its operands, for [`Vectorization`].
    type Operand: Debug + Copy + Eq;
    /// The part of the problem one cube covers, as much of it as this microkernel reads: `()` for
    /// one that reads only its own tiling. Where the cubes lie is its routine's placement.
    type CubeSpace: Debug + Clone;

    /// Why [`candidates`](Self::candidates) comes back empty on a device, when it does.
    const DECLINE: &'static str;

    /// The settings worth trying on this device, its default first: its own knobs, each setting
    /// holding the one option it picked of the microkernel it is built from. A routine built on it
    /// lists these, each at its own default, before it varies its own knobs; a microkernel built on
    /// it picks from them by name.
    fn settings(hw: &Hardware) -> Vec<Self::Settings>;

    /// Every microkernel this device can run `item` as, best first; empty where it can run none.
    ///
    /// An iterator, and one that allocates nothing: [`best`](Self::best) takes its first item on
    /// every `prepare`, so a list built to be read once would be built on every launch.
    fn candidates(
        hw: &Hardware,
        item: &Self::WorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self>;

    /// Whether this microkernel serves `item` on any device, and why not where it does not: what
    /// [`best`](Self::best) reports before [`refusal`](Self::refusal). Every item, where it can
    /// say nothing finer.
    ///
    /// # Errors
    ///
    /// The reason this microkernel serves no such item.
    fn admits(_item: &Self::WorkItem) -> Result<(), Decline> {
        Ok(())
    }

    /// Why [`candidates`](Self::candidates) comes back empty at `settings`: [`DECLINE`](Self::DECLINE),
    /// where no setting asks the device for something finer.
    fn decline(_settings: &Self::Settings) -> &'static str {
        Self::DECLINE
    }

    /// Why [`candidates`](Self::candidates) comes back empty for `item` at `settings` on `hw`:
    /// [`decline`](Self::decline)'s sentence, blaming nothing, where a microkernel tells no causes
    /// apart.
    fn refusal(_hw: &Hardware, _item: &Self::WorkItem, settings: &Self::Settings) -> Decline {
        Decline::Unserved {
            why: Self::decline(settings),
        }
    }

    /// [`decline`](Self::decline)'s sentence, as the device's lack where it commits to no plane
    /// width.
    fn plane_refusal(hw: &Hardware, settings: &Self::Settings) -> Decline {
        let why = Self::decline(settings);
        match hw.plane_dim() {
            Err(_) => Decline::DeviceLacks { why },
            Ok(_) => Decline::Unserved { why },
        }
    }

    /// [`plane_refusal`](Self::plane_refusal), as the device's lack also where `offered` says it
    /// has no matrix instruction for the item's elements.
    fn matrix_refusal(hw: &Hardware, settings: &Self::Settings, offered: bool) -> Decline {
        match offered {
            true => Self::plane_refusal(hw, settings),
            false => Decline::DeviceLacks {
                why: Self::decline(settings),
            },
        }
    }

    /// The best candidate.
    ///
    /// # Errors
    ///
    /// [`admits`](Self::admits)'s reason, then [`refusal`](Self::refusal)'s where this device runs
    /// none.
    fn best(
        hw: &Hardware,
        item: &Self::WorkItem,
        settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        Self::admits(item)?;
        Self::candidates(hw, item, settings)
            .next()
            .ok_or_else(|| Self::refusal(hw, item, settings))
    }

    /// Enqueue what the accesses this microkernel's own code makes to the tiles it is handed
    /// require of their widths, its cube covering `cube_space`, then hand
    /// `vectorization` to the microkernels it is built from. Where those tiles live is its
    /// walker's to know, not its own.
    fn vectorize(
        &self,
        cube_space: &Self::CubeSpace,
        vectorization: &mut Vectorization<Self::Operand>,
    );

    /// Set in `estimate` the parts this microkernel owns of a kernel running `item`, each of its
    /// cubes of `planes` covering `cube_space`, then hand `estimate` to the microkernel it is built from:
    /// the staging where it places the stage's reads, the work where its units hold it.
    ///
    /// # Assumptions
    ///
    /// - Any microkernel whose routine resolves it against a device and box has been resolved
    ///   before estimating.
    ///
    /// # Panics
    ///
    /// An implementation that requires resolution may panic if called on an unresolved
    /// microkernel.
    fn estimate(
        &self,
        item: &Self::WorkItem,
        cube_space: &Self::CubeSpace,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    );
}
