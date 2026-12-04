//! What a strategy of this kind states ([`AttentionBackwardLaunch`]): the routines it launches,
//! one kernel each, in order.

use crate::kernels::{
    AttentionBackwardGradients, AttentionBackwardProblem, AttentionBackwardTensors,
};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// A strategy of the backward pass: routines launched in order, each one kernel, which together
/// write the three gradients. What a test, a benchmark row or an autotune candidate launches, as
/// attention's forward pass launches an `AttentionLaunch`.
///
/// What autotune races is a strategy at one of its settings. A setting holds each routine's, and
/// which routines run can depend on it: the strategy's blueprint holds one routine blueprint per
/// kernel it launches.
pub trait AttentionBackwardLaunch {
    /// The knobs a measurement settles: each routine's, and which routines run.
    type Settings: core::fmt::Debug + Clone + core::fmt::Display + PartialEq;
    /// Every routine's blueprint, in the order they launch.
    type Blueprint;

    /// The settings worth measuring on this device, the one a caller gets by default first.
    fn settings(&self, hw: &Hardware) -> Vec<Self::Settings>;

    /// The setting a caller gets by default: the first [`settings`](Self::settings) lists.
    fn lead(&self, hw: &Hardware) -> Self::Settings {
        self.settings(hw).swap_remove(0)
    }

    /// Every routine it launches, prepared for `problem` on this device.
    ///
    /// # Errors
    ///
    /// Why one of them cannot run here.
    fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &Self::Settings,
    ) -> Result<Self::Blueprint, Decline>;

    /// Launch every routine `blueprint` holds, in order, over `tensors`.
    ///
    /// # Assumptions
    ///
    /// `blueprint` is what [`prepare`](Self::prepare) gave for `tensors`' problem on their device.
    ///
    /// # Guarantees
    ///
    /// Where it errs, the routine that erred launched nothing, and the gradients hold what the
    /// routines before it wrote, which no caller reads until another dispatch writes them whole.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what a routine prepared.
    fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        blueprint: Self::Blueprint,
    ) -> Result<(), Decline>;

    /// The estimate of every launch `blueprint` holds for `problem`, in the order they launch,
    /// each stating its own demand: what a caller that measures the strategies ranks the setting
    /// by, the launches' times added up, before timing it.
    fn estimates(
        problem: &AttentionBackwardProblem,
        blueprint: &Self::Blueprint,
    ) -> Vec<KernelEstimate>;

    /// The gradients `tensors` state, launched on their client's device, prepared for `hw`.
    ///
    /// # Errors
    ///
    /// Why `hw` cannot run the backward pass at these settings.
    fn launch_on(
        &self,
        hw: &Hardware,
        tensors: AttentionBackwardTensors,
        settings: &Self::Settings,
    ) -> Result<AttentionBackwardGradients, Decline> {
        let blueprint = self.prepare(hw, &tensors.problem(), settings)?;
        self.dispatch(&tensors, blueprint)?;
        Ok(tensors.into_gradients())
    }
}

/// Each of `rings` with its products' fragments loaded none and one step ahead of each
/// instruction: a plane loading every step of a product's fragments before its first instruction
/// holds the whole head dim of both factors at once, which spills where the stages in flight take
/// registers of their own. A setting that spills nothing runs as fast or slower, so the race
/// keeps the whole load beside these.
pub(crate) fn fragments_ahead(rings: [Pipelining; 2]) -> impl Iterator<Item = Pipelining> {
    rings.into_iter().flat_map(|ring| {
        [0, 1].map(|steps_ahead| ring.with_fragments(FragmentLoads::Ahead { steps_ahead }))
    })
}
