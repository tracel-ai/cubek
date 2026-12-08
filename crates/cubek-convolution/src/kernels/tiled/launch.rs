use super::{ConvBinding, ConvFlatten, ConvPartitioning, ConvPlacement, ConvProblem, ConvTensors};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// A routine around a microkernel: it prepares a blueprint holding a [`ConvPlacement`] and
/// launches it on tensors.
///
/// A routine states how it places its microkernel and which kernel it dispatches; the launch
/// around those is written once, here.
pub trait ConvRoutine: Routine<Problem = ConvProblem, Partitioning = ConvPartitioning> {
    /// Whether `settings` flatten the batch and the output positions into one dimension.
    fn flatten(_settings: &Self::Settings) -> ConvFlatten {
        ConvFlatten::Unflattened
    }

    /// The placement `blueprint` holds.
    fn placement(blueprint: &Self::Blueprint) -> &ConvPlacement;

    /// Launch the kernel `blueprint` compiles over `binding`.
    fn dispatch(binding: ConvBinding, blueprint: &Self::Blueprint);

    /// The convolution `tensors` state, prepared for `hw` at `settings` and launched on their
    /// client's device.
    ///
    /// # Errors
    ///
    /// Why `hw` cannot run the convolution at these settings.
    fn launch_on(
        hw: &Hardware,
        tensors: ConvTensors,
        settings: &Self::Settings,
    ) -> Result<(), Decline> {
        let problem = tensors.problem().with_flatten(Self::flatten(settings))?;
        let prepared = Self::prepare(hw, &problem, settings)?;
        Self::launch_prepared(&problem, tensors, prepared)
    }

    /// The convolution `tensors` state, launched at the first of the routine's own settings that
    /// prepares it on `hw`.
    ///
    /// # Errors
    ///
    /// Why the last setting declines it where none serves.
    fn launch_first_served(hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        let problem = tensors.problem();
        let prepared = Self::prepare_first_served(hw, &problem)?;
        Self::launch_prepared(&problem, tensors, prepared)
    }

    /// The convolution `tensors` state of `problem`, launched as `prepared` places it.
    ///
    /// # Errors
    ///
    /// A width the binding cannot serve one of the operands at.
    fn launch_prepared(
        problem: &ConvProblem,
        tensors: ConvTensors,
        (blueprint, grid): (Self::Blueprint, Grid),
    ) -> Result<(), Decline> {
        let binding = tensors.bind(problem, Self::placement(&blueprint), &grid)?;
        Self::dispatch(binding, &blueprint);
        Ok(())
    }
}
