use super::{
    ConvFlatten, ConvLaunch, ConvPartitioning, ConvPlacement, ConvProblem, ConvReduction,
    ConvTensors,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// A routine around a microkernel: it prepares a blueprint holding a [`ConvPlacement`] and
/// launches it on tensors.
///
/// A routine states how it places its microkernel and which kernel it dispatches; the launch
/// around those is written once, here.
///
/// # Assumptions
///
/// The `hw` of every function that takes one describes the device of the tensors' client.
///
/// # Guarantees
///
/// Every `Unsupported` decline of a launch is returned by `prepare_launch`,
/// `prepare_first_served_launch` or `bind_prepared`, before any kernel launches. `dispatch` reads
/// only its launch.
pub trait ConvRoutine: Routine<Problem = ConvProblem, Partitioning = ConvPartitioning> {
    /// Whether `settings` flatten the batch and the output positions into one dimension.
    fn flatten(_settings: &Self::Settings) -> ConvFlatten {
        ConvFlatten::Unflattened
    }

    /// The most pieces `settings` split a weight gradient's contraction into.
    fn splits(_settings: &Self::Settings) -> NonZeroUsize {
        NonZeroUsize::MIN
    }

    /// `problem` arranged as `settings` say: flattened, or split.
    fn arrange_problem(problem: ConvProblem, settings: &Self::Settings) -> ConvProblem {
        problem
            .with_flatten(Self::flatten(settings))
            .with_split(Self::splits(settings))
    }

    fn placement(blueprint: &Self::Blueprint) -> &ConvPlacement;

    /// Launch the kernel `launch`'s blueprint compiles over its binding.
    fn dispatch(launch: ConvLaunch<Self::Blueprint>);

    /// [`Self::dispatch`], then the sum of the partials where the contraction is split.
    ///
    /// # Errors
    ///
    /// A [`Decline::Broken`], where the sum breaks what it prepared.
    fn run(mut launch: ConvLaunch<Self::Blueprint>) -> Result<(), Decline> {
        let reduction = launch.take_reduction();
        Self::dispatch(launch);
        reduction.map_or(Ok(()), ConvReduction::launch)
    }

    /// The convolution `tensors` state, prepared for `hw` at `settings` and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why `hw` cannot run the convolution at these settings.
    fn prepare_launch(
        hw: &Hardware,
        tensors: ConvTensors,
        settings: &Self::Settings,
    ) -> Result<ConvLaunch<Self::Blueprint>, Decline> {
        let problem = Self::arrange_problem(tensors.problem(), settings);
        let (blueprint, grid) = Self::prepare(hw, &problem, settings)?;
        Self::bind_prepared(&problem, tensors, (blueprint, &grid))
    }

    /// The convolution `tensors` state, prepared at the first of the routine's own settings that
    /// prepares it on `hw` and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the last setting declines it where none serves.
    fn prepare_first_served_launch(
        hw: &Hardware,
        tensors: ConvTensors,
    ) -> Result<ConvLaunch<Self::Blueprint>, Decline> {
        let problem = tensors.problem();
        let (blueprint, grid) = Self::prepare_first_served(hw, &problem)?;
        Self::bind_prepared(&problem, tensors, (blueprint, &grid))
    }

    /// The `tensors` of `problem`, bound for the blueprint `grid` was prepared with.
    ///
    /// # Assumptions
    ///
    /// The blueprint and the grid come from preparing `problem`, and `tensors` state it, flattened
    /// as the blueprint was prepared. Every call on a grid and its clones states the same
    /// partitioning and space, and the grid's launcher was built for the client of the tensors
    /// being bound: a grid is kept for one client.
    ///
    /// # Errors
    ///
    /// A device that refuses a grid it admitted, or a width the binding cannot serve one of the
    /// operands at.
    fn bind_prepared(
        problem: &ConvProblem,
        tensors: ConvTensors,
        (blueprint, grid): (Self::Blueprint, &Grid),
    ) -> Result<ConvLaunch<Self::Blueprint>, Decline> {
        let element = tensors.out_element();
        let mut operands = tensors.into_operands();
        let (out, reduction) = match problem.split {
            Some(split) => {
                ConvReduction::new(&operands.client, operands.out, split.piece_count, element)
                    .map(|(partials, sum)| (partials, Some(sum)))?
            }
            None => (operands.out, None),
        };
        operands.out = out;
        let placement = Self::placement(&blueprint);
        let partitioning = &placement.partitioning;
        let roles = problem.roles();
        let launcher = grid.launcher(&operands.client, || {
            (partitioning.kernel(&roles), partitioning.space().clone())
        })?;
        ConvLaunch::bind::<Self>(launcher, operands, problem, blueprint)
            .map(|launch| launch.reduced_by(reduction))
    }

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
        Self::prepare_launch(hw, tensors, settings).and_then(Self::run)
    }

    /// The convolution `tensors` state, launched at the first of the routine's own settings that
    /// prepares it on `hw`.
    ///
    /// # Errors
    ///
    /// Why the last setting declines it where none serves.
    fn launch_first_served(hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        Self::prepare_first_served_launch(hw, tensors).and_then(Self::run)
    }
}
