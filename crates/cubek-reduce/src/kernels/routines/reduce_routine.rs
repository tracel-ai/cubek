//! The trait every reduce routine implements: how it launches what it prepared.

#[cfg(test)]
use crate::kernels::{LaneCountLimits, ReducePlanner};
use crate::kernels::{
    ReduceBinder, ReduceBinding, ReduceBlueprint, ReduceRoutineProblem, ReduceTensors,
};
use cubecl::client::Client;
use cubecl::prelude::LaunchArg;
#[cfg(test)]
use cubecl::tile::launch::Vectorization;
use cubecl::tile::launch::{Bound, Decline, StoredTileOperand, TileOperand, Unbound};
use cubecl::tile::{Geometry, Launcher};
#[cfg(test)]
use cubek_microkernel::reduce::ReduceOperand;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
#[cfg(test)]
use cubek_std::Hardware;
#[cfg(test)]
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{Grid, Routine};

/// A reduce routine: it prepares a [`ReduceBlueprint`] for its microkernel and launches it on
/// tensors.
///
/// A reduce routine's own code reads nothing: every access is its microkernel's, so its
/// `vectorize` hands the whole pass to the microkernel, whatever its placement.
///
/// # Assumptions
///
/// - Every `blueprint` and `grid` passed to [`dispatch`](Self::dispatch),
///   [`launch`](Self::launch), or [`launch_unbound`](Self::launch_unbound) came from
///   `Self::prepare` for the same `problem` on the target client's device.
/// - `launcher` and `binding` passed to [`dispatch`](Self::dispatch) were built for that
///   `blueprint` and `grid`.
///
/// # Guarantees
///
/// - Returning [`Err(Decline::Broken { .. })`](Decline::Broken) launches nothing on the device.
pub trait ReduceRoutine: Routine<Problem = ReduceRoutineProblem, Partitioning = ()>
where
    Self: Routine<Blueprint = ReduceBlueprint<<Self as Routine>::Microkernel>>,
{
    /// The routine's prefix in kebab case, which names its tunables (`"cube-staged-reduce"`).
    const NAME: &'static str;

    /// The argument its kernel writes the output through.
    type Out;

    /// `out`, the output as the launch binds it, as that argument.
    fn out_arg(out: Bound) -> Self::Out;

    /// Launch the kernel `blueprint` compiles for `problem`, on `grid`, accumulating into `F`'s
    /// carrier, its input served as `I` serves it, from the arguments `binding` holds, bound
    /// through `launcher`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the launch breaks what `prepare` claimed of it, nothing launched.
    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Self::Out>,
        blueprint: ReduceBlueprint<Self::Microkernel>,
        grid: Grid,
    ) -> Result<(), Decline>;

    /// The lanes `problem`'s input binds at on `hw` under `limits` and `microkernel`'s
    /// requirements ([`ReducePlanner::plan_lane_count`]).
    ///
    /// # Errors
    ///
    /// As [`ReducePlanner::plan_lane_count`].
    #[cfg(test)]
    fn lane_count(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        microkernel: &Self::Microkernel,
        limits: LaneCountLimits,
    ) -> Result<usize, Decline>
    where
        Self::Microkernel: Microkernel<Operand = ReduceOperand>,
    {
        let mut vectorization = Vectorization::new();
        Self::vectorize(microkernel, &(), &mut vectorization);
        ReducePlanner::plan_lane_count(hw, problem, vectorization, limits)
    }

    /// [`dispatch`](Self::dispatch) into the carrier `problem`'s operation accumulates into.
    ///
    /// # Errors
    ///
    /// As [`dispatch`](Self::dispatch).
    fn dispatch_carrier<I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Self::Out>,
        blueprint: ReduceBlueprint<Self::Microkernel>,
        grid: Grid,
    ) -> Result<(), Decline> {
        match problem.operation.carrier() {
            ReduceCarrier::Values => Self::dispatch::<ValuesReduceCarrierFamily, I>(
                problem, client, launcher, binding, blueprint, grid,
            ),
            ReduceCarrier::Indexed => Self::dispatch::<IndexedReduceCarrierFamily, I>(
                problem, client, launcher, binding, blueprint, grid,
            ),
            ReduceCarrier::TopK { .. } => Self::dispatch::<TopKReduceCarrierFamily, I>(
                problem, client, launcher, binding, blueprint, grid,
            ),
            ReduceCarrier::TopValues { .. } => Self::dispatch::<TopValuesReduceCarrierFamily, I>(
                problem, client, launcher, binding, blueprint, grid,
            ),
        }
    }

    /// `tensors` bound as `blueprint` states them and reduced on `grid`.
    ///
    /// # Errors
    ///
    /// As [`dispatch`](Self::dispatch).
    fn launch(
        tensors: &ReduceTensors,
        blueprint: ReduceBlueprint<Self::Microkernel>,
        grid: Grid,
    ) -> Result<(), Decline> {
        let (launcher, binding) = ReduceBinder::bind(tensors, &blueprint, &grid)?;
        Self::dispatch_carrier::<StoredTileOperand>(
            tensors.problem(),
            tensors.client(),
            &launcher,
            binding.map_operands(Bound::arg, Self::out_arg),
            blueprint,
            grid,
        )
    }

    /// `tensors`, whose input the caller binds, reduced on `grid` as `blueprint` states it: `input`
    /// builds the input's argument from the spec and geometry the launch derived for it, served as
    /// `I` serves it.
    ///
    /// # Errors
    ///
    /// As [`dispatch`](Self::dispatch).
    fn launch_unbound<I: TileOperand>(
        tensors: &ReduceTensors<Geometry>,
        blueprint: ReduceBlueprint<Self::Microkernel>,
        grid: Grid,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let (launcher, binding) = ReduceBinder::bind_unbound(tensors, &blueprint, &grid)?;
        Self::dispatch_carrier::<I>(
            tensors.problem(),
            tensors.client(),
            &launcher,
            binding.map_operands(input, Self::out_arg),
            blueprint,
            grid,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{BufferLaunch, UnboundLaunch, launch_unbound};
    use crate::kernels::{ReduceExecutor, UnitDirectReduceRoutine};
    use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
    use cubek_std::devices;

    #[test]
    fn the_widest_line_bounds_the_lanes() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(
            &[4, 4096],
            1,
            cubek_microkernel::reduce::ReduceOperation::Sum,
        );
        let settings = UnitDirectReduceMicrokernel::settings(&hw)[0];
        let microkernel = UnitDirectReduceMicrokernel::best(&hw, &problem.work_item(), &settings)
            .expect("the unit microkernel runs everywhere");
        let lane_count = UnitDirectReduceRoutine::lane_count(
            &hw,
            &problem,
            &microkernel,
            LaneCountLimits {
                widest_line: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(lane_count, Ok(1));
    }

    const LAUNCH: BufferLaunch = ReduceExecutor::execute_first_served::<UnitDirectReduceRoutine>;
    const UNBOUND: UnboundLaunch = launch_unbound::<UnitDirectReduceRoutine>;

    mod launch {
        use super::*;
        reduction_tests!(buffers, LAUNCH, [9, 7], 1, [
            values: ReduceOperation::Sum,
            indexed: ReduceOperation::ArgMax,
            top_k: ReduceOperation::ArgTopK { k: 2 },
            top_values: ReduceOperation::TopK { k: 2 },
        ]);
    }

    mod launch_unbound_input {
        use super::*;
        reduction_tests!(unbound, UNBOUND, [9, 7], 1, [
            values: ReduceOperation::Sum,
        ]);
    }
}
