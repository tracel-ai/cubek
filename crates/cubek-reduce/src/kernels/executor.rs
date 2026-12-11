//! Executes a reduction by strategy or pinned kernel ([`ReduceExecutor`]).

use crate::ReduceError;
use crate::kernels::{
    CubeStagedReduceRoutine, HypercubeAtomicReduceBlueprint, HypercubeAtomicReduceRoutine,
    HypercubeLastArrivalReduceRoutine, PlaneShuffleReduceRoutine, ReduceBinder, ReduceBinding,
    ReduceKernel, ReduceRoutine, ReduceSelector, ReduceStrategy, ReduceTensors, ReduceWorkspace,
    UnitDirectReduceRoutine, UnitDirectZeroReduceRoutine,
};
use cubecl::prelude::LaunchArg;
use cubecl::tile::launch::{Bound, Decline, StoredTileOperand, TileOperand, Unbound};
use cubecl::tile::{Geometry, Launcher};
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// Dispatches reductions according to a [`ReduceStrategy`] or a pinned [`ReduceKernel`].
pub struct ReduceExecutor;

impl ReduceExecutor {
    /// Reduces `tensors` by `strategy`, attaching `workspace` when provided and skipping launch
    /// when the output is empty.
    ///
    /// # Errors
    ///
    /// [`ReduceError::Declined`] where the selected kernel cannot run the problem on this device
    /// or breaks its preparation invariants.
    pub fn execute(
        strategy: ReduceStrategy,
        workspace: &Option<ReduceWorkspace>,
        tensors: ReduceTensors,
    ) -> Result<(), ReduceError> {
        if tensors.is_empty() {
            return Ok(());
        }
        let tensors = attach_workspace(workspace, tensors);
        let hw = Hardware::from_client(tensors.client());
        match strategy {
            ReduceStrategy::Heuristic => Ok(ReduceSelector::select(&hw, &tensors)?),
            ReduceStrategy::Specific(kernel) => Ok(Self::execute_kernel(kernel, &hw, &tensors)?),
        }
    }

    /// Reduces `tensors` with the pinned `kernel` on `hw`.
    ///
    /// # Errors
    ///
    /// Why the pinned routine cannot run the problem on `hw`.
    pub fn execute_kernel(
        kernel: ReduceKernel,
        hw: &Hardware,
        tensors: &ReduceTensors,
    ) -> Result<(), Decline> {
        match kernel {
            ReduceKernel::Unit => {
                Self::execute_first_served::<UnitDirectReduceRoutine>(hw, tensors)
            }
            ReduceKernel::PlaneShuffle => {
                Self::execute_first_served::<PlaneShuffleReduceRoutine>(hw, tensors)
            }
            ReduceKernel::CubeStaged => {
                Self::execute_first_served::<CubeStagedReduceRoutine>(hw, tensors)
            }
            ReduceKernel::HypercubeLastArrival => {
                Self::execute_first_served::<HypercubeLastArrivalReduceRoutine>(hw, tensors)
            }
            ReduceKernel::HypercubeAtomic => Self::execute_zeroed_atomic(
                hw,
                tensors,
                HypercubeAtomicReduceRoutine::prepare_first_served(hw, tensors.problem())?,
            ),
        }
    }

    /// Reduces `tensors` with the first setting of `R` that prepares on `hw`.
    ///
    /// # Errors
    ///
    /// Why no setting prepares `tensors`, or any [`Decline::Broken`] raised during preparation or
    /// launch.
    pub fn execute_first_served<R: ReduceRoutine>(
        hw: &Hardware,
        tensors: &ReduceTensors,
    ) -> Result<(), Decline> {
        let (blueprint, grid) = R::prepare_first_served(hw, tensors.problem())?;
        R::launch(tensors, blueprint, grid)
    }

    /// Sums `tensors` with the atomic hypercube after zeroing the output buffer. Both routines
    /// prepare and bind before either launches, so a decline leaves the output untouched.
    ///
    /// # Errors
    ///
    /// Why zeroing cannot run or either launch fails to bind.
    pub fn execute_zeroed_atomic(
        hw: &Hardware,
        tensors: &ReduceTensors,
        prepared: (HypercubeAtomicReduceBlueprint, Grid),
    ) -> Result<(), Decline> {
        let (zero_blueprint, zero_grid) =
            UnitDirectZeroReduceRoutine::prepare_first_served(hw, tensors.problem())?;
        let (blueprint, grid) = prepared;
        let (launcher, binding) = ReduceBinder::bind(tensors, &blueprint, &grid)?;
        let binding = binding.map_operands(Bound::arg, HypercubeAtomicReduceRoutine::out_arg);
        finish_zeroed_atomic::<_, StoredTileOperand>(
            tensors,
            (zero_blueprint, zero_grid),
            &launcher,
            binding,
            blueprint,
            grid,
        )
    }

    /// [`execute_zeroed_atomic`](Self::execute_zeroed_atomic) for an unbound input built by
    /// `input`.
    ///
    /// # Errors
    ///
    /// As [`execute_zeroed_atomic`](Self::execute_zeroed_atomic).
    pub fn execute_zeroed_atomic_unbound<I: TileOperand>(
        hw: &Hardware,
        tensors: &ReduceTensors<Geometry>,
        prepared: (HypercubeAtomicReduceBlueprint, Grid),
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let (zero_blueprint, zero_grid) =
            UnitDirectZeroReduceRoutine::prepare_first_served(hw, tensors.problem())?;
        let (blueprint, grid) = prepared;
        let (launcher, binding) = ReduceBinder::bind_unbound(tensors, &blueprint, &grid)?;
        let binding = binding.map_operands(input, HypercubeAtomicReduceRoutine::out_arg);
        finish_zeroed_atomic::<_, I>(
            tensors,
            (zero_blueprint, zero_grid),
            &launcher,
            binding,
            blueprint,
            grid,
        )
    }
}

fn attach_workspace(workspace: &Option<ReduceWorkspace>, tensors: ReduceTensors) -> ReduceTensors {
    match workspace {
        Some(workspace) => tensors.with_workspace(workspace.clone()),
        None => tensors,
    }
}

fn finish_zeroed_atomic<In, I: TileOperand>(
    tensors: &ReduceTensors<In>,
    zero_prepared: (crate::kernels::UnitDirectZeroReduceBlueprint, Grid),
    launcher: &Launcher,
    binding: ReduceBinding<
        <I::Arg as LaunchArg>::RuntimeArg,
        <HypercubeAtomicReduceRoutine as ReduceRoutine>::Out,
    >,
    blueprint: HypercubeAtomicReduceBlueprint,
    grid: Grid,
) -> Result<(), Decline> {
    let (zero_blueprint, zero_grid) = zero_prepared;
    UnitDirectZeroReduceRoutine::launch(tensors, zero_blueprint, zero_grid)?;
    HypercubeAtomicReduceRoutine::dispatch_carrier::<I>(
        tensors.problem(),
        tensors.client(),
        launcher,
        binding,
        blueprint,
        grid,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{
        ReduceScopeChecker, Reduction, bound_back, sum_of_long_rows, unbound_tensors,
    };
    use cubecl::client::Client;
    use cubecl::prelude::TensorBinding;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_test_utils::ScopeChecker;

    fn execute_by(strategy: ReduceStrategy) -> Result<(), ReduceError> {
        let tensors = ReduceTensors::zeros(&[4, 300], 1, ReduceOperation::Max);
        ReduceExecutor::execute(strategy, &None, tensors)
    }

    #[test]
    fn heuristic_launches() {
        assert!(execute_by(ReduceStrategy::Heuristic).is_ok());
    }

    #[test]
    fn a_pinned_kernel_declines_what_it_does_not_run() {
        let launched = execute_by(ReduceStrategy::Specific(ReduceKernel::HypercubeAtomic));
        assert!(
            matches!(launched, Err(ReduceError::Declined(_))),
            "{launched:?}"
        );
    }

    #[test]
    fn empty_tensors_execute_as_a_no_op() {
        let tensors = ReduceTensors::zeros(&[0, 16], 1, ReduceOperation::Max);
        let result = ReduceExecutor::execute(
            ReduceStrategy::Specific(ReduceKernel::HypercubeAtomic),
            &None,
            tensors,
        );
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn execute_attaches_workspace_when_provided() {
        let client = cubecl::test_device().client();
        let workspace = ReduceWorkspace {
            partials: client.empty(4096),
            partial_indices: client.empty(4096),
            arrivals: client.empty(64),
        };
        let tensors = ReduceTensors::zeros(&[4, 300], 1, ReduceOperation::Sum);
        let result = ReduceExecutor::execute(ReduceStrategy::Heuristic, &Some(workspace), tensors);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn pinned_unit_executes_a_sum() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceExecutor::execute_kernel(ReduceKernel::Unit, hw, tensors)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn pinned_plane_shuffle_executes_a_sum() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceExecutor::execute_kernel(ReduceKernel::PlaneShuffle, hw, tensors)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn pinned_cube_staged_executes_a_sum() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceExecutor::execute_kernel(ReduceKernel::CubeStaged, hw, tensors)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn pinned_hypercube_last_arrival_executes_a_sum() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceExecutor::execute_kernel(ReduceKernel::HypercubeLastArrival, hw, tensors)
        })
        .check([sum_of_long_rows()]);
    }

    fn launch_zeroed(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let prepared = HypercubeAtomicReduceRoutine::prepare_first_served(hw, tensors.problem())?;
        ReduceExecutor::execute_zeroed_atomic(hw, tensors, prepared)
    }

    fn launch_zeroed_unbound(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        let tensors =
            unbound_tensors::<HypercubeAtomicReduceRoutine>(client, &input, out, reduction)?;
        let hw = Hardware::from_client(client);
        let prepared = HypercubeAtomicReduceRoutine::prepare_first_served(&hw, tensors.problem())?;
        ReduceExecutor::execute_zeroed_atomic_unbound::<StoredTileOperand>(
            &hw,
            &tensors,
            prepared,
            bound_back(input),
        )
    }

    #[test]
    fn the_atomic_hypercube_sums_into_a_zeroed_output() {
        ReduceScopeChecker::buffers(launch_zeroed).check([sum_of_long_rows()]);
    }

    #[test]
    fn the_atomic_hypercube_sums_an_unbound_input_into_a_zeroed_output() {
        ReduceScopeChecker::unbound(launch_zeroed_unbound).check([sum_of_long_rows()]);
    }
}
