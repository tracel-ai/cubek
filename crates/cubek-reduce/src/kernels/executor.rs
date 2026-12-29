//! Executes a reduction by strategy or pinned kernel ([`ReduceExecutor`]) through `cubek-compose`
//! canonical scope routines.

use crate::ReduceError;
use crate::kernels::{
    ReduceBinder, ReduceBinding, ReduceCandidate, ReduceKernel, ReduceRoutineProblem,
    ReduceSelector, ReduceStrategy, ReduceTensors, ReduceWorkspace,
};
use cubecl::prelude::LaunchArg;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, Buffered, Decline, StoredTileOperand, TileOperand, Unbound};
use cubecl::tile::{Geometry, Launcher, TileTensorLaunch};
use cubek_compose::{
    AtomicDestination, HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands, MicrokernelNode,
    PreparedLaunch, ReduceMicrokernel,
};
use cubek_std::Hardware;
use cubek_std::scope::Scope;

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
    /// Why the pinned kernel cannot run the problem on `hw`.
    pub fn execute_kernel(
        kernel: ReduceKernel,
        hw: &Hardware,
        tensors: &ReduceTensors,
    ) -> Result<(), Decline> {
        let prepared = ReduceCandidate::prepare_first_served(hw, tensors.problem(), kernel)?;
        Self::execute_dispatch(hw, tensors, &prepared)
    }

    /// Binds and launches a prepared unit, plane, cube, or last-arrival hypercube reduction over
    /// buffer operands.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where operand binding or launch preconditions fail.
    pub fn execute_prepared(
        tensors: &ReduceTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        let (launcher, binding) = ReduceBinder::bind(tensors, prepared)?;
        let input = binding.input.arg();
        let out = binding.out;
        let indices = binding.indices.map(Bound::arg);
        let workspace = binding.workspace;
        dispatch_buffered::<StoredTileOperand>(
            tensors.problem(),
            tensors.client(),
            &launcher,
            prepared,
            Some(input),
            None,
            out,
            indices,
            workspace,
        )
    }

    /// Binds and launches a prepared unit, plane, cube, or last-arrival hypercube reduction over
    /// a caller-bound input [`TileOperand`].
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where operand binding or launch preconditions fail.
    pub fn execute_prepared_unbound<I: TileOperand>(
        tensors: &ReduceTensors<Geometry>,
        prepared: &PreparedLaunch,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let (launcher, binding) = ReduceBinder::bind_unbound(tensors, prepared)?;
        let binding = binding.map_operands(input, |out| out);
        dispatch_buffered::<I>(
            tensors.problem(),
            tensors.client(),
            &launcher,
            prepared,
            None,
            Some(binding.input),
            binding.out,
            binding.indices.map(Bound::arg),
            binding.workspace,
        )
    }

    /// Sums `tensors` with the atomic hypercube after zeroing the output buffer. Both launches
    /// prepare and bind before either executes, so a decline leaves the output untouched.
    ///
    /// # Errors
    ///
    /// Why zeroing cannot run or either launch fails to bind.
    pub fn execute_zeroed_atomic(
        hw: &Hardware,
        tensors: &ReduceTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        let zero_prepared = ReduceCandidate::prepare_zero(hw, tensors.problem())?;
        let (zero_launcher, zero_out) = ReduceBinder::bind_out(tensors, &zero_prepared)?;
        let (launcher, binding) = ReduceBinder::bind(tensors, prepared)?;
        launch_zero(tensors, &zero_prepared, &zero_launcher, zero_out)?;
        launch_atomic::<_, StoredTileOperand>(
            tensors,
            prepared,
            &launcher,
            Some(binding.input.arg()),
            None,
            binding.out,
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
        prepared: &PreparedLaunch,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let zero_prepared = ReduceCandidate::prepare_zero(hw, tensors.problem())?;
        let (zero_launcher, zero_out) = ReduceBinder::bind_out(tensors, &zero_prepared)?;
        let (launcher, binding) = ReduceBinder::bind_unbound(tensors, prepared)?;
        let binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound> =
            binding.map_operands(input, |out| out);
        launch_zero(tensors, &zero_prepared, &zero_launcher, zero_out)?;
        launch_atomic::<_, I>(
            tensors,
            prepared,
            &launcher,
            None,
            Some(binding.input),
            binding.out,
        )
    }

    /// Returns whether `prepared` dispatches the atomic hypercube reduction microkernel.
    pub fn is_atomic_prepared(prepared: &PreparedLaunch) -> bool {
        matches!(
            prepared.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(
                _
            )))
        )
    }

    /// Dispatches `prepared` for `tensors`, zeroing outputs first when `prepared` uses atomics.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when prerequisite zeroing, binding, or execution declines.
    pub fn execute_dispatch(
        hw: &Hardware,
        tensors: &ReduceTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        match Self::is_atomic_prepared(prepared) {
            true => Self::execute_zeroed_atomic(hw, tensors, prepared),
            false => Self::execute_prepared(tensors, prepared),
        }
    }

    /// Dispatches `prepared` for unbound `tensors`, zeroing outputs first when `prepared` uses
    /// atomics.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when prerequisite zeroing, binding, or execution declines.
    pub fn execute_dispatch_unbound<I: TileOperand>(
        hw: &Hardware,
        tensors: &ReduceTensors<Geometry>,
        prepared: &PreparedLaunch,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        match Self::is_atomic_prepared(prepared) {
            true => Self::execute_zeroed_atomic_unbound::<I>(hw, tensors, prepared, input),
            false => Self::execute_prepared_unbound::<I>(tensors, prepared, input),
        }
    }
}

fn attach_workspace(workspace: &Option<ReduceWorkspace>, tensors: ReduceTensors) -> ReduceTensors {
    match workspace {
        Some(workspace) => tensors.with_workspace(workspace.clone()),
        None => tensors,
    }
}

fn launch_operands_for(
    problem: &ReduceRoutineProblem,
    launcher: &Launcher,
    prepared: &PreparedLaunch,
    operands: KernelOperandsLaunch,
) -> LaunchOperands {
    LaunchOperands {
        operands,
        partitioning: launcher.partitioning_arg(),
        elements: problem.compiled_compose_elements(),
        output_width_count: prepared.width(),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared buffered dispatch for buffer and unbound inputs across all scopes"
)]
fn dispatch_buffered<I: TileOperand>(
    problem: &ReduceRoutineProblem,
    client: &cubecl::client::Client,
    launcher: &Launcher,
    prepared: &PreparedLaunch,
    buffer_in: Option<TileTensorLaunch>,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: Bound,
    indices: Option<TileTensorLaunch>,
    workspace: Option<ReduceWorkspace>,
) -> Result<(), Decline> {
    if prepared.blueprint().scope() == Scope::Hypercube {
        let ws = ReduceBinder::bind_hypercube_workspace(launcher, problem, prepared, workspace)?;
        let operands = buffer_in.map_or_else(
            || KernelOperandsLaunch::two_u32_scalars(ws.part_count, ws.value_count),
            |input| {
                KernelOperandsLaunch::one_input_with_two_u32_scalars(
                    input,
                    ws.part_count,
                    ws.value_count,
                )
            },
        );
        return prepared.execute_hypercube::<Buffered, I>(
            client,
            launch_operands_for(problem, launcher, prepared, operands),
            unbound_in,
            (out, Write::Replace),
            HypercubeMergeArgs {
                aux_out0: indices,
                aux_out1: ws.partial_indices,
                slots: Some(ws.partials),
                arrivals: Some(ws.arrivals),
                raw_outputs: None,
            },
            None,
        );
    }
    let operands =
        buffer_in.map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
    prepared.execute_with_input::<Buffered, I>(
        client,
        launch_operands_for(problem, launcher, prepared, operands),
        unbound_in,
        (out, Write::Replace),
        indices,
        None,
    )
}

fn launch_zero<In>(
    tensors: &ReduceTensors<In>,
    zero_prepared: &PreparedLaunch,
    zero_launcher: &Launcher,
    zero_out: Bound,
) -> Result<(), Decline> {
    let elem = tensors.problem().elements.out;
    zero_prepared.execute::<Buffered>(
        tensors.client(),
        LaunchOperands {
            operands: KernelOperandsLaunch::empty(),
            partitioning: zero_launcher.partitioning_arg(),
            elements: [elem; 4],
            output_width_count: zero_prepared.width(),
        },
        (zero_out, Write::Replace),
        None,
    )
}

fn launch_atomic<In, I: TileOperand>(
    tensors: &ReduceTensors<In>,
    prepared: &PreparedLaunch,
    launcher: &Launcher,
    buffer_in: Option<TileTensorLaunch>,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: Bound,
) -> Result<(), Decline> {
    let operands =
        buffer_in.map_or_else(KernelOperandsLaunch::empty, KernelOperandsLaunch::one_input);
    prepared.execute_hypercube::<AtomicDestination, I>(
        tensors.client(),
        launch_operands_for(tensors.problem(), launcher, prepared, operands),
        unbound_in,
        out,
        HypercubeMergeArgs::empty(),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{
        ReduceScopeChecker, Reduction, arrivals_of, bound_back, given_workspace, launch_unbound,
        sum_of_long_rows, unbound_tensors,
    };
    use cubecl::CubeElement;
    use cubecl::client::Client;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::TensorBinding;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::metadata::Metadata;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_test_utils::{ScopeChecker, TestOutcome};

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

    fn launch_unit(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        ReduceExecutor::execute_kernel(ReduceKernel::Unit, hw, tensors)
    }

    fn launch_plane(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        ReduceExecutor::execute_kernel(ReduceKernel::PlaneShuffle, hw, tensors)
    }

    fn launch_cube(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        ReduceExecutor::execute_kernel(ReduceKernel::CubeStaged, hw, tensors)
    }

    fn launch_shortest_last_arrival(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let settings = ReduceCandidate::settings_for(hw, ReduceKernel::HypercubeLastArrival);
        let mut last = Err(cubek_std::routine::ROUTINE_LISTS_NO_SETTING);
        for setting in settings.into_iter().rev() {
            match PreparedLaunch::prepare_composable_with_workspace(
                hw,
                tensors.problem(),
                &setting,
                tensors.problem().workspace_policy(),
            ) {
                Ok(prepared) => return ReduceExecutor::execute_prepared(tensors, &prepared),
                Err(err) => last = Err(err),
            }
        }
        last
    }

    fn launch_unbound_unit(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        launch_unbound(ReduceKernel::Unit, client, input, out, reduction)
    }

    fn launch_unbound_plane(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        launch_unbound(ReduceKernel::PlaneShuffle, client, input, out, reduction)
    }

    fn launch_unbound_cube(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        launch_unbound(ReduceKernel::CubeStaged, client, input, out, reduction)
    }

    fn launch_unbound_last_arrival(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        launch_unbound(
            ReduceKernel::HypercubeLastArrival,
            client,
            input,
            out,
            reduction,
        )
    }

    mod unit_scope {
        use super::*;
        reduces_each_dim!(launch_unit, launch_unbound_unit);
        reduces_more_row_axes_than_the_grid_has!(launch_unit);
        reduces_with_indices!(launch_unit);
    }

    mod plane_scope {
        use super::*;
        reduces_each_dim!(launch_plane, launch_unbound_plane);
        reduces_more_row_axes_than_the_grid_has!(launch_plane);
        reduces_with_indices!(launch_plane);
    }

    mod cube_scope {
        use super::*;
        reduces_each_dim!(launch_cube, launch_unbound_cube);
        reduces_more_row_axes_than_the_grid_has!(launch_cube);
        reduces_with_indices!(launch_cube);
    }

    mod hypercube_last_arrival_scope {
        use super::*;

        #[test]
        fn a_launch_leaves_its_counters_at_zero() {
            let client = cubecl::test_device().client();
            let reduction = Reduction {
                shape: vec![2, 3, 5000],
                axis: 2,
                operation: ReduceOperation::Sum,
            };
            let workspace = given_workspace(&client, &reduction);
            let tensors =
                ReduceTensors::zeros(&reduction.shape, reduction.axis, reduction.operation)
                    .with_workspace(workspace.clone());
            let hw = Hardware::from_client(&client);
            if let Err(refused) = launch_shortest_last_arrival(&hw, &tensors) {
                return TestOutcome::refused(&reduction, &refused).enforce();
            }
            assert!(
                arrivals_of(&client, workspace)
                    .iter()
                    .all(|count| *count == 0)
            );
        }

        #[test]
        fn transposed_non_last_axis_with_unit_stride_reduces_correctly() {
            use crate::{ReduceElements, ReduceOutputMode};

            let client = cubecl::test_device().client();
            let hw = Hardware::from_client(&client);
            let shape = [5000usize, 4];
            let axis = 0;
            let f32_elem = ElemType::Float(FloatKind::F32);
            let elements = ReduceElements::for_operation(ReduceOperation::Sum, f32_elem, None);
            let bytes = ReduceWorkspace::bytes_for(
                &client,
                &shape,
                axis,
                ReduceOperation::Sum,
                elements,
                ReduceOutputMode::Single,
            );
            let workspace = ReduceWorkspace {
                partials: client.empty(bytes.partials_bytes.max(4) as usize),
                partial_indices: client.empty(bytes.partial_indices_bytes.max(4) as usize),
                arrivals: client.create_from_slice(u32::as_bytes(&vec![
                    0u32;
                    (bytes.arrivals_bytes
                        as usize
                        / 4)
                    .max(1)
                ])),
            };
            let mut host = vec![0.0f32; shape[0] * shape[1]];
            for col in 0..shape[1] {
                for row in 0..shape[0] {
                    host[col * shape[0] + row] = (col + 1) as f32;
                }
            }
            let mut input = TensorHandle::new(
                client.create_from_slice(f32::as_bytes(&host)),
                shape.to_vec(),
                vec![1, shape[0]],
                f32_elem,
            );
            input.metadata = Box::new(Metadata::new(shape.to_vec(), vec![1, shape[0]]));
            let out = TensorHandle::zeros(&client, vec![1, shape[1]], f32_elem);
            let tensors = ReduceTensors::new(
                &client,
                input.binding(),
                out.clone().binding(),
                axis,
                ReduceOperation::Sum,
                elements,
            )
            .expect("transposed reduce tensors")
            .with_workspace(workspace);
            if let Err(refused) = launch_shortest_last_arrival(&hw, &tensors) {
                return TestOutcome::refused(&"transposed hypercube sum", &refused).enforce();
            }
            let got_bytes = client.read_one(out.handle).expect("read reduced output");
            let got = f32::from_bytes(&got_bytes);
            for (col, &val) in got.iter().enumerate() {
                let expected = ((col + 1) * shape[0]) as f32;
                assert!(
                    (val - expected).abs() <= 1e-2,
                    "col {col}: {val} != {expected}"
                );
            }
        }

        mod along_the_contiguous_dim {
            use super::*;
            every_operation!(launch_shortest_last_arrival, [2, 3, 5000], 2);
        }

        mod across_the_contiguous_dim {
            use super::*;
            every_operation!(launch_shortest_last_arrival, [3, 2100, 4], 1);
        }

        mod rows_of_one_part {
            use super::*;
            every_operation!(launch_shortest_last_arrival, [2, 3, 5000], 1);
        }

        mod unbound {
            use super::*;
            unbound_operations!(launch_unbound_last_arrival, [2, 3, 5000], 2);
        }

        reduces_more_row_axes_than_the_grid_has!(launch_shortest_last_arrival);
        reduces_with_indices!(launch_shortest_last_arrival);
    }

    fn launch_zeroed(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        ReduceExecutor::execute_kernel(ReduceKernel::HypercubeAtomic, hw, tensors)
    }

    fn launch_zeroed_unbound(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        let tensors = unbound_tensors(
            ReduceKernel::HypercubeAtomic,
            client,
            &input,
            out,
            reduction,
        )?;
        let hw = Hardware::from_client(client);
        let prepared = ReduceCandidate::prepare_first_served(
            &hw,
            tensors.problem(),
            ReduceKernel::HypercubeAtomic,
        )?;
        ReduceExecutor::execute_zeroed_atomic_unbound::<StoredTileOperand>(
            &hw,
            &tensors,
            &prepared,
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
