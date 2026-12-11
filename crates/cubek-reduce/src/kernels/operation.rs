//! The top-level reduce operation ([`Reduce`]): built from a [`ReduceStrategy`], it validates the
//! call's Domain and delegates execution to the selected routine.

use crate::ReduceError;
use crate::kernels::{
    ReduceElements, ReduceExecutor, ReduceStrategy, ReduceTensors, ReduceWorkspace,
};
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubek_microkernel::reduce::ReduceOperation;

/// A reduction of one tensor along one axis, run by the kernel its strategy picks, with optional
/// caller-owned scratch for multi-cube split reductions.
///
/// # Assumptions
///
/// - The output buffers are disjoint from the input buffer and from each other.
///
/// # Guarantees
///
/// - Each output is written in the layout of the buffer its caller gives.
/// - Nothing is launched when the output has zero elements.
#[derive(Debug, Clone)]
pub struct Reduce {
    strategy: ReduceStrategy,
    workspace: Option<ReduceWorkspace>,
}

impl Reduce {
    /// Creates a reduction configured with `strategy` and no scratch workspace.
    pub fn new(strategy: ReduceStrategy) -> Self {
        Self {
            strategy,
            workspace: None,
        }
    }

    /// Attaches caller-owned `workspace` for multi-cube split reductions. The last-arrival
    /// hypercube declines when given fewer bytes than [`ReduceWorkspace::bytes_for`] specifies.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkspace`].
    pub fn with_workspace(&self, workspace: ReduceWorkspace) -> Self {
        Self {
            workspace: Some(workspace),
            ..self.clone()
        }
    }

    /// Reduces dimension `axis` of `input` into `output` by `operation`, in `elements`.
    /// `output` has `input`'s shape with `axis` set to `operation.written_per_row()`.
    ///
    /// # Errors
    ///
    /// [`ReduceError::InvalidAxis`], [`ReduceError::EmptyTopK`],
    /// [`ReduceError::ReduceAxisTooSmall`], [`ReduceError::MismatchOutputShape`], or
    /// [`ReduceError::Declined`] when the selected kernel cannot run the problem on `client`'s
    /// device (or raises [`Decline::Broken`](cubecl::tile::launch::Decline::Broken)).
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands and what the reduction computes, as a caller states them"
    )]
    pub fn execute(
        &self,
        client: &Client,
        input: TensorBinding,
        output: TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Result<(), ReduceError> {
        let tensors = ReduceTensors::new(client, input, output, axis, operation, elements)?;
        self.launch(tensors)
    }

    /// Reduces dimension `axis` of `input`, writing values to `values` in `elements.out` and
    /// their indices to `indices` in `index_element` from one launch. `Max`, `Min`, and `TopK`
    /// map to `ArgMax`, `ArgMin`, and `ArgTopK` with both halves written.
    ///
    /// # Errors
    ///
    /// [`ReduceError::IndicesUnsupported`], [`ReduceError::InvalidAxis`],
    /// [`ReduceError::EmptyTopK`], [`ReduceError::ReduceAxisTooSmall`],
    /// [`ReduceError::MismatchOutputShape`], [`ReduceError::MismatchIndicesShape`], or
    /// [`ReduceError::Declined`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands and what the reduction computes, as a caller states them"
    )]
    pub fn execute_with_indices(
        &self,
        client: &Client,
        input: TensorBinding,
        values: TensorBinding,
        indices: TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
        index_element: ElemType,
    ) -> Result<(), ReduceError> {
        let tensors = ReduceTensors::with_indices(
            client,
            input,
            values,
            indices,
            axis,
            operation,
            elements,
            index_element,
        )?;
        self.launch(tensors)
    }

    /// Reduces validated `tensors` with the configured strategy and optional workspace.
    ///
    /// # Errors
    ///
    /// [`ReduceError::Declined`] when the selected kernel cannot run the problem on this device
    /// or raises [`Decline::Broken`](cubecl::tile::launch::Decline::Broken).
    pub fn launch(&self, tensors: ReduceTensors) -> Result<(), ReduceError> {
        ReduceExecutor::execute(self.strategy, &self.workspace, tensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceKernel;
    use crate::kernels::testing::zeros;

    const ROW_COUNT: usize = 4;
    const ROW_VALUE_COUNT: usize = 8;
    const AXIS: usize = 1;
    const UNIT: Reduce = Reduce {
        strategy: ReduceStrategy::Specific(ReduceKernel::Unit),
        workspace: None,
    };

    fn zeros_and_outputs() -> [TensorBinding; 3] {
        let client = cubecl::test_device().client();
        [
            zeros(&client, &[ROW_COUNT, ROW_VALUE_COUNT]),
            zeros(&client, &[ROW_COUNT, 1]),
            zeros(&client, &[ROW_COUNT, 1]),
        ]
    }

    fn elements() -> ReduceElements {
        let f32 = f32::elem_type_native();
        ReduceElements::for_operation(ReduceOperation::Max, f32, None)
    }

    #[test]
    fn a_call_inside_the_domain_runs() {
        let [input, output, _] = zeros_and_outputs();
        let result = UNIT.execute(
            &cubecl::test_device().client(),
            input,
            output,
            AXIS,
            ReduceOperation::Max,
            elements(),
        );
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn a_call_outside_the_domain_errs() {
        let [input, output, _] = zeros_and_outputs();
        let result = UNIT.execute(
            &cubecl::test_device().client(),
            input,
            output,
            AXIS + 1,
            ReduceOperation::Max,
            elements(),
        );
        assert!(
            matches!(result, Err(ReduceError::InvalidAxis { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn a_call_with_indices_inside_the_domain_runs() {
        let [input, values, indices] = zeros_and_outputs();
        let result = UNIT.execute_with_indices(
            &cubecl::test_device().client(),
            input,
            values,
            indices,
            AXIS,
            ReduceOperation::Max,
            elements(),
            u32::elem_type_native(),
        );
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn a_call_with_indices_outside_the_domain_errs() {
        let [input, values, indices] = zeros_and_outputs();
        let result = UNIT.execute_with_indices(
            &cubecl::test_device().client(),
            input,
            values,
            indices,
            AXIS,
            ReduceOperation::Sum,
            elements(),
            u32::elem_type_native(),
        );
        assert!(
            matches!(result, Err(ReduceError::IndicesUnsupported { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn launch_with_empty_output_succeeds() {
        let tensors = ReduceTensors::zeros(&[0, ROW_VALUE_COUNT], AXIS, ReduceOperation::Sum);
        assert!(UNIT.launch(tensors).is_ok());
    }

    #[test]
    fn with_workspace_attaches_caller_scratch() {
        let client = cubecl::test_device().client();
        let workspace = ReduceWorkspace {
            partials: client.empty(64),
            partial_indices: client.empty(32),
            arrivals: client.empty(8),
        };
        let reduce = Reduce::new(ReduceStrategy::Heuristic).with_workspace(workspace);
        assert!(reduce.workspace.is_some());
    }
}
