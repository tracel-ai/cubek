//! The operands of a reduction ([`ReduceTensors`]) and their bound form ([`ReduceBinding`]).

use crate::ReduceError;
use crate::kernels::{
    ReduceDomainValidator, ReduceElements, ReduceRoutineProblem, ReduceWorkspace,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tune::Work;
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::routine::EstimatedProblem;

#[cfg(test)]
use crate::kernels::testing::zeros;

/// Why an unbound reduction declines where its microkernel reads narrower lines than the caller's
/// input is stated at ([`ReduceTensors::unbound`]): the caller computes its lines whole.
pub const UNBOUND_LINES_NARROWER: Decline = Decline::FormatUnserved {
    why: "the microkernel reads narrower lines than the caller's input is stated at",
};

/// The input and the output of one reduction, and the problem they state: the input a buffer
/// ([`TensorBinding`]) or the geometry of an input the caller binds once the launch is prepared
/// ([`Geometry`], [`ReduceCandidate::launch_unbound`](crate::ReduceCandidate::launch_unbound)),
/// the output a buffer.
///
/// Both are read where they lie, at their own strides: each binds its axes onto the problem's
/// dimensions, so a reduction along any axis of a tensor of any rank binds without a copy.
#[derive(Clone)]
pub struct ReduceTensors<In = TensorBinding> {
    client: Client,
    input: In,
    out: TensorBinding,
    /// The indices written beside the values, of `out`'s shape at their own strides, where they
    /// are.
    indices: Option<TensorBinding>,
    /// The scratch the caller gave, where it gave any.
    workspace: Option<ReduceWorkspace>,
    problem: ReduceRoutineProblem,
}

impl<In> core::fmt::Debug for ReduceTensors<In> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ReduceTensors")
            .field("problem", &self.problem)
            .finish_non_exhaustive()
    }
}

impl<In> ReduceTensors<In> {
    /// The runtime client these tensors live on.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Whether the output holds no element, so a launch would have nothing to write and an empty
    /// input nothing to read.
    pub fn is_empty(&self) -> bool {
        self.problem.is_empty()
    }
}

impl<In> EstimatedProblem for ReduceTensors<In> {
    /// What the reduction these tensors state asks for, whichever routine runs it.
    fn demand(&self) -> Work {
        self.problem.demand()
    }
}

impl<In: Clone> ReduceTensors<In> {
    /// These tensors with `workspace`, the last-arrival hypercube's scratch, which declines
    /// them without one.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkspace`].
    pub fn with_workspace(&self, workspace: ReduceWorkspace) -> Self {
        Self {
            problem: ReduceRoutineProblem {
                workspace_capacity: Some(workspace.capacity_in(self.problem.elements.accumulator)),
                ..self.problem.clone()
            },
            workspace: Some(workspace),
            ..self.clone()
        }
    }
}

impl ReduceTensors<TensorBinding> {
    /// `out = operation(input)` along axis `axis`, checked against the reduction's Domain.
    ///
    /// # Errors
    ///
    /// [`ReduceError::InvalidAxis`], [`ReduceError::EmptyTopK`],
    /// [`ReduceError::ReduceAxisTooSmall`], or [`ReduceError::MismatchOutputShape`].
    pub fn new(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Result<Self, ReduceError> {
        ReduceDomainValidator::validate_axis(input.shape.len(), axis)?;
        ReduceDomainValidator::validate_shape(
            &input.shape,
            &out.shape,
            axis,
            operation.written_per_row(),
        )?;
        let problem = ReduceRoutineProblem::of_buffers(&input, &out, axis, operation, elements);
        Ok(Self {
            client: client.clone(),
            input,
            out,
            indices: None,
            workspace: None,
            problem,
        })
    }

    /// `values = operation(input)` along axis `axis`, and the indices of those values written to
    /// `indices` in `index_element` from one launch, each at its own strides. `Max`, `Min`, and
    /// `TopK` map to `ArgMax`, `ArgMin`, and `ArgTopK` with both halves written.
    ///
    /// # Errors
    ///
    /// [`ReduceError::IndicesUnsupported`], [`ReduceError::InvalidAxis`],
    /// [`ReduceError::EmptyTopK`], [`ReduceError::ReduceAxisTooSmall`],
    /// [`ReduceError::MismatchOutputShape`], or [`ReduceError::MismatchIndicesShape`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands and what the reduction computes, as a caller states them"
    )]
    pub fn with_indices(
        client: &Client,
        input: TensorBinding,
        values: TensorBinding,
        indices: TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
        index_element: ElemType,
    ) -> Result<Self, ReduceError> {
        let operation = ReduceDomainValidator::indexed_operation(operation)?;
        ReduceDomainValidator::validate_axis(input.shape.len(), axis)?;
        ReduceDomainValidator::validate_shape(
            &input.shape,
            &values.shape,
            axis,
            operation.written_per_row(),
        )?;
        ReduceDomainValidator::validate_indices_shape(&values.shape, &indices.shape)?;
        let problem = ReduceRoutineProblem::of_buffers(&input, &values, axis, operation, elements)
            .writing_indices(index_element, &indices);
        Ok(Self {
            client: client.clone(),
            input,
            out: values,
            indices: Some(indices),
            workspace: None,
            problem,
        })
    }
}

impl ReduceTensors<Geometry> {
    /// `out = operation(input)` along dim `axis`, the input laid out as `input` but bound by the
    /// caller once the launch is prepared and read at exactly `lane_count`: what a fused read
    /// stands for, whose lines the caller's code computes whole.
    ///
    /// # Assumptions
    ///
    /// - The caller binds an input laid out as `input`, read at exactly `lane_count`.
    ///
    /// # Errors
    ///
    /// [`ReduceError::InvalidAxis`], [`ReduceError::EmptyTopK`],
    /// [`ReduceError::ReduceAxisTooSmall`], [`ReduceError::MismatchOutputShape`], or
    /// [`ReduceError::InvalidUnboundLaneCount`].
    pub fn unbound(
        client: &Client,
        input: Geometry,
        lane_count: usize,
        out: TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Result<Self, ReduceError> {
        ReduceDomainValidator::validate_unbound_lane_count(lane_count)?;
        ReduceDomainValidator::validate_axis(input.shape().len(), axis)?;
        ReduceDomainValidator::validate_shape(
            input.shape(),
            &out.shape,
            axis,
            operation.written_per_row(),
        )?;
        let problem =
            ReduceRoutineProblem::of_unbound(&input, lane_count, &out, axis, operation, elements);
        Ok(Self {
            client: client.clone(),
            input,
            out,
            indices: None,
            workspace: None,
            problem,
        })
    }
}

impl<In> ReduceTensors<In> {
    pub(crate) fn problem(&self) -> &ReduceRoutineProblem {
        &self.problem
    }

    pub(crate) fn input(&self) -> &In {
        &self.input
    }

    pub(crate) fn out(&self) -> &TensorBinding {
        &self.out
    }

    pub(crate) fn indices(&self) -> Option<&TensorBinding> {
        self.indices.as_ref()
    }

    pub(crate) fn workspace(&self) -> Option<&ReduceWorkspace> {
        self.workspace.as_ref()
    }
}

impl ReduceTensors<Geometry> {
    /// The problem as the input's own geometry states it, its layout the geometry's rather than
    /// the lanes the caller binds it at.
    pub(crate) fn stated_problem(&self) -> ReduceRoutineProblem {
        self.problem.with_input_layout(&self.input)
    }
}

/// The operands of one launch: each a [`Bound`] buffer, an [`Unbound`](cubecl::tile::launch::Unbound)
/// spec the caller binds, or the launch argument either became.
pub struct ReduceBinding<In = Bound, Out = In> {
    pub input: In,
    pub out: Out,
    /// The indices beside the values, where the launch writes both.
    pub indices: Option<Bound>,
    pub workspace: Option<ReduceWorkspace>,
}

impl<In, Out> ReduceBinding<In, Out> {
    /// Transforms the input and output operands of this binding while preserving indices and
    /// workspace.
    pub fn map_operands<I, O>(
        self,
        input: impl FnOnce(In) -> I,
        out: impl FnOnce(Out) -> O,
    ) -> ReduceBinding<I, O> {
        ReduceBinding {
            input: input(self.input),
            out: out(self.out),
            indices: self.indices,
            workspace: self.workspace,
        }
    }
}

#[cfg(test)]
impl ReduceTensors {
    /// A tensor of `shape` in f32 reduced along `axis` by `operation` on the test device, holding
    /// zeros as its output does.
    pub(crate) fn zeros(shape: &[usize], axis: usize, operation: ReduceOperation) -> Self {
        let client = cubecl::test_device().client();
        let problem = ReduceRoutineProblem::dense(shape, axis, operation);
        let out_shape = problem.shape_with_reduced_count(operation.written_per_row());
        Self::new(
            &client,
            zeros(&client, shape),
            zeros(&client, &out_shape),
            axis,
            operation,
            problem.elements,
        )
        .expect("test helper constructs valid tensors")
    }
}

#[cfg(test)]
impl ReduceTensors<Geometry> {
    /// [`zeros`](ReduceTensors::zeros), its input a dense one the caller binds a value a line.
    pub(crate) fn unbound_zeros(shape: &[usize], axis: usize, operation: ReduceOperation) -> Self {
        let bound = ReduceTensors::zeros(shape, axis, operation);
        Self::unbound(
            &bound.client,
            Geometry::from(&bound.input),
            1,
            bound.out,
            axis,
            operation,
            bound.problem.elements,
        )
        .expect("test helper constructs valid unbound tensors")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{FloatKind, IntKind};
    use cubecl::tile::layout::ElemAlignment;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const INPUT_SHAPE: [usize; 2] = [4, 8];
    const VALUES_SHAPE: [usize; 2] = [4, 1];

    fn tensors_with_indices(
        operation: ReduceOperation,
        indices_shape: &[usize],
    ) -> Result<ReduceTensors, ReduceError> {
        let client = cubecl::test_device().client();
        ReduceTensors::with_indices(
            &client,
            zeros(&client, &INPUT_SHAPE),
            zeros(&client, &VALUES_SHAPE),
            zeros(&client, indices_shape),
            VALUES_SHAPE.len() - 1,
            operation,
            ReduceElements {
                input: F32,
                accumulator: F32,
                out: F32,
            },
            ElemType::Int(IntKind::I32),
        )
    }

    #[test]
    fn indices_beside_a_sum_return_domain_error() {
        let result = tensors_with_indices(ReduceOperation::Sum, &VALUES_SHAPE);
        assert!(matches!(
            result,
            Err(ReduceError::IndicesUnsupported { operation: "Sum" })
        ));
    }

    #[test]
    fn indices_of_another_shape_return_domain_error() {
        let result = tensors_with_indices(ReduceOperation::ArgMax, &[1, 4]);
        assert!(matches!(
            result,
            Err(ReduceError::MismatchIndicesShape { .. })
        ));
    }

    #[test]
    fn zero_unbound_lanes_return_domain_error() {
        let client = cubecl::test_device().client();
        let result = ReduceTensors::unbound(
            &client,
            Geometry::row_major(&INPUT_SHAPE),
            0,
            zeros(&client, &VALUES_SHAPE),
            1,
            ReduceOperation::Sum,
            ReduceElements::for_operation(ReduceOperation::Sum, F32, None),
        );
        assert!(matches!(result, Err(ReduceError::InvalidUnboundLaneCount)));
    }

    fn workspace() -> ReduceWorkspace {
        let client = cubecl::test_device().client();
        ReduceWorkspace {
            partials: client.empty(64),
            partial_indices: client.empty(32),
            arrivals: client.empty(8),
        }
    }

    #[test]
    fn tensors_given_a_workspace_record_capacity() {
        let tensors = ReduceTensors::zeros(&INPUT_SHAPE, 1, ReduceOperation::Sum);
        let given = tensors.with_workspace(workspace());
        assert_eq!(
            given.problem().workspace_capacity,
            Some(workspace().capacity_in(F32))
        );
    }

    #[test]
    fn an_unbound_input_states_its_own_alignment() {
        let tensors = ReduceTensors::unbound_zeros(&INPUT_SHAPE, 1, ReduceOperation::Sum);
        assert_eq!(
            tensors.stated_problem().input_layout.elem_alignment,
            ElemAlignment::dense_rows(INPUT_SHAPE[1])
        );
    }

    #[test]
    fn tensors_are_shown_by_the_problem_they_state() {
        let tensors = ReduceTensors::zeros(&INPUT_SHAPE, 1, ReduceOperation::Sum);
        let shown = format!("{tensors:?}");
        assert!(
            shown.contains(&format!("{:?}", tensors.problem())),
            "{shown}"
        );
    }

    #[test]
    fn empty_output_is_reported() {
        let tensors = ReduceTensors::zeros(&[0, 8], 1, ReduceOperation::Sum);
        assert!(tensors.is_empty());
    }
}
