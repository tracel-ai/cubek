//! Executes a benchmark strategy or CPU reference on a shared seeded input and returns both values
//! and optional indices ([`ReduceOutputPair`]).

use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl::{client::Client, prelude::*};
use cubek_test_utils::{
    ExecutionOutcome, HostData, HostDataType, HostDataVec, Progress, TestInput,
};

use crate::eval::benchmarks::problem::{ReduceBenchKind, ReduceProblem};
use crate::eval::cpu_reference::{ReduceReferenceEvaluator, output_shape_for};
use crate::eval::workspace::ReduceWorkspaceAllocator;
use crate::kernels::{self, ReduceElements, ReduceOutputMode, ReduceStrategy, ReduceWorkspace};
use crate::{ReduceError, ReduceOperation};

/// Outputs written by a benchmarked reduction: primary values (or indices for `Arg*` in single
/// mode) and optional indices written beside them in `TwoLaunch` or `Fused` mode.
#[derive(Debug, Clone)]
pub struct ReduceOutputPair {
    pub values: HostData,
    pub indices: Option<HostData>,
}

impl ReduceOutputPair {
    /// Packs this pair into a single [`HostData`] for single-output correctness interfaces:
    /// returns `self.values` directly when `self.indices` is `None`, or stacks `[values, indices]`
    /// along a leading dimension of extent 2 when both are present.
    pub fn into_stacked_host_data(self) -> HostData {
        let Some(indices) = self.indices else {
            return self.values;
        };
        let (HostDataVec::F32(mut values_vec), HostDataVec::F32(indices_vec)) =
            (self.values.data, indices.data)
        else {
            unreachable!("benchmark outputs are read back as f32 host data");
        };
        values_vec.extend(indices_vec);
        let mut shape = Vec::with_capacity(self.values.shape.len() + 1);
        shape.push(2);
        shape.extend(self.values.shape.iter().copied());
        HostData::row_major(HostDataVec::F32(values_vec), Shape::from(shape))
    }
}

/// The bits a comparison runs on: the kernel launch and the CPU reference each build their input
/// from this alone, so the two see the same values.
#[derive(Clone, Copy)]
pub struct ReduceInput {
    pub dtype: ElemType,
    pub values: ReduceValues,
}

/// Where a comparison's input values come from.
#[derive(Clone, Copy)]
pub enum ReduceValues {
    /// Uniform over `[-1, 1]`, drawn from this seed.
    Uniform(u64),
    /// An evenly spaced ramp over `[-1, 1)`, distributed by an odd stride so no run of the tensor
    /// is sorted. Every value stays distinct down to f16.
    Ramp,
}

const UNIFORM_LOW: f32 = -1.0;
const UNIFORM_HIGH: f32 = 1.0;

/// Ramp steps f16 still resolves apart: the ramp spans 2.0 and f16 separates neighbours by 2^-11
/// just below 1.0.
pub const RAMP_MAX_ELEM_COUNT: usize = 2048;

/// Odd, so it visits every slot of a power-of-two length.
const RAMP_STRIDE_ELEM_COUNT: usize = 1103;

impl ReduceInput {
    pub fn uniform(dtype: ElemType, seed: u64) -> Self {
        Self {
            dtype,
            values: ReduceValues::Uniform(seed),
        }
    }
}

impl ReduceInput {
    fn tensor(&self, client: Client, shape: Vec<usize>) -> TestInput {
        let builder = TestInput::builder(client, shape.clone()).dtype(self.dtype);
        match self.values {
            ReduceValues::Uniform(seed) => builder.uniform(seed, UNIFORM_LOW, UNIFORM_HIGH),
            ReduceValues::Ramp => builder.custom(ramp_of_elem_count(shape.iter().product())),
        }
    }
}

fn ramp_of_elem_count(elem_count: usize) -> Vec<f32> {
    (0..elem_count)
        .map(|i| (i * RAMP_STRIDE_ELEM_COUNT % elem_count) as f32 / elem_count as f32 * 2.0 - 1.0)
        .collect()
}

/// Why a launch the harness compares wrote no output to compare.
#[derive(Debug)]
pub enum ReduceRunError {
    /// The kernel declined the problem, for the device or as a bug of its own.
    Declined(Decline),
    /// The call lay outside the reduction's Domain.
    OutsideDomain(ReduceError),
    /// The launch the kernel accepted did not run.
    DidNotRun(String),
}

impl From<ReduceError> for ReduceRunError {
    fn from(why: ReduceError) -> Self {
        match why {
            ReduceError::Declined(decline) => Self::Declined(decline),
            other => Self::OutsideDomain(other),
        }
    }
}

impl core::fmt::Display for ReduceRunError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Declined(decline) => write!(f, "declined: {decline}"),
            Self::OutsideDomain(why) => write!(f, "outside the reduction's Domain: {why}"),
            Self::DidNotRun(why) => write!(f, "did not run: {why}"),
        }
    }
}

/// Executes a benchmark reduction strategy or host reference on a shared input.
pub struct ReduceRunner;

impl ReduceRunner {
    /// Runs `strategy` on `problem` according to `problem.kind` (`Single`, `TwoLaunch`, or
    /// `Fused`) and returns its values output together with its indices output when `problem.kind`
    /// writes both.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceProblem`].
    ///
    /// # Errors
    ///
    /// [`ReduceRunError::Declined`], [`ReduceRunError::OutsideDomain`], or
    /// [`ReduceRunError::DidNotRun`].
    pub fn run_strategy(
        client: Client,
        strategy: ReduceStrategy,
        problem: &ReduceProblem,
        input: ReduceInput,
    ) -> Result<ReduceOutputPair, ReduceRunError> {
        let shape = &problem.shape;
        let axis = problem.axis;
        let operation = problem.operation;
        let kind = problem.kind;
        let index_dtype = u32::elem_type_native();
        let output_mode = match kind {
            ReduceBenchKind::Single => ReduceOutputMode::Single,
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => ReduceOutputMode::WithIndices,
        };
        let out_dtype = match kind {
            ReduceBenchKind::Single => output_dtype_for(operation, input.dtype),
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => input.dtype,
        };
        let elements = compared_elements(input.dtype, out_dtype);
        let input_handle = input
            .tensor(client.clone(), shape.clone())
            .generate_without_host_data();
        let out_shape = output_shape_for(shape, axis, operation);
        let values = unwritten(&client, out_shape.clone(), elements.out);
        let indices = unwritten(&client, out_shape, index_dtype);
        let workspace = ReduceWorkspaceAllocator::allocate(
            &client,
            shape,
            axis,
            operation,
            elements,
            output_mode,
        );
        let reduce = reduce_given(strategy, workspace);
        match kind {
            ReduceBenchKind::Single => reduce.execute(
                &client,
                input_handle.binding(),
                values.clone().binding(),
                axis,
                operation,
                elements,
            )?,
            ReduceBenchKind::TwoLaunch => run_two_launch(
                &reduce,
                &client,
                input_handle,
                &values,
                &indices,
                axis,
                operation,
                input.dtype,
                index_dtype,
            )?,
            ReduceBenchKind::Fused => reduce.execute_with_indices(
                &client,
                input_handle.binding(),
                values.clone().binding(),
                indices.clone().binding(),
                axis,
                operation,
                elements,
                index_dtype,
            )?,
        }
        let outcome = ExecutionOutcome::of_outputs(&client, &[&values.handle, &indices.handle]);
        if let ExecutionOutcome::CompileError(why) = outcome {
            return Err(ReduceRunError::DidNotRun(why));
        }
        let values_host = HostData::from_tensor_handle(&client, values, HostDataType::F32);
        let indices_host = match kind {
            ReduceBenchKind::Single => None,
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => Some(
                HostData::from_tensor_handle(&client, indices, HostDataType::F32),
            ),
        };
        Ok(ReduceOutputPair {
            values: values_host,
            indices: indices_host,
        })
    }

    /// Computes the host CPU reference matching [`run_strategy`](Self::run_strategy), evaluating
    /// both values and indices on the same quantized input when `problem.kind` is `TwoLaunch` or
    /// `Fused`.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceProblem`].
    pub fn run_reference(
        client: Client,
        problem: &ReduceProblem,
        input: ReduceInput,
        progress: Option<&Progress>,
    ) -> Result<ReduceOutputPair, String> {
        let shape = &problem.shape;
        let axis = problem.axis;
        let operation = problem.operation;
        let kind = problem.kind;
        let cells = cpu_reference_total(shape, axis, operation);
        let multiplier = match kind {
            ReduceBenchKind::Single => 1,
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => 2,
        };
        if let Some(progress) = progress {
            progress.set_total(cells * multiplier);
        }
        let (_input_handle, input_host) = input
            .tensor(client, shape.clone())
            .generate_with_f32_host_data();
        match kind {
            ReduceBenchKind::Single => Ok(ReduceOutputPair {
                values: ReduceReferenceEvaluator::evaluate(&input_host, axis, operation, progress),
                indices: None,
            }),
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => {
                Ok(evaluate_output_pair(&input_host, axis, operation, progress))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_two_launch(
    reduce: &crate::Reduce,
    client: &Client,
    input_handle: TensorHandle,
    values: &TensorHandle,
    indices: &TensorHandle,
    axis: usize,
    operation: ReduceOperation,
    input_dtype: ElemType,
    index_dtype: ElemType,
) -> Result<(), ReduceError> {
    let (values_op, indices_op) = two_launch_operations(operation);
    reduce.execute(
        client,
        input_handle.clone().binding(),
        values.clone().binding(),
        axis,
        values_op,
        compared_elements(input_dtype, input_dtype),
    )?;
    reduce.execute(
        client,
        input_handle.binding(),
        indices.clone().binding(),
        axis,
        indices_op,
        compared_elements(input_dtype, index_dtype),
    )
}

fn evaluate_output_pair(
    input_host: &HostData,
    axis: usize,
    operation: ReduceOperation,
    progress: Option<&Progress>,
) -> ReduceOutputPair {
    let (values_op, indices_op) = two_launch_operations(operation);
    let values = ReduceReferenceEvaluator::evaluate(input_host, axis, values_op, progress);
    let indices = ReduceReferenceEvaluator::evaluate(input_host, axis, indices_op, progress);
    ReduceOutputPair {
        values,
        indices: Some(indices),
    }
}

/// The `(values_op, indices_op)` pair of single-output operations corresponding to `operation`.
///
/// # Panics
///
/// When `operation` has no values/indices pair.
pub fn two_launch_operations(operation: ReduceOperation) -> (ReduceOperation, ReduceOperation) {
    match operation {
        ReduceOperation::TopK { k } | ReduceOperation::ArgTopK { k } => {
            (ReduceOperation::TopK { k }, ReduceOperation::ArgTopK { k })
        }
        ReduceOperation::Max | ReduceOperation::ArgMax => {
            (ReduceOperation::Max, ReduceOperation::ArgMax)
        }
        ReduceOperation::Min | ReduceOperation::ArgMin => {
            (ReduceOperation::Min, ReduceOperation::ArgMin)
        }
        other => panic!("{other:?} has no values/indices pair to compare"),
    }
}

const UNWRITTEN: f32 = 60_000.0;

fn unwritten(client: &Client, shape: Vec<usize>, dtype: ElemType) -> TensorHandle {
    let cells = shape.iter().product();
    TestInput::builder(client.clone(), shape)
        .dtype(dtype)
        .custom(vec![UNWRITTEN; cells])
        .generate_without_host_data()
}

fn cpu_reference_total(shape: &[usize], axis: usize, operation: ReduceOperation) -> u64 {
    let out_shape = output_shape_for(shape, axis, operation);
    out_shape.iter().product::<usize>() as u64
}

/// What a `Reduce::execute` of `operation` writes: a coordinate for the `Arg*` family, the
/// input's own element type for everything else.
pub fn output_dtype_for(operation: ReduceOperation, input_dtype: ElemType) -> ElemType {
    match operation {
        ReduceOperation::ArgMax | ReduceOperation::ArgMin | ReduceOperation::ArgTopK { .. } => {
            u32::elem_type_native()
        }
        _ => input_dtype,
    }
}

/// The accumulator element the harness states for every launch it compares.
pub fn accumulation_dtype() -> ElemType {
    f32::elem_type_native()
}

/// The elements of a launch the harness compares or times.
pub fn compared_elements(input: ElemType, out: ElemType) -> ReduceElements {
    ReduceElements {
        input,
        accumulator: accumulation_dtype(),
        out,
    }
}

/// A reduction by `strategy` given `workspace`.
pub fn reduce_given(strategy: ReduceStrategy, workspace: ReduceWorkspace) -> kernels::Reduce {
    kernels::Reduce::new(strategy).with_workspace(workspace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceKernel;
    use cubecl::ir::{FloatKind, UIntKind};
    use cubek_test_utils::assert_equals_approx;

    #[test]
    fn a_ramp_lies_within_its_range() {
        const ELEM_COUNT: usize = 64;
        let ramp = ramp_of_elem_count(ELEM_COUNT);
        assert!(ramp.iter().all(|value| (-1.0..1.0).contains(value)));
    }

    #[test]
    fn a_ramp_is_a_permutation_of_its_steps() {
        const ELEM_COUNT: usize = 64;
        let mut ramp = ramp_of_elem_count(ELEM_COUNT);
        ramp.sort_by(f32::total_cmp);
        ramp.dedup();
        assert_eq!(ramp.len(), ELEM_COUNT);
    }

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const SHAPE: [usize; 2] = [4, 16];
    const UNIT: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::Unit);

    fn ramp() -> ReduceInput {
        ReduceInput {
            dtype: F32,
            values: ReduceValues::Ramp,
        }
    }

    fn agrees_with_reference(operation: ReduceOperation, kind: ReduceBenchKind) {
        use crate::eval::benchmarks::problem::ReduceBenchPrecision;
        let client = cubecl::test_device().client();
        let problem = ReduceProblem {
            shape: SHAPE.to_vec(),
            axis: 1,
            operation,
            kind,
            precision: ReduceBenchPrecision::F32,
        };
        let actual = ReduceRunner::run_strategy(client.clone(), UNIT, &problem, ramp())
            .expect("the unit kernel serves every problem");
        let expected = ReduceRunner::run_reference(client, &problem, ramp(), None)
            .expect("the reference reduces every problem");
        assert_equals_approx(&actual.values, &expected.values, 1e-6)
            .as_test_outcome()
            .enforce();
        if let (Some(actual_idx), Some(expected_idx)) = (&actual.indices, &expected.indices) {
            assert_equals_approx(actual_idx, expected_idx, 0.0)
                .as_test_outcome()
                .enforce();
        }
    }

    #[test]
    fn a_launch_writes_what_the_reference_does() {
        agrees_with_reference(ReduceOperation::Max, ReduceBenchKind::Single);
    }

    #[test]
    fn a_fused_launch_matches_both_values_and_indices() {
        agrees_with_reference(ReduceOperation::TopK { k: 2 }, ReduceBenchKind::Fused);
    }

    #[test]
    fn a_two_launch_run_matches_both_values_and_indices() {
        agrees_with_reference(ReduceOperation::TopK { k: 2 }, ReduceBenchKind::TwoLaunch);
    }

    #[test]
    fn a_coordinate_is_written_in_u32() {
        let written = output_dtype_for(ReduceOperation::ArgMax, F32);
        assert_eq!(written, ElemType::UInt(UIntKind::U32));
    }

    #[test]
    fn a_value_is_written_in_the_inputs_element() {
        assert_eq!(output_dtype_for(ReduceOperation::Max, F32), F32);
    }

    #[test]
    fn every_launch_accumulates_in_f32() {
        assert_eq!(accumulation_dtype(), F32);
    }

    #[test]
    fn the_reference_advances_by_a_cell() {
        assert_eq!(
            cpu_reference_total(&SHAPE, 1, ReduceOperation::TopK { k: 2 }),
            8
        );
    }
}
