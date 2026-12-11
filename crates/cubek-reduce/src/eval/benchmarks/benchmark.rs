use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::ElemType,
    prelude::*,
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_test_utils::{RunSamples, TestInput};

use crate::ReduceOperation;
use crate::eval::benchmarks::correctness::ReduceVerifier;
use crate::eval::benchmarks::problem::{ReduceBenchKind, ReduceProblem};
use crate::eval::benchmarks::results::{
    compared_elements, output_dtype_for, reduce_given, two_launch_operations,
};
use crate::eval::cpu_reference::output_shape_for;
use crate::eval::workspace::ReduceWorkspaceAllocator;
use crate::kernels::{ReduceElements, ReduceOutputMode, ReduceStrategy, ReduceWorkspace};

/// How the benchmark orders its input along the reduce axis, from `CUBEK_BENCH_INPUT`.
#[derive(Debug, Copy, Clone, PartialEq)]
enum InputOrder {
    Uniform,
    Ascending,
    Descending,
}

impl InputOrder {
    fn named(name: Option<&str>) -> Self {
        match name {
            Some("ascending") => InputOrder::Ascending,
            Some("descending") => InputOrder::Descending,
            Some("uniform") | None => InputOrder::Uniform,
            Some(other) => {
                panic!("CUBEK_BENCH_INPUT takes uniform, ascending or descending, got {other:?}")
            }
        }
    }

    fn data(self, shape: &[usize], axis: usize) -> Vec<f32> {
        let axis_len = shape[axis];
        let inner: usize = shape[axis + 1..].iter().product();
        let last = (axis_len - 1) as f32;

        (0..shape.iter().product::<usize>())
            .map(|linear| {
                let coordinate = (linear / inner) % axis_len;
                match self {
                    InputOrder::Ascending => coordinate as f32,
                    InputOrder::Descending => last - coordinate as f32,
                    InputOrder::Uniform => unreachable!("uniform does not build its data here"),
                }
            })
            .collect()
    }
}

fn input_order() -> InputOrder {
    InputOrder::named(std::env::var("CUBEK_BENCH_INPUT").ok().as_deref())
}

const UNIFORM_LOW: f32 = 0.0;
const UNIFORM_HIGH: f32 = 1.0;

/// Times a catalogue reduction on the test device after verifying its result against the host
/// reference.
pub struct ReduceBenchmarker {
    /// Input extent along each axis, indexed by axis (Position Usage) and walked in order (Arrival Usage).
    shape: Vec<usize>,
    axis: usize,
    operation: ReduceOperation,
    kind: ReduceBenchKind,
    value_dtype: ElemType,
    strategy: ReduceStrategy,
    /// Scratch allocated before any timed launch.
    workspace: ReduceWorkspace,
    device: cubecl::Device,
    client: Client,
    sample_count: usize,
}

impl ReduceBenchmarker {
    /// Verifies `strategy` on a small proof shape of `problem` and then times `num_samples`
    /// launches on the test device.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceProblem`].
    ///
    /// # Errors
    ///
    /// Where verification fails or the strategy's kernel declines the problem.
    pub fn benchmark(
        strategy: &ReduceStrategy,
        problem: &ReduceProblem,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        ReduceVerifier::verify(strategy, problem)?;

        let device = cubecl::test_device();
        let client = device.client();
        let value_dtype = problem.precision.to_dtype();
        let output_mode = match problem.kind {
            ReduceBenchKind::Single => ReduceOutputMode::Single,
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => ReduceOutputMode::WithIndices,
        };
        let workspace = ReduceWorkspaceAllocator::allocate(
            &client,
            &problem.shape,
            problem.axis,
            problem.operation,
            compared_elements(
                value_dtype,
                output_dtype_for(problem.operation, value_dtype),
            ),
            output_mode,
        );

        let bench = Self {
            shape: problem.shape.clone(),
            axis: problem.axis,
            operation: problem.operation,
            kind: problem.kind,
            value_dtype,
            strategy: *strategy,
            workspace,
            device,
            client,
            sample_count: num_samples,
        };

        let durations = bench
            .run(cubek_test_utils::timing_method(TimingMethod::Device))
            .map_err(|e| format!("benchmark failed: {e}"))?
            .durations;

        Ok(RunSamples::new(durations))
    }
}

impl ReduceBenchmarker {
    fn reduce(
        &self,
        input: TensorHandle,
        out: TensorHandle,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Result<(), String> {
        reduce_given(self.strategy, self.workspace.clone())
            .execute(
                &self.client,
                input.binding(),
                out.binding(),
                self.axis,
                operation,
                elements,
            )
            .map_err(|err| err.to_string())
    }

    fn reduce_twice(
        &self,
        input: TensorHandle,
        [values, indices]: [TensorHandle; 2],
        [value_elements, index_elements]: [ReduceElements; 2],
    ) -> Result<(), String> {
        let (values_operation, indices_operation) = two_launch_operations(self.operation);
        self.reduce(input.clone(), values, values_operation, value_elements)?;
        self.reduce(input, indices, indices_operation, index_elements)
    }
}

impl Benchmark for ReduceBenchmarker {
    type Input = (TensorHandle, TensorHandle, TensorHandle);
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let client = self.device.client();
        let elem = self.value_dtype;
        let output_elem = match self.kind {
            ReduceBenchKind::Single => output_dtype_for(self.operation, elem),
            ReduceBenchKind::TwoLaunch | ReduceBenchKind::Fused => elem,
        };

        let builder =
            TestInput::builder(client.clone(), Shape::from(self.shape.clone())).dtype(elem);
        let input = match input_order() {
            InputOrder::Uniform => builder.uniform(0, UNIFORM_LOW, UNIFORM_HIGH),
            order => builder.custom(order.data(&self.shape, self.axis)),
        }
        .generate_without_host_data();
        let shape_out = output_shape_for(&self.shape, self.axis, self.operation);
        let out = TensorHandle::empty(&client, shape_out.clone(), output_elem);
        let indices = TensorHandle::empty(&client, shape_out, u32::elem_type_native());

        (input, out, indices)
    }

    fn execute(&self, (input, out, indices): Self::Input) -> Result<(), String> {
        let value_dtype = self.value_dtype;
        let index_dtype = u32::elem_type_native();
        let elements = |out| compared_elements(value_dtype, out);

        match self.kind {
            ReduceBenchKind::Single => self.reduce(
                input,
                out,
                self.operation,
                elements(output_dtype_for(self.operation, value_dtype)),
            )?,
            ReduceBenchKind::TwoLaunch => self.reduce_twice(
                input,
                [out, indices],
                [elements(value_dtype), elements(index_dtype)],
            )?,
            ReduceBenchKind::Fused => reduce_given(self.strategy, self.workspace.clone())
                .execute_with_indices(
                    &self.client,
                    input.binding(),
                    out.binding(),
                    indices.binding(),
                    self.axis,
                    self.operation,
                    elements(value_dtype),
                    index_dtype,
                )
                .map_err(|err| err.to_string())?,
        }

        Ok(())
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "reduce-bench", || self.execute(args))
    }

    fn num_samples(&self) -> usize {
        self.sample_count
    }

    fn name(&self) -> String {
        format!(
            "reduce-axis({})-{}-{:?}-{}-{:?}-{:?}",
            self.axis,
            self.value_dtype,
            self.shape,
            self.strategy.name(),
            self.operation,
            self.kind,
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::benchmarks::ReduceBenchPrecision;
    use crate::kernels::ReduceKernel;

    #[test]
    fn ascending_is_read_by_its_name() {
        assert_eq!(InputOrder::named(Some("ascending")), InputOrder::Ascending);
    }

    #[test]
    fn descending_is_read_by_its_name() {
        assert_eq!(
            InputOrder::named(Some("descending")),
            InputOrder::Descending
        );
    }

    #[test]
    fn no_order_named_is_uniform() {
        assert_eq!(InputOrder::named(None), InputOrder::Uniform);
    }

    #[test]
    #[should_panic]
    fn an_unknown_order_panics() {
        InputOrder::named(Some("shuffled"));
    }

    #[test]
    fn an_arg_max_runs_as_its_values_then_its_indices() {
        assert_eq!(
            two_launch_operations(ReduceOperation::ArgMax),
            (ReduceOperation::Max, ReduceOperation::ArgMax)
        );
    }

    #[test]
    fn a_top_k_runs_as_its_values_then_its_indices() {
        const KEPT_COUNT: usize = 3;
        assert_eq!(
            two_launch_operations(ReduceOperation::TopK { k: KEPT_COUNT }),
            (
                ReduceOperation::TopK { k: KEPT_COUNT },
                ReduceOperation::ArgTopK { k: KEPT_COUNT }
            )
        );
    }

    #[test]
    #[should_panic]
    fn a_sum_has_no_values_indices_pair() {
        two_launch_operations(ReduceOperation::Sum);
    }

    fn rows(order: InputOrder, shape: &[usize], axis: usize) -> Vec<Vec<f32>> {
        let data = order.data(shape, axis);
        let inner: usize = shape[axis + 1..].iter().product();
        let outer: usize = shape[..axis].iter().product();

        let mut rows = Vec::new();
        for o in 0..outer {
            for i in 0..inner {
                let start = o * shape[axis] * inner + i;
                rows.push((0..shape[axis]).map(|c| data[start + c * inner]).collect());
            }
        }
        rows
    }

    #[test]
    fn ascending_rises_along_the_reduce_axis() {
        for row in rows(InputOrder::Ascending, &[2, 3, 4], 1) {
            assert_eq!(row, vec![0.0, 1.0, 2.0]);
        }
    }

    #[test]
    fn descending_falls_along_the_reduce_axis() {
        for row in rows(InputOrder::Descending, &[2, 3, 4], 1) {
            assert_eq!(row, vec![2.0, 1.0, 0.0]);
        }
    }

    #[test]
    fn every_value_in_a_row_is_distinct_at_the_benchmark_shape() {
        let shape = [32, 512, 4095];
        let data = InputOrder::Ascending.data(&shape, 2);
        let row: Vec<f32> = data[shape[2] * 700..shape[2] * 701].to_vec();

        assert!(row.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(row[0], 0.0);
        assert_eq!(row[shape[2] - 1], (shape[2] - 1) as f32);
    }

    fn times(kind: ReduceBenchKind) {
        let problem = ReduceProblem {
            shape: vec![4, 300],
            axis: 1,
            operation: ReduceOperation::Max,
            kind,
            precision: ReduceBenchPrecision::F32,
        };
        let unit = ReduceStrategy::Specific(ReduceKernel::Unit);
        assert!(ReduceBenchmarker::benchmark(&unit, &problem, 2).is_ok());
    }

    #[test]
    fn one_launch_is_timed() {
        times(ReduceBenchKind::Single);
    }

    #[test]
    fn two_launches_are_timed() {
        times(ReduceBenchKind::TwoLaunch);
    }

    #[test]
    fn a_fused_launch_is_timed() {
        times(ReduceBenchKind::Fused);
    }
}
