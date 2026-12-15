use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::ElemType,
    std::tensor::TensorHandle,
};
use cubek_test_utils::{RunSamples, TestInput};

use crate::eval::benchmarks::problem::SortProblem;
use crate::kernels::SortStrategy;
use crate::sort_with_strategy;

pub fn bench(
    strategy: &SortStrategy,
    problem: &SortProblem,
    num_samples: usize,
) -> Result<RunSamples, String> {
    let bench = SortBench {
        shape: problem.shape.clone(),
        element: problem.element,
        index: problem.index,
        strategy: *strategy,
        client: cubecl::test_device().client(),
        samples: num_samples,
    };

    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::System))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;

    Ok(RunSamples::new(durations))
}

struct SortBench {
    shape: Vec<usize>,
    element: ElemType,
    index: Option<ElemType>,
    strategy: SortStrategy,
    client: Client,
    samples: usize,
}

impl Benchmark for SortBench {
    type Input = (TensorHandle, TensorHandle, Option<TensorHandle>);
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let input = TestInput::builder(self.client.clone(), self.shape.clone())
            .dtype(self.element)
            .uniform(0, -1.0e6, 1.0e6)
            .generate_without_host_data();
        let values = TensorHandle::empty(&self.client, self.shape.clone(), self.element);
        let indices = self
            .index
            .map(|index| TensorHandle::empty(&self.client, self.shape.clone(), index));
        (input, values, indices)
    }

    fn execute(&self, (input, values, indices): Self::Input) -> Result<(), String> {
        sort_with_strategy(
            &self.client,
            input.binding(),
            values.binding(),
            indices
                .zip(self.index)
                .map(|(indices, index)| (indices.binding(), index)),
            self.shape.len() - 1,
            false,
            self.element,
            self.strategy,
        )
        .map_err(|e| format!("{e:?}"))
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let indices = if self.index.is_some() { "-indices" } else { "" };
        format!(
            "sort-{}-{}-{:?}{indices}",
            self.client.name(),
            self.element,
            self.shape,
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "sort-bench", || self.execute(args))
    }
}
