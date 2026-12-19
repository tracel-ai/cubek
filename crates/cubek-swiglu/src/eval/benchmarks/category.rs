use cubecl::benchmark::TimingMethod;
use cubek_test_utils::{CatalogEntry, RunSamples};

use super::{SwigluSpec, SwigluStrategy, bench, problems, strategies};

/// Benchmark category for standalone SwiGLU and fused gated matmul kernels.
pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = SwigluSpec;
    type Strategy = SwigluStrategy;

    fn id(&self) -> &'static str {
        "swiglu"
    }

    fn label(&self) -> &'static str {
        "SwiGLU"
    }

    fn problems(&self) -> Vec<CatalogEntry<SwigluSpec>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<SwigluStrategy>> {
        strategies()
    }

    fn timing_method(&self) -> TimingMethod {
        cubek_test_utils::timing_method(TimingMethod::Device)
    }

    fn bench(
        &self,
        strategy: &SwigluStrategy,
        problem: &SwigluSpec,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }
}
