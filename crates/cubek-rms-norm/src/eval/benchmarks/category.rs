use cubecl::benchmark::TimingMethod;
use cubek_test_utils::{CatalogEntry, RunSamples};

use super::{RmsNormSpec, RmsNormStrategy, bench, problems, strategies};

/// Benchmark category for RMS norm kernels.
pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = RmsNormSpec;
    type Strategy = RmsNormStrategy;

    fn id(&self) -> &'static str {
        "rms_norm"
    }

    fn label(&self) -> &'static str {
        "RMS Norm"
    }

    fn problems(&self) -> Vec<CatalogEntry<RmsNormSpec>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<RmsNormStrategy>> {
        strategies()
    }

    fn timing_method(&self) -> TimingMethod {
        cubek_test_utils::timing_method(TimingMethod::Device)
    }

    fn bench(
        &self,
        strategy: &RmsNormStrategy,
        problem: &RmsNormSpec,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }
}
