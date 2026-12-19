use cubek_test_utils::{CatalogEntry, RunSamples};

use super::{QuantSpec, QuantStrategy, bench, problems, strategies};

/// Benchmark category for `quantize` and `dequantize` kernels.
pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = QuantSpec;
    type Strategy = QuantStrategy;

    fn id(&self) -> &'static str {
        "quant"
    }

    fn label(&self) -> &'static str {
        "Quantization"
    }

    fn problems(&self) -> Vec<CatalogEntry<QuantSpec>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<QuantStrategy>> {
        strategies()
    }

    fn bench(
        &self,
        strategy: &QuantStrategy,
        problem: &QuantSpec,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }
}
