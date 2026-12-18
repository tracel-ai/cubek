use cubek_test_utils::{CatalogEntry, RunSamples};

use crate::MatmulStrategy;

use super::{TiledMatmulSpec, bench, problems, strategies};

/// Benchmark category for tiled matmul across float, block-scaled packed, FP8, and complex formats.
pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = TiledMatmulSpec;
    type Strategy = MatmulStrategy;

    fn id(&self) -> &'static str {
        "tiled_matmul"
    }

    fn label(&self) -> &'static str {
        "Tiled Matmul"
    }

    fn problems(&self) -> Vec<CatalogEntry<TiledMatmulSpec>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<MatmulStrategy>> {
        strategies()
    }

    fn bench(
        &self,
        strategy: &MatmulStrategy,
        problem: &TiledMatmulSpec,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }
}
