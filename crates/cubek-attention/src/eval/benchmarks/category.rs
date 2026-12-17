use cubek_test_utils::{CatalogEntry, RunSamples};

use crate::AttentionStrategy;

use super::{AttentionSpec, bench, problems, strategies};

/// Benchmark category for forward attention kernels.
pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = AttentionSpec;
    type Strategy = AttentionStrategy;

    fn id(&self) -> &'static str {
        "attention"
    }

    fn label(&self) -> &'static str {
        "Attention"
    }

    fn problems(&self) -> Vec<CatalogEntry<AttentionSpec>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<AttentionStrategy>> {
        strategies()
    }

    fn bench(
        &self,
        strategy: &AttentionStrategy,
        problem: &AttentionSpec,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }
}
