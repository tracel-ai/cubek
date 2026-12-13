use cubek_test_utils::{CatalogEntry, CategoryWork, RunSamples};

use crate::eval::benchmarks::gemm::{self, GemmCategory, GemmProblem};
use crate::strategy::Strategy;

/// CPU GEMM strategies compared in this category: the tiled unit-registers `cpu_gemm`
/// routine against the multi-level `simple_unit_max` baseline.
const STRATEGIES: &[&str] = &["simple_unit_max", "cpu_gemm"];

/// Row/row shapes representative of CPU GEMM throughput.
const SHAPES: &[&str] = &["rect_1x512x512x512", "square_2x1024", "square_1x1536"];

/// Vectorized layout segment in problem ids: row-major LHS and RHS.
const LAYOUT: &str = "_rr_";

/// Focused CPU GEMM benchmark category.
pub struct GemmCpuCategory;

impl cubek_test_utils::Category for GemmCpuCategory {
    type Problem = GemmProblem;
    type Strategy = Strategy;

    fn id(&self) -> &'static str {
        "gemm_cpu"
    }

    fn label(&self) -> &'static str {
        "GEMM (CPU)"
    }

    fn problems(&self) -> Vec<CatalogEntry<GemmProblem>> {
        gemm::problems()
            .into_iter()
            .filter(|p| p.id.contains(LAYOUT))
            .filter(|p| SHAPES.iter().any(|s| p.id.starts_with(&format!("{s}_"))))
            .collect()
    }

    fn strategies(&self) -> Vec<CatalogEntry<Strategy>> {
        gemm::strategies()
            .into_iter()
            .filter(|s| STRATEGIES.contains(&s.id.as_str()))
            .collect()
    }

    fn bench(
        &self,
        strategy: &Strategy,
        problem: &GemmProblem,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        gemm::bench(strategy, problem, num_samples)
    }

    fn correctness(
        &self,
    ) -> Option<&dyn cubek_test_utils::Correctness<Problem = GemmProblem, Strategy = Strategy>>
    {
        Some(&gemm::GemmCorrectness)
    }

    fn work(&self, problem: &GemmProblem) -> Option<CategoryWork> {
        cubek_test_utils::Category::work(&GemmCategory, problem)
    }
}
