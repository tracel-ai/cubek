mod benchmark;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use problem::{SortProblem, problems};
pub use strategy::strategies;

use crate::kernels::SortStrategy;
use cubek_test_utils::{CatalogEntry, CategoryWork, RunSamples};

pub struct Category;

impl cubek_test_utils::Category for Category {
    type Problem = SortProblem;
    type Strategy = SortStrategy;

    fn id(&self) -> &'static str {
        "sort"
    }

    fn label(&self) -> &'static str {
        "Sort"
    }

    fn problems(&self) -> Vec<CatalogEntry<SortProblem>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<SortStrategy>> {
        strategies()
    }

    fn bench(
        &self,
        strategy: &SortStrategy,
        problem: &SortProblem,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }

    /// A lower bound: the values read once, the values and indices written once. The network
    /// passes over a row many times, so a row past cache reads and writes far more.
    fn work(&self, problem: &SortProblem) -> Option<CategoryWork> {
        let len = problem.shape.iter().product::<usize>();
        let index = problem.index.map_or(0, |index| index.size());
        Some(CategoryWork {
            compute: None,
            bytes_read: len * problem.element.size(),
            bytes_written: len * (problem.element.size() + index),
        })
    }
}
