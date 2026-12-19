use cubecl::prelude::*;
use cubek_test_utils::{CatalogEntry, CategoryWork, ComputeWork, RunSamples, client};

use crate::definition::{MatmulCost, MatmulGlobalElems, MatmulInputBytes};
use crate::eval::benchmarks::gemm::{
    GemmCorrectness, GemmProblem, Precision, bench, problems, strategies,
};
use crate::strategy::Strategy;

/// Benchmark category comparing all compiled GEMM strategies on shared problems.
pub struct GemmCategory;

impl cubek_test_utils::Category for GemmCategory {
    type Problem = GemmProblem;
    type Strategy = Strategy;

    fn id(&self) -> &'static str {
        "gemm"
    }

    fn label(&self) -> &'static str {
        "GEMM"
    }

    fn problems(&self) -> Vec<CatalogEntry<GemmProblem>> {
        problems()
    }

    fn strategies(&self) -> Vec<CatalogEntry<Strategy>> {
        strategies()
    }

    fn bench(
        &self,
        strategy: &Strategy,
        problem: &GemmProblem,
        num_samples: usize,
    ) -> Result<RunSamples, String> {
        bench(strategy, problem, num_samples)
    }

    fn correctness(
        &self,
    ) -> Option<&dyn cubek_test_utils::Correctness<Problem = GemmProblem, Strategy = Strategy>>
    {
        Some(&GemmCorrectness)
    }

    fn work(&self, problem: &GemmProblem) -> Option<CategoryWork> {
        let dtype = match problem.precision {
            Precision::F32 => f32::elem_type_native(),
            Precision::F16 => half::f16::elem_type_native(),
            Precision::Bf16 => half::bf16::elem_type_native(),
        };

        let cost = MatmulCost {
            batches: problem.b,
            m: problem.m,
            n: problem.n,
            k: problem.k,
            elems: MatmulGlobalElems {
                lhs: dtype,
                rhs: dtype,
                out: dtype,
            },
            inputs: MatmulInputBytes::Dense,
        };

        let (bytes_read, bytes_written) = cost.traffic();

        Some(CategoryWork {
            compute: Some(ComputeWork {
                ops: cost.compute_ops(),
                key: cost.compute_key(&client()),
            }),
            bytes_read,
            bytes_written,
        })
    }
}
