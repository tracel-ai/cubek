use cubecl::{ir::AddressType, zspace::Shape};
use cubek_std::MatrixLayout as KernelMatrixLayout;
use cubek_test_utils::{HostData, KernelResultError, Progress};

use crate::definition::{MatmulElems, MatmulProblem};
use crate::eval::benchmarks::gemm::problem::{GemmProblem, Precision};
use crate::eval::cpu_reference::{cpu_reference_result, strategy_result};
use crate::strategy::Strategy;

pub struct GemmCorrectness;

impl cubek_test_utils::Correctness for GemmCorrectness {
    type Problem = GemmProblem;
    type Strategy = Strategy;

    fn kernel_result(
        &self,
        strategy: &Strategy,
        problem: &GemmProblem,
        seeds: &[u64],
    ) -> Result<HostData, KernelResultError> {
        let device = cubecl::test_device();
        let client = device.client();
        strategy_result(
            client,
            build_matmul_problem(problem),
            strategy.clone(),
            seeds[0],
            seeds[1],
        )
    }

    fn reference_result(
        &self,
        problem: &GemmProblem,
        seeds: &[u64],
        progress: Option<&Progress>,
    ) -> Result<HostData, String> {
        let device = cubecl::test_device();
        let client = device.client();
        cpu_reference_result(
            client,
            build_matmul_problem(problem),
            seeds[0],
            seeds[1],
            progress,
        )
    }
}

fn build_matmul_problem(p: &GemmProblem) -> MatmulProblem {
    let global_dtypes = match p.precision {
        Precision::F32 => {
            MatmulElems::from_single_dtype(<f32 as cubecl::frontend::Scalar>::elem_type_native())
                .as_global_elems()
        }
        Precision::F16 => MatmulElems::from_single_dtype(
            <half::f16 as cubecl::frontend::Scalar>::elem_type_native(),
        )
        .as_global_elems(),
        Precision::Bf16 => MatmulElems::from_single_dtype(
            <half::bf16 as cubecl::frontend::Scalar>::elem_type_native(),
        )
        .as_global_elems(),
    };
    MatmulProblem::from_parameters(
        p.m,
        p.n,
        p.k,
        Shape::from(vec![p.b]),
        Shape::from(vec![p.b]),
        p.lhs_layout,
        p.rhs_layout,
        KernelMatrixLayout::RowMajor,
        None,
        None,
        global_dtypes,
        AddressType::U32,
    )
}
