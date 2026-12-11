use cubecl::client::Client;
use cubek_test_utils::{
    HostData, KernelResultError, Progress, ValidationResult, assert_equals_approx,
};

use crate::eval::benchmarks::problem::ReduceProblem;
use crate::eval::benchmarks::results::{
    RAMP_MAX_ELEM_COUNT, ReduceInput, ReduceOutputPair, ReduceRunError, ReduceRunner, ReduceValues,
};
use crate::kernels::ReduceStrategy;

/// Proves and checks the reductions the catalogue times against the CPU reference.
pub struct ReduceVerifier;

impl ReduceVerifier {
    /// Proves `strategy` correct on a small shape before it is timed, verifying both values and
    /// indices (at exact `0.0` tolerance) when `problem.kind` writes both.
    ///
    /// # Errors
    ///
    /// Where values or indices differ from the reference, or `strategy` declines the shape.
    pub fn verify(strategy: &ReduceStrategy, problem: &ReduceProblem) -> Result<(), String> {
        let client = cubecl::test_device().client();
        let proof = ReduceProblem {
            shape: proof_shape(
                &problem.shape,
                problem.axis,
                problem.operation.written_per_row(),
            ),
            axis: problem.axis,
            operation: problem.operation,
            kind: problem.kind,
            precision: problem.precision,
        };
        let input = ReduceInput {
            dtype: proof.precision.to_dtype(),
            values: ReduceValues::Ramp,
        };

        let actual = Self::kernel_outputs(client.clone(), strategy, &proof, input)
            .map_err(|why| why.to_string())?;
        let expected = Self::reference_outputs(client, &proof, input, None)?;

        check_pair(&actual, &expected, proof.tolerance(), strategy, &proof)
    }
}

impl ReduceVerifier {
    fn kernel_outputs(
        client: Client,
        strategy: &ReduceStrategy,
        problem: &ReduceProblem,
        input: ReduceInput,
    ) -> Result<ReduceOutputPair, ReduceRunError> {
        ReduceRunner::run_strategy(client, *strategy, problem, input)
    }

    fn reference_outputs(
        client: Client,
        problem: &ReduceProblem,
        input: ReduceInput,
        progress: Option<&Progress>,
    ) -> Result<ReduceOutputPair, String> {
        ReduceRunner::run_reference(client, problem, input, progress)
    }
}

const VALUES_LABEL: &str = "values";
const INDICES_LABEL: &str = "indices";
const EXACT_TOLERANCE: f32 = 0.0;

fn check_pair(
    actual: &ReduceOutputPair,
    expected: &ReduceOutputPair,
    tolerance: f32,
    strategy: &ReduceStrategy,
    proof: &ReduceProblem,
) -> Result<(), String> {
    check_one(
        &actual.values,
        &expected.values,
        tolerance,
        VALUES_LABEL,
        strategy,
        proof,
    )?;
    if let (Some(actual_indices), Some(expected_indices)) = (&actual.indices, &expected.indices) {
        check_one(
            actual_indices,
            expected_indices,
            EXACT_TOLERANCE,
            INDICES_LABEL,
            strategy,
            proof,
        )?;
    }
    Ok(())
}

fn check_one(
    actual: &HostData,
    expected: &HostData,
    tolerance: f32,
    label: &str,
    strategy: &ReduceStrategy,
    proof: &ReduceProblem,
) -> Result<(), String> {
    match assert_equals_approx(actual, expected, tolerance) {
        ValidationResult::Pass | ValidationResult::Skipped(_) => Ok(()),
        ValidationResult::Fail(reason) | ValidationResult::Error(reason) => Err(format!(
            "{:?} computes the wrong {:?} {label} at {:?}, so its timing would be meaningless: {reason}",
            strategy, proof.operation, proof.shape
        )),
    }
}

/// Builds a small proof shape whose total element count stays a power of two within
/// [`RAMP_MAX_ELEM_COUNT`] (when `min_axis_len <= RAMP_MAX_ELEM_COUNT`), keeping `proof[axis]`
/// at least `min_axis_len` so top-k operations remain inside their Domain.
fn proof_shape(shape: &[usize], axis: usize, min_axis_len: usize) -> Vec<usize> {
    let min_axis = min_axis_len.max(1);
    let mut proof = vec![1; shape.len()];
    let mut budget = RAMP_MAX_ELEM_COUNT.max(min_axis.next_power_of_two());
    for (i, dim) in proof.iter_mut().enumerate() {
        if i == axis || shape[i] == 1 || budget / 2 < min_axis {
            continue;
        }
        *dim = 2;
        budget /= 2;
    }
    proof[axis] = budget;
    proof
}

impl cubek_test_utils::Correctness for ReduceVerifier {
    type Problem = ReduceProblem;
    type Strategy = ReduceStrategy;

    fn kernel_result(
        &self,
        strategy: &ReduceStrategy,
        problem: &ReduceProblem,
        seeds: &[u64],
    ) -> Result<HostData, KernelResultError> {
        let client = cubecl::test_device().client();
        Self::kernel_outputs(client, strategy, problem, seeded_input(problem, seeds))
            .map(ReduceOutputPair::into_stacked_host_data)
            .map_err(|why| match why {
                ReduceRunError::Declined(decline) => KernelResultError::Refused(decline),
                other => KernelResultError::NotRun(other.to_string()),
            })
    }

    fn reference_result(
        &self,
        problem: &ReduceProblem,
        seeds: &[u64],
        progress: Option<&Progress>,
    ) -> Result<HostData, String> {
        let client = cubecl::test_device().client();
        Self::reference_outputs(client, problem, seeded_input(problem, seeds), progress)
            .map(ReduceOutputPair::into_stacked_host_data)
    }
}

fn seeded_input(problem: &ReduceProblem, seeds: &[u64]) -> ReduceInput {
    ReduceInput::uniform(problem.precision.to_dtype(), seeds[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReduceOperation;
    use crate::eval::benchmarks::problem::{ReduceBenchKind, ReduceBenchPrecision};
    use crate::kernels::ReduceKernel;
    use cubek_test_utils::Correctness;

    fn fits_a_ramp(proof: &[usize]) -> bool {
        let elems: usize = proof.iter().product();
        elems.is_power_of_two() && elems <= RAMP_MAX_ELEM_COUNT
    }

    #[test]
    fn one_axis_stays_within_ramp_bounds() {
        assert!(fits_a_ramp(&proof_shape(&[3], 0, 1)));
    }

    #[test]
    fn the_most_axes_along_the_first_stay_within_ramp_bounds() {
        const AXIS_COUNT: usize = 16;
        assert!(fits_a_ramp(&proof_shape(&[3; AXIS_COUNT], 0, 1)));
    }

    #[test]
    fn the_most_axes_along_the_last_stay_within_ramp_bounds() {
        const AXIS_COUNT: usize = 16;
        assert!(fits_a_ramp(&proof_shape(
            &[3; AXIS_COUNT],
            AXIS_COUNT - 1,
            1
        )));
    }

    #[test]
    fn matches_ramp_max_elems_below_its_bit_width() {
        assert_eq!(proof_shape(&[3, 3, 3], 2, 1), vec![2, 2, 512]);
    }

    #[test]
    fn keeps_a_whole_tensor_one_row() {
        assert_eq!(proof_shape(&[1, 16_777_216], 1, 1), vec![1, 2048]);
    }

    #[test]
    fn proof_shape_honors_large_k_on_high_rank_inputs() {
        let proof = proof_shape(&[3; 12], 11, 256);
        assert!(proof[11] >= 256);
        assert!(fits_a_ramp(&proof));
    }

    const UNIT: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::Unit);

    fn small_problem(kind: ReduceBenchKind) -> ReduceProblem {
        ReduceProblem {
            shape: vec![4, 300],
            axis: 1,
            operation: ReduceOperation::Max,
            kind,
            precision: ReduceBenchPrecision::F32,
        }
    }

    #[test]
    fn verifier_rejects_mismatched_indices_even_when_values_match() {
        use cubecl::zspace::Shape;
        use cubek_test_utils::HostDataVec;
        let problem = small_problem(ReduceBenchKind::Fused);
        let values = HostData::row_major(HostDataVec::F32(vec![1.0, 2.0]), Shape::new([2, 1]));
        let good_indices =
            HostData::row_major(HostDataVec::F32(vec![0.0, 1.0]), Shape::new([2, 1]));
        let bad_indices = HostData::row_major(HostDataVec::F32(vec![0.0, 2.0]), Shape::new([2, 1]));
        let actual = ReduceOutputPair {
            values: values.clone(),
            indices: Some(bad_indices),
        };
        let expected = ReduceOutputPair {
            values,
            indices: Some(good_indices),
        };
        assert!(check_pair(&actual, &expected, 0.0, &UNIT, &problem).is_err());
    }

    #[test]
    fn a_right_kernel_is_proved_for_single() {
        assert_eq!(
            ReduceVerifier::verify(&UNIT, &small_problem(ReduceBenchKind::Single)),
            Ok(())
        );
    }

    #[test]
    fn a_right_kernel_is_proved_for_two_launch() {
        assert_eq!(
            ReduceVerifier::verify(&UNIT, &small_problem(ReduceBenchKind::TwoLaunch)),
            Ok(())
        );
    }

    #[test]
    fn a_right_kernel_is_proved_for_fused() {
        assert_eq!(
            ReduceVerifier::verify(&UNIT, &small_problem(ReduceBenchKind::Fused)),
            Ok(())
        );
    }

    #[test]
    fn a_fused_kernels_stacked_values_and_indices_match_reference() {
        let problem = small_problem(ReduceBenchKind::Fused);
        let written = ReduceVerifier
            .kernel_result(&UNIT, &problem, &[7])
            .expect("the unit kernel serves every problem");
        let expected = ReduceVerifier
            .reference_result(&problem, &[7], None)
            .expect("the reference reduces every problem");
        assert_eq!(written.shape[0], 2);
        assert_equals_approx(&written, &expected, problem.tolerance())
            .as_test_outcome()
            .enforce();
    }

    mod catalog {
        use super::*;
        use crate::eval::benchmarks::{ReduceBenchPrecision, ReduceCategory};
        use cubek_test_utils::{CatalogEntry, Category as _, TestOutcome, ValidationResult};

        const SEEDS: [u64; 2] = [12, 34];

        fn lookup<T>(entries: Vec<CatalogEntry<T>>, id: &str) -> T {
            entries
                .into_iter()
                .find(|e| e.id == id)
                .unwrap_or_else(|| panic!("unknown id: {id}"))
                .value
        }

        fn check(strategy_id: &str, problem_id: &str) {
            let strategy: ReduceStrategy = lookup(ReduceCategory.strategies(), strategy_id);
            let problem: ReduceProblem = lookup(ReduceCategory.problems(), problem_id);
            let client = cubecl::test_device().client();
            let input = seeded_input(&problem, &SEEDS);
            let actual =
                match ReduceVerifier::kernel_outputs(client.clone(), &strategy, &problem, input) {
                    Ok(pair) => pair,
                    Err(ReduceRunError::Declined(why)) => {
                        return TestOutcome::refused(&problem_id, &why).enforce();
                    }
                    Err(ReduceRunError::OutsideDomain(why)) => {
                        panic!("{problem_id} lies outside the reduction's Domain: {why}")
                    }
                    Err(ReduceRunError::DidNotRun(why)) => {
                        return TestOutcome::CompileError(why).enforce();
                    }
                };
            let expected = ReduceVerifier::reference_outputs(client, &problem, input, None)
                .unwrap_or_else(|e| panic!("reference failed for {problem_id}: {e}"));
            assert_equals_approx(&actual.values, &expected.values, problem.tolerance())
                .as_test_outcome()
                .enforce();
            if let (Some(actual_idx), Some(expected_idx)) = (&actual.indices, &expected.indices) {
                assert_equals_approx(actual_idx, expected_idx, 0.0)
                    .as_test_outcome()
                    .enforce();
            }
        }

        fn check_f16(strategy_id: &str, problem_id: &str) {
            let f16 = ReduceBenchPrecision::F16;
            match f16.is_offered_on(&cubecl::test_device().client()) {
                true => check(strategy_id, &format!("{problem_id}{}", f16.suffix())),
                false => TestOutcome::Validated(ValidationResult::Skipped(
                    "no f16 row on this device".to_string(),
                ))
                .enforce(),
            }
        }

        macro_rules! bench_catalog {
            ($shape:ident; $($problem:ident: [$($strategy:ident),+ $(,)?]),+ $(,)?) => {
                mod $shape {
                    use super::*;

                    $(mod $problem {
                        use super::*;

                        $(mod $strategy {
                            use super::*;

                            const STRATEGY: &str = stringify!($strategy);
                            const PROBLEM: &str =
                                concat!(stringify!($problem), "_", stringify!($shape));

                            #[test]
                            fn f32() {
                                check(STRATEGY, PROBLEM);
                            }

                            #[test]
                            fn f16() {
                                check_f16(STRATEGY, PROBLEM);
                            }
                        })+
                    })+
                }
            };
        }

        bench_catalog! {
            axis2_32x512x4095;

            sum: [unit, plane_shuffle],
            arg_topk1: [unit],
            arg_topk2: [unit],
            arg_topk3: [unit],
            topk2_fused: [cube_staged],
            topk3_fused: [unit, cube_staged],
            topk3_two_launch: [cube_staged],
            max_fused: [unit, cube_staged],
            min_fused: [unit, cube_staged],
        }

        bench_catalog! {
            sampler_1x151936;

            arg_topk1: [heuristic],
            topk20: [heuristic],
        }
    }
}
