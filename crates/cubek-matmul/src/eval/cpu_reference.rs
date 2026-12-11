//! Seeded matmul evaluation helpers delegating host computation to [`HostMatmul`].
//!
//! - [`strategy_result`] runs a matmul strategy once and returns its output as a [`HostData`].
//! - [`cpu_reference_result`] generates the same seeded inputs and evaluates the canonical
//!   [`HostMatmul`] reference.

use cubecl::{prelude::*, std::tensor::TensorHandle, tile::launch::Decline};
use cubek_std::{InputBinding, MatrixLayout};
use cubek_test_utils::{
    ExecutionOutcome, HostData, HostMatmul, KernelResultError, Progress, TestInput,
};

use crate::{
    definition::{MatmulElems, MatmulProblem, MatmulSetupError},
    launch::launch_ref,
    strategy::Strategy,
};

/// Runs `strategy` against `problem` with seeded inputs and returns its output as [`HostData`].
///
/// # Errors
///
/// [`KernelResultError::Refused`] when the strategy or routine declines the problem on this
/// device, and [`KernelResultError::NotRun`] if the kernel failed to compile or execute.
pub fn strategy_result(
    client: Client,
    problem: MatmulProblem,
    strategy: Strategy,
    seed_lhs: u64,
    seed_rhs: u64,
) -> Result<HostData, KernelResultError> {
    produce_with(
        client,
        problem,
        seed_lhs,
        seed_rhs,
        |client, lhs, rhs, out, dtypes| launch_ref(&strategy, client, lhs, rhs, out, dtypes),
    )
}

/// CPU-only counterpart to [`strategy_result`]: generates the same seeded inputs and evaluates
/// [`HostMatmul`].
pub fn cpu_reference_result(
    client: Client,
    problem: MatmulProblem,
    seed_lhs: u64,
    seed_rhs: u64,
    progress: Option<&Progress>,
) -> Result<HostData, String> {
    let (lhs_data, rhs_data) = seed_host_inputs(&client, &problem, seed_lhs, seed_rhs);
    Ok(matmul_cpu_reference(
        &lhs_data, &rhs_data, &problem, progress,
    ))
}

/// Number of output cells written by [`matmul_cpu_reference`] for `problem`.
pub fn matmul_cpu_reference_total(problem: &MatmulProblem) -> u64 {
    HostMatmul::total_output_count(&problem.lhs_shape, &problem.rhs_shape)
}

pub(crate) fn produce_with<F>(
    client: Client,
    problem: MatmulProblem,
    seed_lhs: u64,
    seed_rhs: u64,
    launch: F,
) -> Result<HostData, KernelResultError>
where
    F: FnOnce(
        &Client,
        InputBinding,
        InputBinding,
        cubecl::prelude::TensorBinding,
        &mut MatmulElems,
    ) -> Result<(), MatmulSetupError>,
{
    let (lhs, rhs, out, problem) = seed_device_inputs(&client, problem, seed_lhs, seed_rhs);

    let lhs_handle = InputBinding::Normal(lhs.binding(), problem.global_dtypes.lhs);
    let rhs_handle = InputBinding::Normal(rhs.binding(), problem.global_dtypes.rhs);
    let out_handle = out.clone().binding();

    let mut dtypes = MatmulElems::from_globals(&problem.global_dtypes);

    launch(&client, lhs_handle, rhs_handle, out_handle, &mut dtypes)?;
    ExecutionOutcome::of_outputs(&client, &[&out.handle]).into_kernel_result()?;
    Ok(HostData::from_tensor_handle(
        &client,
        out,
        problem.global_dtypes.out.into(),
    ))
}

impl From<MatmulSetupError> for KernelResultError {
    fn from(error: MatmulSetupError) -> Self {
        match error {
            MatmulSetupError::Broken(decline) => Self::Refused(decline),
            MatmulSetupError::Unavailable(_) => Self::Refused(Decline::Unserved {
                why: "matmul strategy unavailable on this device",
            }),
            MatmulSetupError::InvalidConfig(_) => Self::Refused(Decline::Unserved {
                why: "matmul configuration declined for this problem",
            }),
            MatmulSetupError::Vectorization(_) => Self::Refused(Decline::Unserved {
                why: "matmul vectorization declined for this problem",
            }),
            other => Self::NotRun(format!("Test did not run: {other}")),
        }
    }
}

fn seed_host_inputs(
    client: &Client,
    problem: &MatmulProblem,
    seed_lhs: u64,
    seed_rhs: u64,
) -> (HostData, HostData) {
    let (_, lhs_data) = TestInput::builder(client.clone(), problem.lhs_shape.clone())
        .dtype(problem.global_dtypes.lhs)
        .layout(problem.lhs_layout)
        .uniform(seed_lhs, -1., 1.)
        .generate_with_host_data(problem.global_dtypes.lhs.into());

    let (_, rhs_data) = TestInput::builder(client.clone(), problem.rhs_shape.clone())
        .dtype(problem.global_dtypes.rhs)
        .layout(problem.rhs_layout)
        .uniform(seed_rhs, -1., 1.)
        .generate_with_host_data(problem.global_dtypes.rhs.into());

    (lhs_data, rhs_data)
}

fn seed_device_inputs(
    client: &Client,
    mut problem: MatmulProblem,
    seed_lhs: u64,
    seed_rhs: u64,
) -> (TensorHandle, TensorHandle, TensorHandle, MatmulProblem) {
    let lhs = TestInput::builder(client.clone(), problem.lhs_shape.clone())
        .dtype(problem.global_dtypes.lhs)
        .layout(problem.lhs_layout)
        .uniform(seed_lhs, -1., 1.)
        .generate_without_host_data();

    let rhs = TestInput::builder(client.clone(), problem.rhs_shape.clone())
        .dtype(problem.global_dtypes.rhs)
        .layout(problem.rhs_layout)
        .uniform(seed_rhs, -1., 1.)
        .generate_without_host_data();

    let out = TestInput::builder(client.clone(), problem.out_shape.clone())
        .dtype(problem.global_dtypes.out)
        .layout(MatrixLayout::RowMajor)
        .zeros()
        .generate_without_host_data();

    problem.lhs_strides = lhs.strides().clone();
    problem.rhs_strides = rhs.strides().clone();

    (lhs, rhs, out, problem)
}

/// Default per-dtype epsilon scaled by `safety_factor`.
pub fn matmul_epsilon(elems: &MatmulElems, safety_factor: f32) -> f32 {
    let total_eps = elems
        .lhs_global
        .epsilon()
        .max(elems.rhs_global.epsilon())
        .max(elems.acc_global.epsilon())
        .max(elems.lhs_stage.epsilon())
        .max(elems.rhs_stage.epsilon())
        .max(elems.acc_stage.epsilon())
        .max(elems.lhs_register.epsilon())
        .max(elems.rhs_register.epsilon())
        .max(elems.acc_register.epsilon());

    total_eps as f32 * safety_factor
}

/// Evaluates `lhs @ rhs` on the host via [`HostMatmul::evaluate`].
pub fn matmul_cpu_reference(
    lhs: &HostData,
    rhs: &HostData,
    problem: &MatmulProblem,
    progress: Option<&Progress>,
) -> HostData {
    HostMatmul::evaluate(lhs, rhs, problem.global_dtypes.out, progress)
}
