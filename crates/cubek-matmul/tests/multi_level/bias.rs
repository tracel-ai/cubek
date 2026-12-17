//! Matmul with bias (accumulator) test.
//!
//! The standard `test_matmul_strategy` / `test_matmul_routine` helpers always
//! pass `ComptimeOptionArgs::None` for `acc`, so regressions in the accumulator
//! load path slip through undetected. This test launches the kernel with a real
//! bias tensor and validates `out = lhs @ rhs + bias`.

use cubecl::{
    frontend::Scalar,
    ir::AddressType,
    prelude::*,
    std::tensor::{TensorHandle, launch::ViewArg, layout::VirtualLayoutLaunch},
};
use cubek_matmul::{
    definition::{
        AccumulatorOperand, AvailableVectorSizes, MatmulElems, MatmulProblem, MatmulSetupError,
    },
    multi_level::{
        BatchMatmulRoutine,
        args::{TensorArgs, TensorInputsLaunch, TensorOutputLaunch},
        components::global::memory::{
            BatchLayout, BatchLayoutLaunch, GlobalLayout, GlobalLayoutLaunch,
        },
        definition::{Blueprint as _, cube_mapping_launch},
        routines::batch::{
            simple::{SimpleAlgorithm, SimpleArgs},
            simple_unit::SimpleUnitAlgorithm,
        },
    },
    routine::BlueprintStrategy,
};
use cubek_std::MatrixLayout;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, HostMatmul, StridedLayout, TestInput, TestOutcome,
    ValidationResult, assert_equals_approx,
};

#[test]
pub fn test_matmul_with_bias_simple_unit_f32() {
    type Algorithm = SimpleUnitAlgorithm;

    let client = cubecl::test_device().client();

    let elems = MatmulElems::from_single_dtype(f32::elem_type_native()).as_global_elems();

    let mut problem = MatmulProblem::from_parameters(
        64,
        64,
        64,
        [1].into(),
        [1].into(),
        MatrixLayout::RowMajor,
        MatrixLayout::RowMajor,
        MatrixLayout::RowMajor,
        None,
        None,
        elems,
        AddressType::default(),
    );

    let (lhs, lhs_data) = TestInput::builder(client.clone(), problem.lhs_shape.clone())
        .dtype(problem.global_dtypes.lhs)
        .layout(StridedLayout::RowMajor)
        .uniform(1234, -1., 1.)
        .generate_with_f32_host_data();

    let (rhs, rhs_data) = TestInput::builder(client.clone(), problem.rhs_shape.clone())
        .dtype(problem.global_dtypes.rhs)
        .layout(StridedLayout::RowMajor)
        .uniform(5678, -1., 1.)
        .generate_with_f32_host_data();

    let (bias, bias_data) = TestInput::builder(client.clone(), problem.out_shape.clone())
        .dtype(problem.global_dtypes.out)
        .uniform(9999, -1., 1.)
        .generate_with_f32_host_data();

    let out = TestInput::builder(client.clone(), problem.out_shape.clone())
        .dtype(problem.global_dtypes.out)
        .zeros()
        .generate_without_host_data();

    problem.lhs_strides = lhs.strides().clone();
    problem.rhs_strides = rhs.strides().clone();
    // The launch below passes a bias, so the blueprint has to be picked against a
    // budget that charges the accumulator's reader stage.
    problem.accumulator = AccumulatorOperand::Present;

    let dtypes = MatmulElems::from_globals(&problem.global_dtypes.clone());

    let outcome =
        launch_with_bias::<Algorithm>(&client, &problem, &lhs, &rhs, &bias, &out, &dtypes);

    match outcome {
        Ok(()) => {
            let no_bias_reference =
                HostMatmul::evaluate(&lhs_data, &rhs_data, problem.global_dtypes.out, None);
            let mut expected = no_bias_reference.clone();
            add_bias_to_reference(&mut expected, &bias_data);

            let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);

            // Guard: if we accidentally built a reference where the bias was a
            // no-op (or the kernel is silently dropping it), the main assertion
            // below would pass against a matmul-without-bias result. Make that
            // scenario loud.
            let (HostDataVec::F32(actual_vec), HostDataVec::F32(no_bias_vec)) =
                (&actual.data, &no_bias_reference.data)
            else {
                unreachable!("F32 data by construction")
            };
            let bias_contribution: f32 = actual_vec
                .iter()
                .zip(no_bias_vec.iter())
                .map(|(x, y)| (x - y).abs())
                .sum();
            assert!(
                bias_contribution > 1e-3,
                "kernel output matches the no-bias reference; bias was not applied",
            );

            let epsilon = dtypes.acc_global.epsilon() as f32 * 500.0;
            assert_equals_approx(&actual, &expected, epsilon)
                .as_test_outcome()
                .enforce();
        }
        Err(BiasLaunchError::Unsupported(e) | BiasLaunchError::Other(e)) => {
            TestOutcome::CompileError(e).enforce()
        }
        Err(BiasLaunchError::Broken(e)) => panic!("broken: {e}"),
    }
}

#[test]
pub fn test_matmul_with_bias_simple_cyclic_cmma_f16() {
    type Algorithm = SimpleAlgorithm;

    let client = cubecl::test_device().client();
    let elems = MatmulElems::from_single_dtype(half::f16::elem_type_native()).as_global_elems();

    let mut problem = MatmulProblem::from_parameters(
        64,
        48,
        64,
        [1].into(),
        [1].into(),
        MatrixLayout::RowMajor,
        MatrixLayout::RowMajor,
        MatrixLayout::RowMajor,
        None,
        None,
        elems,
        AddressType::default(),
    );

    let (lhs, lhs_data) = TestInput::builder(client.clone(), problem.lhs_shape.clone())
        .dtype(problem.global_dtypes.lhs)
        .layout(StridedLayout::RowMajor)
        .uniform(1234, -1., 1.)
        .generate_with_f32_host_data();

    let (rhs, rhs_data) = TestInput::builder(client.clone(), problem.rhs_shape.clone())
        .dtype(problem.global_dtypes.rhs)
        .layout(StridedLayout::RowMajor)
        .uniform(5678, -1., 1.)
        .generate_with_f32_host_data();

    let (bias, bias_data) = TestInput::builder(client.clone(), problem.out_shape.clone())
        .dtype(problem.global_dtypes.out)
        .uniform(9999, -1., 1.)
        .generate_with_f32_host_data();

    let out = TestInput::builder(client.clone(), problem.out_shape.clone())
        .dtype(problem.global_dtypes.out)
        .zeros()
        .generate_without_host_data();

    problem.lhs_strides = lhs.strides().clone();
    problem.rhs_strides = rhs.strides().clone();
    problem.accumulator = AccumulatorOperand::Present;

    let dtypes = MatmulElems::from_globals(&problem.global_dtypes.clone());
    let strategy = BlueprintStrategy::Inferred(SimpleArgs::default());

    match launch_with_bias_strategy::<Algorithm>(
        &client, &problem, &lhs, &rhs, &bias, &out, &dtypes, &strategy,
    ) {
        Ok(()) => {
            let no_bias_reference = HostMatmul::evaluate(
                &lhs_data,
                &rhs_data,
                ElemType::Float(cubecl::ir::FloatKind::F32),
                None,
            );
            let mut expected = no_bias_reference.clone();
            add_bias_to_reference(&mut expected, &bias_data);

            let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);
            let (HostDataVec::F32(actual_vec), HostDataVec::F32(no_bias_vec)) =
                (&actual.data, &no_bias_reference.data)
            else {
                unreachable!("F32 data by construction")
            };
            let bias_contribution: f32 = actual_vec
                .iter()
                .zip(no_bias_vec.iter())
                .map(|(x, y)| (x - y).abs())
                .sum();
            assert!(
                bias_contribution > 1e-3,
                "kernel output matches the no-bias reference; bias was not applied",
            );

            assert_equals_approx(&actual, &expected, 0.25)
                .as_test_outcome()
                .enforce();
        }
        Err(BiasLaunchError::Unsupported(reason)) => {
            TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        }
        Err(BiasLaunchError::Broken(reason)) => panic!("broken: {reason}"),
        Err(BiasLaunchError::Other(reason)) => TestOutcome::CompileError(reason).enforce(),
    }
}

/// Adds the bias tensor into the CPU matmul reference, in-place.
fn add_bias_to_reference(reference: &mut HostData, bias: &HostData) {
    assert_eq!(reference.shape, bias.shape);
    let HostDataVec::F32(ref mut out) = reference.data else {
        panic!("reference must be F32 for this helper");
    };
    let HostDataVec::F32(ref bias_vec) = bias.data else {
        panic!("bias must be F32 for this helper");
    };
    assert_eq!(out.len(), bias_vec.len());
    for (o, b) in out.iter_mut().zip(bias_vec.iter()) {
        *o += *b;
    }
}

enum BiasLaunchError {
    Unsupported(String),
    Broken(String),
    Other(String),
}

fn classify_setup(stage: &str, err: MatmulSetupError) -> BiasLaunchError {
    match err {
        MatmulSetupError::Broken(decline) => BiasLaunchError::Broken(format!("{stage}: {decline}")),
        MatmulSetupError::Unavailable(_)
        | MatmulSetupError::InvalidConfig(_)
        | MatmulSetupError::Vectorization(_) => {
            BiasLaunchError::Unsupported(format!("{stage}: {err}"))
        }
        other => BiasLaunchError::Other(format!("{stage}: {other}")),
    }
}

fn launch_with_bias<A: BatchMatmulRoutine<()>>(
    client: &Client,
    problem: &MatmulProblem,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
    bias: &TensorHandle,
    out: &TensorHandle,
    dtypes: &MatmulElems,
) -> Result<(), BiasLaunchError>
where
    BlueprintStrategy<A>: Default,
{
    let strategy = BlueprintStrategy::default();
    launch_with_bias_strategy::<A>(client, problem, lhs, rhs, bias, out, dtypes, &strategy)
}

#[allow(clippy::too_many_arguments)]
fn launch_with_bias_strategy<A: BatchMatmulRoutine<()>>(
    client: &Client,
    problem: &MatmulProblem,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
    bias: &TensorHandle,
    out: &TensorHandle,
    dtypes: &MatmulElems,
    strategy: &BlueprintStrategy<A>,
) -> Result<(), BiasLaunchError> {
    let vector_sizes = AvailableVectorSizes::from_type_sizes(
        client,
        dtypes.lhs_global.size(),
        dtypes.rhs_global.size(),
        dtypes.acc_global.size(),
    )
    .filter_lhs_with_tensor(lhs.strides(), lhs.shape(), problem.lhs_layout)
    .filter_rhs_with_tensor(rhs.strides(), rhs.shape(), problem.rhs_layout)
    .filter_out_with_tensor(out.strides(), out.shape())
    .pick_max()
    .map_err(|e| BiasLaunchError::Unsupported(format!("vector size: {e}")))?;

    let device_settings = A::device_settings(client, vector_sizes);
    let expand_info = A::expand_blueprint(problem, &device_settings, strategy)
        .map_err(|e| classify_setup("expand", e))?;
    let launch_info = A::prepare(problem, &device_settings, expand_info)
        .map_err(|e| classify_setup("prepare", e))?;

    let blueprint = launch_info.blueprint;
    let dtypes = launch_info.dtypes.clone();
    let vector_sizes = launch_info.vector_sizes;

    let lhs_binding = lhs.clone().binding();
    let rhs_binding = rhs.clone().binding();
    let bias_binding = bias.clone().binding();
    let out_binding = out.clone().binding();

    let lhs_view = ViewArg::new_tensor::<GlobalLayout>(
        lhs_binding.clone().into_tensor_arg(),
        GlobalLayoutLaunch::from_handle(
            &lhs_binding,
            vector_sizes.lhs,
            blueprint.lhs_global_layout_config(),
        ),
    );
    let rhs_view = ViewArg::new_tensor::<GlobalLayout>(
        rhs_binding.clone().into_tensor_arg(),
        GlobalLayoutLaunch::from_handle(
            &rhs_binding,
            vector_sizes.rhs,
            blueprint.rhs_global_layout_config(),
        ),
    );
    let acc_view = ViewArg::new_tensor::<GlobalLayout>(
        bias_binding.clone().into_tensor_arg(),
        GlobalLayoutLaunch::from_handle(
            &bias_binding,
            vector_sizes.out,
            blueprint.out_global_layout_config(),
        ),
    );
    let out_view = ViewArg::new_tensor::<GlobalLayout>(
        out_binding.clone().into_tensor_arg(),
        GlobalLayoutLaunch::from_handle(
            &out_binding,
            vector_sizes.out,
            blueprint.out_global_layout_config(),
        ),
    );

    let lhs_batch = VirtualLayoutLaunch::new::<BatchLayout>(BatchLayoutLaunch::from_handle(
        &lhs_binding,
        problem,
    ));
    let rhs_batch = VirtualLayoutLaunch::new::<BatchLayout>(BatchLayoutLaunch::from_handle(
        &rhs_binding,
        problem,
    ));
    let acc_batch = VirtualLayoutLaunch::new::<BatchLayout>(BatchLayoutLaunch::from_handle(
        &bias_binding,
        problem,
    ));
    let out_batch = VirtualLayoutLaunch::new::<BatchLayout>(BatchLayoutLaunch::from_handle(
        &out_binding,
        problem,
    ));

    let inputs = TensorInputsLaunch::new(
        lhs_batch,
        lhs_view,
        rhs_batch,
        rhs_view,
        ComptimeOptionArgs::Some(acc_batch),
        ComptimeOptionArgs::Some(acc_view),
    );
    let output = TensorOutputLaunch::new(out_view, out_batch);

    A::launch::<TensorArgs>(
        client,
        launch_info.cube_dim,
        launch_info.cube_count_plan.resolve(),
        AddressType::U32,
        inputs,
        output,
        (),
        cube_mapping_launch(&launch_info.cube_count_plan),
        blueprint,
        &dtypes,
        &vector_sizes,
    )
    .map_err(|e| classify_setup("launch", e))?;

    client
        .flush()
        .map_err(|e| BiasLaunchError::Other(format!("flush: {e:?}")))?;
    Ok(())
}
