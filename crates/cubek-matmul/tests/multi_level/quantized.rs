//! Multi-level quantized matmul integration tests covering `Q8S` and `Q4S` under per-tensor and
//! per-block(32) scales.

use cubecl::{
    ir::{ElemType, FloatKind},
    prelude::*,
    quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
    zspace::Shape,
};
use cubek_matmul::{
    definition::{MatmulElems, MatmulSetupError},
    launch::launch_ref,
    multi_level::Strategy as MultiLevel,
    strategy::Strategy,
};
use cubek_std::InputBinding;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, HostMatmul, InputDataType, TestInput, TestOutcome,
    ValidationResult, assert_equals_approx,
};

const F32: ElemType = ElemType::Float(FloatKind::F32);

fn scheme_tensor(value: QuantValue) -> QuantScheme {
    QuantScheme::default()
        .with_levels([BlockScale::per_tensor(ScaleDtype::F32)])
        .with_value(value)
        .with_store(QuantStore::PackedU32(0))
}

fn scheme_block32(value: QuantValue) -> QuantScheme {
    QuantScheme::default()
        .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
        .with_value(value)
        .with_store(QuantStore::PackedU32(0))
}

fn exact_quant_values(
    scheme: &QuantScheme,
    rows: usize,
    cols: usize,
    block: usize,
    seed: usize,
) -> Vec<f32> {
    let peak = scheme.value.range().1 as usize;
    let is_per_tensor = scheme
        .levels()
        .next()
        .is_some_and(|l| l.size == cubecl::quant::scheme::BlockSize::TENSOR);
    let scale = if is_per_tensor {
        // `TestInput` fixes per-tensor scale to `1.0 / max_abs_q`.
        1.0 / peak as f32
    } else {
        2.0f32.powi(-(peak.ilog2() as i32 + 2))
    };
    (0..rows * cols)
        .map(|i| {
            if i % block == 0 {
                return peak as f32 * scale;
            }
            let h = i
                .wrapping_mul(7919)
                .wrapping_add(seed.wrapping_mul(104_729));
            let mag = (h % (peak + 1)) as f32;
            if (h >> 8).is_multiple_of(2) {
                mag * scale
            } else {
                -mag * scale
            }
        })
        .collect()
}

fn build_lhs_binding(
    client: &cubecl::client::Client,
    shape: Shape,
    values: Vec<f32>,
    scheme: QuantScheme,
    quantize_lhs: bool,
) -> InputBinding {
    if !quantize_lhs {
        let t = TestInput::builder(client.clone(), shape)
            .dtype(F32)
            .custom(values)
            .generate_without_host_data();
        return InputBinding::Normal(t.binding(), F32);
    }
    let q = TestInput::builder(client.clone(), shape.clone())
        .dtype(InputDataType::Quantized(scheme))
        .custom(values)
        .generate_test_tensor();
    let meta = q.quantization.expect("quantized lhs");
    InputBinding::Quantized {
        data: q.handle.clone().binding(),
        data_dtype: q.handle.dtype,
        scale: meta.scale.clone().binding(),
        scale_dtype: meta.scale.dtype,
        shape,
        scheme,
    }
}

fn run_quantized_case(
    strategy: Strategy,
    scheme: QuantScheme,
    block: usize,
    m: usize,
    n: usize,
    k: usize,
    quantize_lhs: bool,
) {
    let client = cubecl::test_device().client();
    let lhs_values = exact_quant_values(&scheme, m, k, block, 1);
    // RHS stored row-major as `[n, k]` packed along `k`, then swapped to `[k, n]`.
    let rhs_nk_values = exact_quant_values(&scheme, n, k, block, 2);

    let lhs_binding = build_lhs_binding(
        &client,
        Shape::from(vec![1, m, k]),
        lhs_values.clone(),
        scheme,
        quantize_lhs,
    );

    let rhs_q = TestInput::builder(client.clone(), Shape::from(vec![1, n, k]))
        .dtype(InputDataType::Quantized(scheme))
        .custom(rhs_nk_values.clone())
        .generate_test_tensor();
    let rhs_meta = rhs_q.quantization.expect("quantized rhs");
    let mut rhs_binding = InputBinding::Quantized {
        data: rhs_q.handle.clone().binding(),
        data_dtype: rhs_q.handle.dtype,
        scale: rhs_meta.scale.clone().binding(),
        scale_dtype: rhs_meta.scale.dtype,
        shape: Shape::from(vec![1, n, k]),
        scheme,
    };
    rhs_binding.swap_dims(1, 2);

    let out = TestInput::builder(client.clone(), Shape::from(vec![1, m, n]))
        .dtype(F32)
        .zeros()
        .generate_without_host_data();
    let mut dtypes = MatmulElems::from_single_dtype(F32);

    match launch_ref(
        &strategy,
        &client,
        lhs_binding,
        rhs_binding,
        out.clone().binding(),
        &mut dtypes,
    ) {
        Ok(()) => {
            let rhs_kn: Vec<f32> = (0..k)
                .flat_map(|kk| {
                    let rhs_ref = &rhs_nk_values;
                    (0..n).map(move |nn| rhs_ref[nn * k + kk])
                })
                .collect();
            let lhs_host = HostData::row_major(HostDataVec::F32(lhs_values), Shape::new([1, m, k]));
            let rhs_host = HostData::row_major(HostDataVec::F32(rhs_kn), Shape::new([1, k, n]));
            let expected = HostMatmul::evaluate(&lhs_host, &rhs_host, F32, None);
            let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);
            assert_equals_approx(&actual, &expected, 1e-2)
                .as_test_outcome()
                .enforce();
        }
        Err(MatmulSetupError::Broken(decline)) => panic!("{strategy} broken: {decline}"),
        Err(err) => {
            let reason = format!("{strategy} declined quantized case: {err}");
            TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        }
    }
}

#[test]
fn multi_level_q8s_and_q4s_tensor_and_block32_rhs_only() {
    let cases = [
        (scheme_tensor(QuantValue::Q8S), 37 * 64, 37, 64, 64),
        (scheme_tensor(QuantValue::Q4S), 37 * 64, 37, 64, 64),
        (scheme_block32(QuantValue::Q8S), 32, 37, 64, 64),
        (scheme_block32(QuantValue::Q4S), 32, 37, 64, 64),
    ];
    for (scheme, block, m, n, k) in cases {
        for strategy in [
            Strategy::MultiLevel(MultiLevel::Naive),
            Strategy::MultiLevel(MultiLevel::SimpleCyclicCmma(Default::default())),
        ] {
            run_quantized_case(strategy, scheme, block.min(n * k), m, n, k, false);
        }
    }
}

#[test]
fn multi_level_q8s_and_q4s_block32_both_quantized() {
    for value in [QuantValue::Q8S, QuantValue::Q4S] {
        let scheme = scheme_block32(value);
        for strategy in [
            Strategy::MultiLevel(MultiLevel::Naive),
            Strategy::MultiLevel(MultiLevel::SimpleCyclicCmma(Default::default())),
        ] {
            run_quantized_case(strategy, scheme, 32, 37, 48, 64, true);
        }
    }
}
