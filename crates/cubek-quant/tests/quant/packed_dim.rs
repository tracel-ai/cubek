//! Regression test for `QuantStore::PackedU32(dim)` with `dim > 0` (packing along an axis other
//! than the innermost one).

use cubecl::{
    ir::{ElemType, FloatKind, UIntKind},
    prelude::*,
    std::tensor::TensorHandle,
    zspace::shape,
};
use cubek_quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

use super::harness::f32_tensor;

/// Round-trips an `[8, 4]` `Q8S` tensor packed along axis 0 (`PackedU32(1)`, 4 values per `u32`
/// word) under per-block `[4, 4]` scales.
///
/// Allocates the packed output with shape `[2, 4]` directly instead of `quant_layout::values_shape`
/// because `quant_layout::values_shape` hardcodes the last axis.
#[test]
fn packed_u32_outer_dim_round_trip_q8s_block() {
    let client = cubecl::test_device().client();
    let f32_elem = ElemType::Float(FloatKind::F32);
    let u32_elem = ElemType::UInt(UIntKind::U32);
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::PackedU32(1))
        .with_levels([BlockScale::per_block([4, 4], ScaleDtype::F32)]);

    let logical = shape![8, 4];
    let scales_data = [1.0f32, 2.0f32];
    let data: Vec<f32> = (0..32)
        .map(|i| {
            let block = i / 16;
            let code = ((i % 7) as i32 - 3) as f32;
            code * scales_data[block]
        })
        .collect();

    let input = f32_tensor(&client, &data, logical.clone());
    let scale_in = f32_tensor(&client, &scales_data, shape![2, 1]);
    let values = TensorHandle::zeros(&client, shape![2, 4], u32_elem);
    let scale_out = TensorHandle::zeros(&client, shape![2, 1], f32_elem);

    cubek_quant::quantize::launch_ref(
        &client,
        input.binding(),
        values.clone().binding(),
        &[scale_in.binding()],
        &[scale_out.clone().binding()],
        &scheme,
        f32_elem,
    )
    .expect("quantize PackedU32(1) launch");

    let out = TensorHandle::zeros(&client, logical, f32_elem);
    cubek_quant::dequantize::launch_ref(
        &client,
        values.binding(),
        out.clone().binding(),
        &[scale_out.binding()],
        &scheme,
        f32_elem,
    )
    .expect("dequantize PackedU32(1) launch");

    let bytes = client.read_one_unchecked_tensor(out.into_copy_descriptor());
    let got = f32::from_bytes(&bytes);
    assert_eq!(got, data.as_slice(), "PackedU32(1) round-trip mismatch");
}
