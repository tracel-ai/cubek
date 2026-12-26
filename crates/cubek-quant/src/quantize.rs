use cubecl::{
    ir::ElemType,
    prelude::*,
    std::{quant::check_scale_bindings, tensor::into_contiguous},
    tensor_vector_size_parallel,
};
use cubek_compose::{RawOutputsLaunch, RawTensorLaunch};

use crate::launcher::UnitCodecLauncher;
use crate::problem::QuantizeProblem;
use crate::scale::{inner_level, split_levels};
use crate::scheme::{QuantScheme, QuantStore, QuantValue};
use crate::utils::{check_block_size_compat, packed_storage_elem};

#[allow(clippy::result_large_err)]
pub fn launch_ref(
    client: &Client,
    input: TensorBinding,
    output: TensorBinding,
    scales: &[TensorBinding],
    out_scales: &[TensorBinding],
    scheme: &QuantScheme,
    input_elem: ElemType,
) -> Result<(), LaunchError> {
    check_scale_bindings(scheme, scales.len());
    check_scale_bindings(scheme, out_scales.len());

    let scale_elem = ElemType::from_scale_dtype(inner_level(scheme).dtype);
    let (scale, coarser) = split_levels(scales);
    let (out_scale, out_coarser) = split_levels(out_scales);
    let num_elems: usize = input.shape.iter().product();

    let (input, output_elem, in_vec, out_vec, work_items) = match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(dim),
            ..
        } => {
            assert!(
                !scheme.value.is_index(),
                "Unsupported quantization scheme {scheme:?}"
            );
            UnitCodecLauncher::check_scale_ranks(&output, &scale, coarser.as_ref(), scheme);
            UnitCodecLauncher::check_scale_ranks(&output, &out_scale, out_coarser.as_ref(), scheme);
            let num_quants = scheme.num_quants();
            check_block_size_compat(scheme, num_quants);
            let work_items: usize = output.shape.iter().product();
            if num_elems == 0 || work_items == 0 {
                return Ok(());
            }
            assert_eq!(
                input.shape.len(),
                output.shape.len(),
                "packed quantization requires input and output to share rank"
            );
            let last = input.shape.len() - 1;
            assert_eq!(
                input.shape[last],
                output.shape[last] * num_quants,
                "packed quantization requires input.shape[last] == output.shape[last] * num_quants"
            );
            let pack_axis = input.shape.len() - 1 - *dim;
            let aligned_pack = tensor_vector_size_parallel(
                [num_quants, 1].into_iter(),
                &input.shape,
                &input.strides,
                pack_axis,
            ) == num_quants;
            let (input, vector_size) = match (aligned_pack, num_elems >= 2048) {
                (true, _) => (input, num_quants),
                (false, true) => (
                    into_contiguous(client, input, input_elem).binding(),
                    num_quants,
                ),
                (false, false) => (input, 1),
            };
            (
                input,
                packed_storage_elem(scheme),
                vector_size,
                1,
                work_items,
            )
        }
        QuantScheme {
            value: QuantValue::Q8F | QuantValue::Q8S | QuantValue::E4M3 | QuantValue::E5M2,
            store: QuantStore::Native,
            ..
        } => {
            UnitCodecLauncher::check_native_i8_conversion(client, scheme);
            UnitCodecLauncher::check_scale_ranks(&output, &scale, coarser.as_ref(), scheme);
            UnitCodecLauncher::check_scale_ranks(&output, &out_scale, out_coarser.as_ref(), scheme);
            if num_elems == 0 {
                return Ok(());
            }
            let output_elem = ElemType::from_quant_value(scheme.value);
            let vector_size = UnitCodecLauncher::native_vector_size(
                client,
                scheme,
                input_elem,
                output_elem,
                &input,
                &output,
            );
            (
                input,
                output_elem,
                vector_size,
                vector_size,
                num_elems / vector_size,
            )
        }
        QuantScheme {
            store: QuantStore::PackedNative(dim),
            value,
            ..
        } => {
            return Err(LaunchError::Unknown {
                reason: format!(
                    "{value:?} with PackedNative({dim}) storage is not supported for quantization"
                ),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        QuantScheme {
            store: QuantStore::Native,
            value,
            ..
        } => {
            panic!("{value:?} is not supported for native quantization");
        }
    };

    let (range_min, range_max) = scheme.value.range();
    let problem = QuantizeProblem {
        work_item_count: work_items,
        input_elem,
        scale_elem,
        output_elem,
        scheme: *scheme,
        has_coarser: coarser.is_some(),
    };
    let raw_outputs = RawOutputsLaunch::three_raw(
        RawTensorLaunch::vectorized(output.into_tensor_arg(), output_elem, out_vec),
        Some(RawTensorLaunch::scalar(
            out_scale.into_tensor_arg(),
            scale_elem,
        )),
        out_coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
    );
    UnitCodecLauncher::launch(
        client,
        &problem,
        input,
        input_elem,
        in_vec,
        scale,
        input_elem,
        coarser,
        &[range_min, range_max],
        raw_outputs,
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use cubecl::{
        prelude::*,
        std::tensor::TensorHandle,
        zspace::{shape, strides},
    };

    use crate::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

    #[test]
    fn packed_u32_row_padded_quantize_and_dequantize_round_trip() {
        let client = cubecl::test_device().client();
        let f32_elem = f32::elem_type_native();
        let u32_elem = u32::elem_type_native();
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);

        // Backing buffer of 4 rows with row stride 10 (misaligned for num_quants=4).
        let mut backing = vec![-99.0f32; 4 * 10];
        for r in 0..4 {
            for c in 0..8 {
                backing[r * 10 + c] = (r * 8 + c) as f32 - 15.0;
            }
        }
        let in_handle = TensorHandle::new(
            client.create_from_slice(f32::as_bytes(&backing)),
            shape![4, 8],
            strides![10, 1],
            f32_elem,
        );
        let scale_in = TensorHandle::new_contiguous(
            shape![1],
            client.create_from_slice(f32::as_bytes(&[1.0f32])),
            f32_elem,
        );
        let packed_out = TensorHandle::zeros(&client, shape![4, 2], u32_elem);
        let scale_out = TensorHandle::zeros(&client, shape![1], f32_elem);

        super::launch_ref(
            &client,
            in_handle.binding(),
            packed_out.clone().binding(),
            &[scale_in.binding()],
            &[scale_out.clone().binding()],
            &scheme,
            f32_elem,
        )
        .expect("row-padded packed quantize succeeds");

        // Row-padded output buffer `[4, 8]` with strides `[10, 1]` poisoned with sentinels.
        let out_backing = vec![777.0f32; 4 * 10];
        let out_handle = TensorHandle::new(
            client.create_from_slice(f32::as_bytes(&out_backing)),
            shape![4, 8],
            strides![10, 1],
            f32_elem,
        );
        crate::dequantize::launch_ref(
            &client,
            packed_out.binding(),
            out_handle.clone().binding(),
            &[scale_out.binding()],
            &scheme,
            f32_elem,
        )
        .expect("row-padded packed dequantize succeeds");

        let bytes = client.read_one(out_handle.handle).expect("reads back");
        let actual = f32::from_bytes(&bytes);
        for r in 0..4 {
            for c in 0..8 {
                let expected = (r * 8 + c) as f32 - 15.0;
                assert_eq!(actual[r * 10 + c], expected, "mismatch at ({r}, {c})");
            }
            // Padding columns must remain untouched.
            assert_eq!(actual[r * 10 + 8], 777.0, "padding overwritten at ({r}, 8)");
            assert_eq!(actual[r * 10 + 9], 777.0, "padding overwritten at ({r}, 9)");
        }
    }
}
