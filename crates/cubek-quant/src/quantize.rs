use cubecl::{
    ir::ElemType,
    prelude::*,
    std::{quant::check_scale_bindings, tensor::into_contiguous},
};
use cubek_compose::{RawOutputsLaunch, RawTensorLaunch};

use crate::problem::{QuantizeProblem, UnitCodecLauncher};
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
            let contiguous_pack = input.strides[input.shape.len() - 1 - *dim] == 1;
            let (input, vector_size) = match (contiguous_pack, num_elems >= 2048) {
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
        work_items,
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
