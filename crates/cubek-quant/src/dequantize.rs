#![allow(missing_docs)] // pub cube modules

use cubecl::ir::ElemType;
use cubecl::std::quant::{check_scale_bindings, unpack_cast_u32};
use cubecl::std::tensor::View;
use cubecl::{prelude::*, tensor_vector_size_parallel};
use cubek_compose::{RawOutputsLaunch, RawTensorLaunch};

use crate::launcher::UnitCodecLauncher;
use crate::problem::DequantizeProblem;
use crate::scale::{Scales, inner_level, split_levels};
use crate::scheme::{QuantScheme, QuantStore, QuantValue};
use crate::utils::packed_storage_elem;

/// Dequantize the value at a specified position using the provided quantization scheme.
///
/// Returns a vector of floating-point values. The number of values in the vector depends on the number of packed
/// values in the stored quantization type.
#[cube]
pub fn dequantize_symmetric_packed_values<
    F: Float,
    NF: Size,
    FS: CubePrimitive,
    QI: Int,
    NQ: Size,
>(
    position: usize,
    values: &View<Vector<QI, NQ>, usize>,
    scales: &Scales<'_, '_, FS>,
    #[comptime] scheme: QuantScheme,
) -> Array<Vector<F, NF>> {
    dequantize_symmetric_packed_value_at::<F, NF, FS, QI, NQ>(
        position,
        values.read(position),
        scales,
        scheme,
    )
}

/// Dequantize a single value using the scale at the specified position.
///
/// Returns a vector of floating-point values. The number of values in the vector depends on the number of packed
/// values in the stored quantization type.
#[cube]
pub fn dequantize_symmetric_packed_value_at<
    F: Float,
    NF: Size,
    FS: CubePrimitive,
    QI: Int,
    NQ: Size,
>(
    position: usize,
    values: Vector<QI, NQ>,
    scales: &Scales<'_, '_, FS>,
    #[comptime] scheme: QuantScheme,
) -> Array<Vector<F, NF>> {
    dequantize_symmetric_packed_value::<F, NF, FS, QI, NQ>(values, scales, position, scheme)
}

/// Dequantize a single packed value using the scale provided.
///
/// Returns a vector of floating-point values. The number of values in the vector depends on the number of packed
/// values in the stored quantization type.
#[cube]
pub fn dequantize_symmetric_packed_value<
    F: Float,
    NF: Size,
    FS: CubePrimitive,
    QS: Int,
    NQ: Size,
>(
    values: Vector<QS, NQ>,
    scales: &Scales<'_, '_, FS>,
    position: usize,
    #[comptime] scheme: QuantScheme,
) -> Array<Vector<F, NF>> {
    let vector_size_values = values.vector_size();
    let num_quants = scheme.num_quants();
    let mut tmp = Array::new(vector_size_values);

    #[unroll]
    for i in 0..vector_size_values {
        let floats = unpack_cast_u32::<F, Const<1>, NF>(
            Vector::cast_from(values.extract(i)),
            ComptimeOption::new_None(),
            scheme,
        );
        let scale = scales.read((position * vector_size_values) + i * num_quants);
        tmp[i] = scale.dequantize_symmetric::<F, NF>(floats);
    }

    tmp
}

#[allow(clippy::result_large_err)]
/// Convert the tensor back to a higher precision data type.
pub fn launch_ref(
    client: &Client,
    input: TensorBinding,
    output: TensorBinding,
    scales: &[TensorBinding],
    scheme: &QuantScheme,
    output_dtype: ElemType,
) -> Result<(), LaunchError> {
    check_scale_bindings(scheme, scales.len());

    let scale_elem = ElemType::from_scale_dtype(inner_level(scheme).dtype);
    let (scale, coarser) = split_levels(scales);
    let num_elems: usize = input.shape.iter().product();

    let (input_elem, in_vec, out_vec) = match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(dim),
            ..
        } => {
            assert!(
                !scheme.value.is_index(),
                "Unsupported quantization scheme {scheme:?}"
            );
            UnitCodecLauncher::check_scale_ranks(&input, &scale, coarser.as_ref(), scheme);
            if num_elems == 0 {
                return Ok(());
            }
            let input_elem = packed_storage_elem(scheme);
            let num_quants = scheme.num_quants();
            assert_eq!(
                input.shape.len(),
                output.shape.len(),
                "packed dequantization requires input and output to share rank"
            );
            let last = output.shape.len() - 1;
            assert_eq!(
                output.shape[last],
                input.shape[last] * num_quants,
                "packed dequantization requires output.shape[last] == input.shape[last] * num_quants"
            );
            let pack_axis = output.shape.len() - 1 - *dim;
            let aligned_out = tensor_vector_size_parallel(
                [num_quants, 1].into_iter(),
                &output.shape,
                &output.strides,
                pack_axis,
            ) == num_quants;
            let (in_vec, out_vec) = match aligned_out {
                true => (
                    tensor_vector_size_parallel(
                        client.io_optimized_vector_sizes(input_elem.size()),
                        &input.shape,
                        &input.strides,
                        input.shape.len() - 1,
                    ),
                    num_quants,
                ),
                false => (1, 1),
            };
            (input_elem, in_vec, out_vec)
        }
        QuantScheme {
            value: QuantValue::Q8F | QuantValue::Q8S | QuantValue::E4M3 | QuantValue::E5M2,
            store: QuantStore::Native,
            ..
        } => {
            UnitCodecLauncher::check_native_i8_conversion(client, scheme);
            UnitCodecLauncher::check_scale_ranks(&input, &scale, coarser.as_ref(), scheme);
            if num_elems == 0 {
                return Ok(());
            }
            let input_elem = ElemType::from_quant_value(scheme.value);
            let vec_size = UnitCodecLauncher::native_vector_size(
                client,
                scheme,
                input_elem,
                output_dtype,
                &input,
                &output,
            );
            (input_elem, vec_size, vec_size)
        }
        QuantScheme {
            store: QuantStore::PackedNative(dim),
            value,
            ..
        } => {
            return Err(LaunchError::Unknown {
                reason: format!(
                    "{value:?} with PackedNative({dim}) storage is not supported for dequantization"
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

    let problem = DequantizeProblem {
        work_item_count: num_elems / in_vec,
        input_elem,
        scale_elem,
        output_elem: output_dtype,
        scheme: *scheme,
        has_coarser: coarser.is_some(),
    };
    let raw_outputs = RawOutputsLaunch::one_raw(RawTensorLaunch::vectorized(
        output.into_tensor_arg(),
        output_dtype,
        out_vec,
    ));
    UnitCodecLauncher::launch(
        client,
        &problem,
        input,
        input_elem,
        in_vec,
        scale,
        scale_elem,
        coarser,
        &[],
        raw_outputs,
    )
}
