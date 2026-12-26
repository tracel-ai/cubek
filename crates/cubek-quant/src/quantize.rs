use cubecl::{
    features::TypeUsage,
    ir::ElemType,
    prelude::*,
    std::{quant::check_scale_bindings, tensor::into_contiguous},
    tile::launch::{Decline, StoredTileOperand},
};
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings};
use cubek_compose::{
    KernelOperandsLaunch, LaunchOperands, PreparedLaunch, RawOutputsLaunch, RawTensorLaunch,
    VoidDestination,
};
use cubek_std::Hardware;

use crate::problem::QuantizeProblem;
use crate::scale::{inner_level, split_levels};
use crate::scheme::{BlockSize, QuantScheme, QuantStore, QuantValue};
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

    let scale_dtype = ElemType::from_scale_dtype(inner_level(scheme).dtype);
    let (scale, coarser) = split_levels(scales);
    let (out_scale, out_coarser) = split_levels(out_scales);

    match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(_),
            ..
        } => quantize_packed(
            client,
            input,
            scheme,
            scale,
            coarser,
            out_scale,
            out_coarser,
            output,
            input_elem,
            scale_dtype,
        ),
        QuantScheme {
            value: QuantValue::Q8F | QuantValue::Q8S | QuantValue::E4M3 | QuantValue::E5M2,
            store: QuantStore::Native,
            ..
        } => {
            if !i8::supported_uses(client).contains(TypeUsage::Conversion) {
                panic!(
                    "{:?} is not supported for native quantization",
                    scheme.value
                );
            }

            quantize_native(
                client,
                input,
                scheme,
                scale,
                coarser,
                out_scale,
                out_coarser,
                output,
                input_elem,
                scale_dtype,
            )
        }
        QuantScheme {
            store: QuantStore::PackedNative(dim),
            value,
            ..
        } => Err(LaunchError::Unknown {
            reason: format!(
                "{value:?} with PackedNative({dim}) storage is not supported for quantization"
            ),
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        }),
        QuantScheme {
            store: QuantStore::Native,
            value,
            ..
        } => {
            panic!("{value:?} is not supported for native quantization");
        }
    }
}

fn check_scale_ranks(
    values: &TensorBinding,
    scale: &TensorBinding,
    coarser: Option<&TensorBinding>,
    scheme: &QuantScheme,
) {
    if inner_level(scheme).size != BlockSize::TENSOR {
        assert_eq!(
            scale.strides.len(),
            values.shape.len(),
            "a grid of scales should be bound on the values' axes"
        );
    }
    if let (Some(level), Some(coarser)) = (scheme.levels().nth(1), coarser)
        && level.size != BlockSize::TENSOR
    {
        assert_eq!(
            coarser.strides.len(),
            values.shape.len(),
            "a grid of scales should be bound on the values' axes"
        );
    }
}

fn decline_to_launch_error(decline: Decline) -> LaunchError {
    LaunchError::Unknown {
        reason: format!("{decline:?}"),
        backtrace: cubecl_common::backtrace::BackTrace::capture(),
    }
}

fn unit_settings(hw: &Hardware) -> ScopeSettings {
    ScopeSettings::Unit(UnitCompositionSettings {
        units_per_cube_count: UnitCompositionSettings::DEFAULT
            .units_per_cube_count
            .min(hw.properties.hardware.max_units_per_cube.max(1)),
        ..UnitCompositionSettings::DEFAULT
    })
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn quantize_native(
    client: &Client,
    input: TensorBinding,
    scheme: &QuantScheme,
    scale: TensorBinding,
    coarser: Option<TensorBinding>,
    out_scale: TensorBinding,
    out_coarser: Option<TensorBinding>,
    output: TensorBinding,
    input_dtype: ElemType,
    scale_dtype: ElemType,
) -> Result<(), LaunchError> {
    match scheme {
        QuantScheme {
            store: QuantStore::Native,
            ..
        } if !scheme.value.is_index() => {}
        _ => panic!("Unsupported quantization scheme {scheme:?}"),
    }

    check_scale_ranks(&output, &scale, coarser.as_ref(), scheme);
    check_scale_ranks(&output, &out_scale, out_coarser.as_ref(), scheme);

    let num_elems: usize = input.shape.iter().product();
    if num_elems == 0 {
        return Ok(());
    }
    let output_dtype = ElemType::from_quant_value(scheme.value);
    let candidates = client.io_optimized_vector_sizes(input_dtype.size().max(output_dtype.size()));
    let vector_size = crate::native_vector_size(
        candidates,
        scheme,
        &input.shape,
        &input.strides,
        &output.strides,
    );
    let work_items = num_elems / vector_size;
    let (range_min, range_max) = scheme.value.range();
    let has_coarser = coarser.is_some();

    let hw = Hardware::from_client(client);
    let problem = QuantizeProblem {
        work_items,
        input_elem: input_dtype,
        scale_elem: scale_dtype,
        output_elem: output_dtype,
        scheme: *scheme,
        has_coarser,
    };
    let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &unit_settings(&hw))
        .map_err(decline_to_launch_error)?;
    let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;
    let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
        RawTensorLaunch::vectorized(input.into_tensor_arg(), input_dtype, vector_size),
        Some(RawTensorLaunch::scalar(
            scale.into_tensor_arg(),
            input_dtype,
        )),
        coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
        &[],
        &[range_min, range_max],
    );
    let raw_outputs = RawOutputsLaunch::three_raw(
        RawTensorLaunch::vectorized(output.into_tensor_arg(), output_dtype, vector_size),
        Some(RawTensorLaunch::scalar(
            out_scale.into_tensor_arg(),
            scale_dtype,
        )),
        out_coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
    );
    let f32_elem = f32::elem_type_native();
    prepared
        .execute_raw::<VoidDestination, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: [f32_elem; 4],
                output_width_count: 1,
            },
            None,
            (),
            None,
            Some(raw_outputs),
            None,
        )
        .map_err(decline_to_launch_error)
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn quantize_packed(
    client: &Client,
    input: TensorBinding,
    scheme: &QuantScheme,
    scale: TensorBinding,
    coarser: Option<TensorBinding>,
    out_scale: TensorBinding,
    out_coarser: Option<TensorBinding>,
    output: TensorBinding,
    input_dtype: ElemType,
    scale_dtype: ElemType,
) -> Result<(), LaunchError> {
    let num_elems: usize = input.shape.iter().product();

    // Determine if we can use vectorized packing
    let mut can_vectorize = match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(dim),
            ..
        } if !scheme.value.is_index() => {
            // Check if packing dim is contiguous
            let ndims = input.shape.len();
            input.strides[ndims - 1 - *dim] == 1
        }
        QuantScheme { .. } => panic!("Unsupported quantization scheme {scheme:?}"),
    };

    check_scale_ranks(&output, &scale, coarser.as_ref(), scheme);
    check_scale_ranks(&output, &out_scale, out_coarser.as_ref(), scheme);

    let num_quants = scheme.num_quants();
    check_block_size_compat(scheme, num_quants); // 32 / 8 = 4

    let work_items: usize = output.shape.iter().product();
    if num_elems == 0 || work_items == 0 {
        return Ok(());
    }

    // For larger tensors, copying to contiguous memory should be faster than scalar reads.
    // 2048 is a conservative floor for the threshold, could be tuned.
    let input = if !can_vectorize && num_elems >= 2048 {
        can_vectorize = true;
        into_contiguous(client, input, input_dtype).binding()
    } else {
        input
    };

    // Elements to pack are strided, require scalar reads + manual gather
    let vector_size = if can_vectorize { num_quants } else { 1 };
    let (range_min, range_max) = scheme.value.range();
    let output_dtype = packed_storage_elem(scheme);
    let has_coarser = coarser.is_some();

    let hw = Hardware::from_client(client);
    let problem = QuantizeProblem {
        work_items,
        input_elem: input_dtype,
        scale_elem: scale_dtype,
        output_elem: output_dtype,
        scheme: *scheme,
        has_coarser,
    };
    let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &unit_settings(&hw))
        .map_err(decline_to_launch_error)?;
    let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;
    let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
        RawTensorLaunch::vectorized(input.into_tensor_arg(), input_dtype, vector_size),
        Some(RawTensorLaunch::scalar(
            scale.into_tensor_arg(),
            input_dtype,
        )),
        coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
        &[],
        &[range_min, range_max],
    );
    let raw_outputs = RawOutputsLaunch::three_raw(
        RawTensorLaunch::scalar(output.into_tensor_arg(), output_dtype),
        Some(RawTensorLaunch::scalar(
            out_scale.into_tensor_arg(),
            scale_dtype,
        )),
        out_coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
    );
    let f32_elem = f32::elem_type_native();
    prepared
        .execute_raw::<VoidDestination, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: [f32_elem; 4],
                output_width_count: 1,
            },
            None,
            (),
            None,
            Some(raw_outputs),
            None,
        )
        .map_err(decline_to_launch_error)
}
