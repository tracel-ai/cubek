#![allow(missing_docs)] // pub cube modules

use cubecl::ir::ElemType;
use cubecl::std::quant::{check_scale_bindings, unpack_cast_u32};
use cubecl::std::tensor::View;
use cubecl::tile::launch::{Decline, StoredTileOperand};
use cubecl::{features::TypeUsage, prelude::*, tensor_vector_size_parallel};
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings};
use cubek_compose::{
    KernelOperandsLaunch, LaunchOperands, PreparedLaunch, RawOutputsLaunch, RawTensorLaunch,
    VoidDestination,
};
use cubek_std::Hardware;

use crate::problem::DequantizeProblem;
use crate::scale::{Scales, inner_level, split_levels};
use crate::scheme::{BlockSize, QuantScheme, QuantStore, QuantValue};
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

    let scale_dtype: ElemType = ElemType::from_scale_dtype(inner_level(scheme).dtype);
    let (scale, coarser) = split_levels(scales);

    match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(_),
            ..
        } => dequantize_packed(
            client,
            input,
            *scheme,
            scale,
            coarser,
            output,
            output_dtype,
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

            dequantize_native(
                client,
                input,
                *scheme,
                scale,
                coarser,
                output,
                output_dtype,
                scale_dtype,
            )
        }
        QuantScheme {
            store: QuantStore::PackedNative(dim),
            value,
            ..
        } => Err(LaunchError::Unknown {
            reason: format!(
                "{value:?} with PackedNative({dim}) storage is not supported for dequantization"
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
fn dequantize_packed(
    client: &Client,
    input: TensorBinding,
    scheme: QuantScheme,
    scale: TensorBinding,
    coarser: Option<TensorBinding>,
    output: TensorBinding,
    output_dtype: ElemType,
    scale_dtype: ElemType,
) -> Result<(), LaunchError> {
    match scheme {
        QuantScheme {
            store: QuantStore::PackedU32(_),
            ..
        } if !scheme.value.is_index() => {}
        QuantScheme { .. } => panic!("Unsupported quantization scheme {scheme:?}"),
    }

    check_scale_ranks(&input, &scale, coarser.as_ref(), &scheme);

    let num_elems_input: usize = input.shape.iter().product();
    if num_elems_input == 0 {
        return Ok(());
    }
    let input_dtype = packed_storage_elem(&scheme);
    let mut vector_size_in = tensor_vector_size_parallel(
        client.io_optimized_vector_sizes(input_dtype.size()),
        &input.shape,
        &input.strides,
        input.shape.len() - 1,
    );
    let num_quants = scheme.num_quants();
    let vector_size_out = num_quants;
    let rank = output.shape.len();

    if !output.shape[rank - 1].is_multiple_of(vector_size_out) {
        vector_size_in = 1;
    }

    let work_items = num_elems_input / vector_size_in;
    let has_coarser = coarser.is_some();

    let hw = Hardware::from_client(client);
    let problem = DequantizeProblem {
        work_items,
        input_elem: input_dtype,
        scale_elem: scale_dtype,
        output_elem: output_dtype,
        scheme,
        has_coarser,
    };
    let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &unit_settings(&hw))
        .map_err(decline_to_launch_error)?;
    let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;
    let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
        RawTensorLaunch::vectorized(input.into_tensor_arg(), input_dtype, vector_size_in),
        Some(RawTensorLaunch::scalar(
            scale.into_tensor_arg(),
            scale_dtype,
        )),
        coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
        &[],
        &[],
    );
    let raw_outputs = RawOutputsLaunch::one_raw(RawTensorLaunch::vectorized(
        output.into_tensor_arg(),
        output_dtype,
        vector_size_out,
    ));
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
fn dequantize_native(
    client: &Client,
    input: TensorBinding,
    scheme: QuantScheme,
    scale: TensorBinding,
    coarser: Option<TensorBinding>,
    output: TensorBinding,
    output_dtype: ElemType,
    scale_dtype: ElemType,
) -> Result<(), LaunchError> {
    match scheme {
        QuantScheme {
            store: QuantStore::Native,
            ..
        } if !scheme.value.is_index() => {}
        QuantScheme { .. } => panic!("Unsupported quantization scheme {scheme:?}"),
    }

    check_scale_ranks(&input, &scale, coarser.as_ref(), &scheme);

    let num_elems: usize = input.shape.iter().product();
    if num_elems == 0 {
        return Ok(());
    }
    let input_dtype = ElemType::from_quant_value(scheme.value);
    let candidates = client.io_optimized_vector_sizes(input_dtype.size().max(output_dtype.size()));
    let vector_size = crate::native_vector_size(
        candidates,
        &scheme,
        &input.shape,
        &input.strides,
        &output.strides,
    );
    let work_items = num_elems / vector_size;
    let has_coarser = coarser.is_some();

    let hw = Hardware::from_client(client);
    let problem = DequantizeProblem {
        work_items,
        input_elem: input_dtype,
        scale_elem: scale_dtype,
        output_elem: output_dtype,
        scheme,
        has_coarser,
    };
    let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &unit_settings(&hw))
        .map_err(decline_to_launch_error)?;
    let launcher = prepared.launcher(client).map_err(decline_to_launch_error)?;
    let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
        RawTensorLaunch::vectorized(input.into_tensor_arg(), input_dtype, vector_size),
        Some(RawTensorLaunch::scalar(
            scale.into_tensor_arg(),
            scale_dtype,
        )),
        coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
        &[],
        &[],
    );
    let raw_outputs = RawOutputsLaunch::one_raw(RawTensorLaunch::vectorized(
        output.into_tensor_arg(),
        output_dtype,
        vector_size,
    ));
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
