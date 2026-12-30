use alloc::format;

use cubecl::features::TypeUsage;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, StoredTileOperand};
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings};
use cubek_compose::{
    Composable, KernelOperandsLaunch, LaunchOperands, PreparedLaunch, RawOutputsLaunch,
    RawTensorLaunch, VoidDestination,
};
use cubek_std::Hardware;

use crate::scheme::{BlockSize, QuantScheme};

/// Launcher unifying unit-scope quantization and dequantization validation and composable dispatch.
pub struct UnitCodecLauncher;

impl UnitCodecLauncher {
    pub fn check_native_i8_conversion(client: &Client, scheme: &QuantScheme) {
        assert!(
            i8::supported_uses(client).contains(TypeUsage::Conversion),
            "{:?} is not supported for native quantization",
            scheme.value
        );
    }

    pub fn check_scale_ranks(
        values: &TensorBinding,
        scale: &TensorBinding,
        coarser: Option<&TensorBinding>,
        scheme: &QuantScheme,
    ) {
        for (level, binding) in scheme.levels().zip([Some(scale), coarser]) {
            if let Some(binding) = binding
                && level.size != BlockSize::TENSOR
            {
                assert_eq!(
                    binding.strides.len(),
                    values.shape.len(),
                    "a grid of scales should be bound on the values' axes"
                );
            }
        }
    }

    pub fn native_vector_size(
        client: &Client,
        scheme: &QuantScheme,
        input_elem: ElemType,
        output_elem: ElemType,
        input: &TensorBinding,
        output: &TensorBinding,
    ) -> usize {
        let candidates =
            client.io_optimized_vector_sizes(input_elem.size().max(output_elem.size()));
        crate::native_vector_size(
            candidates,
            scheme,
            &input.shape,
            &input.strides,
            &output.strides,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::result_large_err)]
    pub fn launch<P: Composable>(
        client: &Client,
        problem: &P,
        input: TensorBinding,
        input_elem: ElemType,
        in_vec: usize,
        scale: TensorBinding,
        scale_elem: ElemType,
        coarser: Option<TensorBinding>,
        f32_scalars: &[f32],
        raw_outputs: RawOutputsLaunch,
    ) -> Result<(), LaunchError> {
        let hw = Hardware::from_client(client);
        let settings = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: UnitCompositionSettings::DEFAULT
                .units_per_cube_count
                .min(hw.properties.hardware.max_units_per_cube.max(1)),
            ..UnitCompositionSettings::DEFAULT
        });
        let to_launch_error = |decline: Decline| LaunchError::Unknown {
            reason: format!("{decline:?}"),
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        };
        let prepared =
            PreparedLaunch::prepare_composable(&hw, problem, &settings).map_err(to_launch_error)?;
        let launcher = prepared.launcher(client).map_err(to_launch_error)?;
        let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
            RawTensorLaunch::vectorized(input.into_tensor_arg(), input_elem, in_vec),
            Some(RawTensorLaunch::scalar(scale.into_tensor_arg(), scale_elem)),
            coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
            &[],
            f32_scalars,
        );
        prepared
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: [f32::elem_type_native(); 4],
                    output_width_count: 1,
                },
                None,
                (),
                None,
                Some(raw_outputs),
                None,
            )
            .map_err(to_launch_error)
    }
}
