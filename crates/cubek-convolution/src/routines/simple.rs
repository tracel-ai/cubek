use cubecl::{
    ir::ElemType,
    prelude::TensorBinding,
    std::tensor::is_contiguous_pitched,
    zspace::{Shape, Strides},
};
use cubek_matmul::multi_level::tile::{ColMajorTilingOrder, RowMajorTilingOrder};
use cubek_matmul::{
    definition::AvailableVectorSizes,
    multi_level::{
        args::{TensorArgs, TensorMapArgs},
        components::global::read::{
            FullLoadingStrategy, async_full_tma::AsyncFullTmaLoading,
            sync_full_cyclic::SyncFullCyclicLoading, sync_full_strided::SyncFullStridedLoading,
            sync_full_tilewise::SyncFullTilewiseLoading,
        },
        definition::BatchMatmulBlueprint,
        routines::batch::simple::{SimpleAlgorithm, SimpleArgs},
    },
};
use std::marker::PhantomData;

use crate::{
    components::{
        ConvSetupError, ConvolutionOperation,
        global::{
            args::RuntimeArgs,
            read::strategy::{
                async_full_cyclic::AsyncFullCyclicLoading,
                async_full_strided::AsyncFullStridedLoading, sync_bias::SyncBiasLoading,
            },
        },
    },
    routines::Routine,
};

/// Cmma convolution
pub struct SimpleConv<LL: FullLoadingStrategy<RuntimeArgs>, LR: FullLoadingStrategy<RuntimeArgs>> {
    _loader: PhantomData<(LL, LR)>,
}

pub type SimpleSyncCyclicConv = SimpleConv<
    SyncFullCyclicLoading<RowMajorTilingOrder>,
    SyncFullCyclicLoading<ColMajorTilingOrder>,
>;
pub type SimpleSyncStridedConv = SimpleConv<SyncFullStridedLoading, SyncFullStridedLoading>;
pub type SimpleSyncTilewiseConv = SimpleConv<
    SyncFullTilewiseLoading<RowMajorTilingOrder>,
    SyncFullTilewiseLoading<ColMajorTilingOrder>,
>;
pub type SimpleAsyncCyclicConv = SimpleConv<
    AsyncFullCyclicLoading<RowMajorTilingOrder>,
    AsyncFullCyclicLoading<ColMajorTilingOrder>,
>;
pub type SimpleAsyncStridedConv = SimpleConv<AsyncFullStridedLoading, AsyncFullStridedLoading>;

pub struct SimpleAsyncTmaConv;

impl<
    LL: FullLoadingStrategy<RuntimeArgs>,
    LR: FullLoadingStrategy<RuntimeArgs, SyncStrategy = LL::SyncStrategy>,
> Routine for SimpleConv<LL, LR>
{
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = SimpleArgs;
    type MatmulRoutine = SimpleAlgorithm<LL, LR, SyncBiasLoading>;
    type Args = TensorArgs<RuntimeArgs>;
}

impl Routine for SimpleAsyncTmaConv {
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = SimpleArgs;
    type MatmulRoutine = SimpleAlgorithm<AsyncFullTmaLoading, AsyncFullTmaLoading, SyncBiasLoading>;
    type Args = TensorMapArgs<RuntimeArgs>;

    fn check_layout(
        binding: &TensorBinding,
        dtype: ElemType,
        operation: ConvolutionOperation,
    ) -> Result<(), ConvSetupError> {
        check_layout_tma(&binding.shape, &binding.strides, dtype, operation)
    }

    fn filter_vector_sizes(vector_sizes: AvailableVectorSizes) -> AvailableVectorSizes {
        AvailableVectorSizes {
            lhs: vec![1],
            rhs: vec![1],
            out: vector_sizes.out,
        }
    }
}

const TMA_STRIDE_ALIGN: usize = 16;

fn check_layout_tma(
    shape: &Shape,
    strides: &Strides,
    dtype: ElemType,
    operation: ConvolutionOperation,
) -> Result<(), ConvSetupError> {
    let stride_align = TMA_STRIDE_ALIGN / dtype.size();
    let dim_c = shape.len() - 1;

    if strides[dim_c] != 1 {
        return Err(ConvSetupError::Layout(
            "a tensor map needs the channel axis contiguous",
        ));
    }
    if !strides[..dim_c]
        .iter()
        .all(|stride| stride % stride_align == 0)
    {
        return Err(ConvSetupError::Layout(
            "a tensor map needs every stride a multiple of 16 bytes",
        ));
    }
    if operation == ConvolutionOperation::BackwardWeight && !is_contiguous_pitched(shape, strides) {
        return Err(ConvSetupError::Layout(
            "the weight gradient's tensor map needs a contiguous, pitched operand",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn check(shape: &[usize], strides: &[usize], operation: ConvolutionOperation) -> bool {
        matches!(
            check_layout_tma(
                &Shape::from(shape.to_vec()),
                &Strides::new(strides),
                F32,
                operation
            ),
            Err(ConvSetupError::Layout(_))
        )
    }

    #[test]
    fn a_contiguous_nhwc_operand_is_readable() {
        assert!(!check(
            &[2, 4, 4, 8],
            &[160, 40, 8, 1],
            ConvolutionOperation::Forward
        ));
    }

    #[test]
    fn a_strided_channel_axis_is_declined() {
        assert!(check(
            &[2, 4, 4, 8],
            &[128, 32, 8, 4],
            ConvolutionOperation::Forward
        ));
    }

    #[test]
    fn a_stride_off_16_bytes_is_declined() {
        assert!(check(
            &[2, 4, 4, 8],
            &[132, 33, 8, 1],
            ConvolutionOperation::Forward
        ));
    }

    #[test]
    fn a_gapped_weight_gradient_operand_is_declined() {
        assert!(check(
            &[2, 4, 4, 8],
            &[160, 40, 8, 1],
            ConvolutionOperation::BackwardWeight
        ));
    }
}
