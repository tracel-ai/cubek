use cubecl::{
    ir::ElemType, prelude::TensorBinding, std::tensor::is_contiguous_pitched, tile::launch::Decline,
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
use cubek_microkernel::matmul::MatmulOperand;
use std::marker::PhantomData;

use crate::{
    components::{
        ConvolutionOperation,
        global::{
            args::RuntimeArgs,
            read::strategy::{
                async_full_cyclic::AsyncFullCyclicLoading,
                async_full_strided::AsyncFullStridedLoading, sync_bias::SyncBiasLoading,
            },
        },
    },
    kernels::tiled::ConvDecline,
    routines::{ChannelStrideReader, Routine},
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
where
    LL::SyncStrategy: ChannelStrideReader,
{
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = SimpleArgs;
    type MatmulRoutine = SimpleAlgorithm<LL, LR, SyncBiasLoading>;
    type Args = TensorArgs<RuntimeArgs>;

    fn check_layout(
        _operand: MatmulOperand,
        binding: &TensorBinding,
        _dtype: ElemType,
        _operation: ConvolutionOperation,
    ) -> Result<(), Decline> {
        LL::SyncStrategy::check_channel_stride(binding)
    }
}

impl Routine for SimpleAsyncTmaConv {
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = SimpleArgs;
    type MatmulRoutine = SimpleAlgorithm<AsyncFullTmaLoading, AsyncFullTmaLoading, SyncBiasLoading>;
    type Args = TensorMapArgs<RuntimeArgs>;

    fn check_layout(
        operand: MatmulOperand,
        binding: &TensorBinding,
        dtype: ElemType,
        operation: ConvolutionOperation,
    ) -> Result<(), Decline> {
        check_layout_tma(operand, binding, dtype, operation)
    }

    fn filter_vector_sizes(vector_sizes: AvailableVectorSizes) -> AvailableVectorSizes {
        AvailableVectorSizes {
            lhs: vec![1],
            rhs: vec![1],
            out: vector_sizes.out,
        }
    }
}

const TMA_STRIDE_ALIGN_BYTES: usize = 16;

/// A tensor map reads a weight gradient's output gradient (its `Rhs`) as one `[K, M]` matrix, so
/// only that operand must also be contiguous with padded rows.
fn check_layout_tma(
    operand: MatmulOperand,
    binding: &TensorBinding,
    dtype: ElemType,
    operation: ConvolutionOperation,
) -> Result<(), Decline> {
    let stride_align = TMA_STRIDE_ALIGN_BYTES / dtype.size();
    let (shape, strides) = (&binding.shape, &binding.strides);
    let dim_c = shape.len() - 1;
    let start = binding.handle.offset_start.unwrap_or(0) as usize;

    if strides[dim_c] != 1 {
        return Err(ConvDecline::ChannelStrided.into());
    }
    if !strides[..dim_c]
        .iter()
        .all(|stride| stride % stride_align == 0)
    {
        return Err(ConvDecline::TensorMapStrideUnaligned.into());
    }
    if !start.is_multiple_of(TMA_STRIDE_ALIGN_BYTES) {
        return Err(ConvDecline::TensorMapOffsetUnaligned.into());
    }
    let gradient =
        operation == ConvolutionOperation::BackwardWeight && operand == MatmulOperand::Rhs;
    if gradient && !is_contiguous_pitched(shape, strides) {
        return Err(ConvDecline::TensorMapGradientGapped.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::{
        ir::FloatKind,
        std::tensor::TensorHandle,
        zspace::{Shape, Strides},
    };

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn binding(shape: &[usize], strides: &[usize], start_bytes: u64) -> TensorBinding {
        let client = cubecl::test_device().client();
        let handle = client.empty(1 << 16).offset_start(start_bytes);
        TensorHandle::new(
            handle,
            Shape::from(shape.to_vec()),
            Strides::new(strides),
            F32,
        )
        .binding()
    }

    fn is_declined(
        shape: &[usize],
        strides: &[usize],
        start_bytes: u64,
        operand: MatmulOperand,
        operation: ConvolutionOperation,
    ) -> bool {
        let tensor = binding(shape, strides, start_bytes);
        check_layout_tma(operand, &tensor, F32, operation).is_err()
    }

    const FORWARD: ConvolutionOperation = ConvolutionOperation::Forward;
    const SHAPE: [usize; 4] = [2, 4, 4, 8];

    #[test]
    fn a_contiguous_nhwc_operand_is_readable() {
        assert!(!is_declined(
            &SHAPE,
            &[128, 32, 8, 1],
            0,
            MatmulOperand::Lhs,
            FORWARD
        ));
    }

    #[test]
    fn a_strided_channel_axis_is_declined() {
        assert!(is_declined(
            &SHAPE,
            &[128, 32, 8, 4],
            0,
            MatmulOperand::Lhs,
            FORWARD
        ));
    }

    #[test]
    fn a_stride_off_16_bytes_is_declined() {
        assert!(is_declined(
            &SHAPE,
            &[132, 33, 8, 1],
            0,
            MatmulOperand::Lhs,
            FORWARD
        ));
    }

    #[test]
    fn a_start_off_16_bytes_is_declined() {
        assert!(is_declined(
            &SHAPE,
            &[128, 32, 8, 1],
            4,
            MatmulOperand::Lhs,
            FORWARD
        ));
    }

    #[test]
    fn a_gapped_gradient_is_declined_and_a_gapped_input_is_not() {
        let gapped = [160, 32, 8, 1];
        let backward = ConvolutionOperation::BackwardWeight;
        assert!(is_declined(
            &SHAPE,
            &gapped,
            0,
            MatmulOperand::Rhs,
            backward
        ));
        assert!(!is_declined(
            &SHAPE,
            &gapped,
            0,
            MatmulOperand::Lhs,
            backward
        ));
    }

    #[test]
    fn the_async_copy_routines_decline_a_strided_channel_axis_and_the_sync_ones_read_it() {
        let gapped = binding(&SHAPE, &[256, 64, 16, 2], 0);
        let check = |check: fn(
            MatmulOperand,
            &TensorBinding,
            ElemType,
            ConvolutionOperation,
        ) -> Result<(), Decline>| {
            check(MatmulOperand::Lhs, &gapped, F32, FORWARD).is_err()
        };
        assert!(check(SimpleAsyncCyclicConv::check_layout));
        assert!(check(SimpleAsyncStridedConv::check_layout));
        assert!(!check(SimpleSyncCyclicConv::check_layout));
    }
}
