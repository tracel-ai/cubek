use cubecl::{self as cubecl, cube, prelude::*};

/// Mathematical transform family executed by a cube-scope FFT microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftKind {
    /// Complex-to-complex transform (forward or inverse).
    Complex,
    /// Real-to-half-spectrum forward transform with runtime signal zero-padding.
    RealForward,
    /// Half-spectrum-to-real inverse transform with Hermitian mirroring and runtime bin padding.
    RealInverse,
}

/// Cube-scope radix-2 butterfly stage executed by [`super::cube::CubeFftMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftCubeStage {
    /// Single-pass in-cube shared-memory radix-2 transform along the full signal axis.
    Direct,
    /// First strided radix-`N1` pass of a four-step decomposition with fused Cooley-Tukey twiddle.
    FourStepRadix1,
    /// Second contiguous in-place radix-`N2` pass of a four-step decomposition.
    FourStepRadix2,
}

/// Unit-scope elementwise stage executed by [`super::unit::UnitFftMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftUnitStage {
    /// Matrix transpose `(N1, N2) -> (N2, N1)` with optional output normalization.
    FourStepTranspose,
    /// Packs real samples `x[0..N]` into complex `y[k] = x[2k] + i * x[2k + 1]`.
    RealPack,
    /// Recovers the conjugate-symmetric half-spectrum `X[0..N/2 + 1]` from packed `Y[0..N/2]`.
    RealPost,
    /// Builds packed `Y[0..N/2]` from the conjugate-symmetric half-spectrum `X[0..N/2 + 1]`.
    RealPre,
    /// Unpacks inverse packed complex `y[0..N/2]` into real samples `x[0..N]` with scaling.
    RealUnpack,
}

/// Operand identifier reported during FFT vectorization negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftOperand {
    /// Primary input operand.
    Input,
    /// Primary output operand.
    Output,
}

/// Largest power of two at most `n`, or `0` when `n == 0`.
pub(crate) const fn floor_power_of_two(n: usize) -> usize {
    match n == 0 {
        true => 0,
        false => 1usize << (usize::BITS - 1 - n.leading_zeros()),
    }
}

/// Computes the flat buffer offset of batch window `window_index` along every axis of `tensor`
/// other than `axis_dim`.
#[cube]
pub(crate) fn window_base_offset<F: Numeric>(
    tensor: &Tensor<F>,
    window_index: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) -> usize {
    let mut batch_offset = 0usize.runtime();
    let mut temp_idx = window_index;
    #[unroll]
    for axis in 0..rank {
        if comptime!(axis != axis_dim) {
            let size = tensor.shape(axis);
            let stride = tensor.stride(axis);
            let coord = temp_idx % size;
            batch_offset += coord * stride;
            temp_idx /= size;
        }
    }
    batch_offset
}

/// Reads element `idx` (with interleaved scalar `component` offset `0` or `1`) along the
/// transform axis when `idx < limit`, returning `0.0` otherwise.
///
/// The component offset is applied strictly in scalar index arithmetic rather than shifting the
/// underlying buffer binding by 4 bytes, preserving alignment on WebGPU backends.
#[cube]
pub(crate) fn read_axis_checked<F: Float>(
    tensor: &Tensor<F>,
    base: usize,
    stride: usize,
    limit: usize,
    idx: usize,
    #[comptime] component: usize,
) -> F {
    if idx < limit {
        tensor[base + idx * stride + component]
    } else {
        F::new(0.0)
    }
}

/// Writes `value` to element `idx` (with interleaved scalar `component` offset `0` or `1`) along
/// the transform axis when `idx < limit`.
#[cube]
pub(crate) fn write_axis_checked<F: Float>(
    tensor: &mut Tensor<F>,
    base: usize,
    stride: usize,
    limit: usize,
    idx: usize,
    value: F,
    #[comptime] component: usize,
) {
    if idx < limit {
        tensor[base + idx * stride + component] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::{FftCubeStage, FftKind, FftOperand, FftUnitStage, floor_power_of_two};

    #[test]
    fn floor_power_of_two_rounds_down_and_handles_zero() {
        assert_eq!(floor_power_of_two(0), 0);
        assert_eq!(floor_power_of_two(1), 1);
        assert_eq!(floor_power_of_two(2), 2);
        assert_eq!(floor_power_of_two(3), 2);
        assert_eq!(floor_power_of_two(6144), 4096);
        assert_eq!(floor_power_of_two(8192), 8192);
        assert_eq!(floor_power_of_two(12672), 8192);
    }

    #[test]
    fn fft_descriptor_enums_have_distinct_variants() {
        assert_ne!(FftKind::Complex, FftKind::RealForward);
        assert_ne!(FftKind::RealForward, FftKind::RealInverse);
        assert_ne!(FftCubeStage::Direct, FftCubeStage::FourStepRadix1);
        assert_ne!(FftCubeStage::FourStepRadix1, FftCubeStage::FourStepRadix2);
        assert_ne!(FftUnitStage::FourStepTranspose, FftUnitStage::RealPack);
        assert_ne!(FftUnitStage::RealPost, FftUnitStage::RealPre);
        assert_ne!(FftUnitStage::RealPre, FftUnitStage::RealUnpack);
        assert_ne!(FftOperand::Input, FftOperand::Output);
    }
}
