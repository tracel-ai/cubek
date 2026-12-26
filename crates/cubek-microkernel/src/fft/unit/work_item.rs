use cubecl::ir::ElemType;
use cubek_std::operand::FftLayout;

use crate::fft::FftUnitStage;

/// Work item described to [`UnitFftMicrokernel`](super::UnitFftMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitFftWorkItem {
    /// Unit-scope FFT stage (transpose, real pack/post/pre/unpack).
    pub stage: FftUnitStage,
    /// Memory layout of complex boundary tensors (planar or interleaved).
    pub layout: FftLayout,
    /// Zero-based tensor axis index along which the transform runs.
    pub axis_dim: usize,
    /// Floating-point scalar element type stored in input and output buffers.
    pub element: ElemType,
}
