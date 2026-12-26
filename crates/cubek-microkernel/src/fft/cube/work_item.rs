use cubecl::ir::ElemType;
use cubek_std::operand::FftLayout;

use crate::fft::{FftCubeStage, FftKind};

/// Work item described to [`CubeFftMicrokernel`](super::CubeFftMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeFftWorkItem {
    /// Transform family (complex, real forward, or real inverse).
    pub kind: FftKind,
    /// Cube-scope radix-2 stage within direct or four-step execution.
    pub stage: FftCubeStage,
    /// Memory layout of complex operands (planar or interleaved).
    pub layout: FftLayout,
    /// Whether this stage runs the inverse transform (`+2pi` twiddle sign).
    pub inverse: bool,
    /// Power-of-two radix-2 transform length staged in shared memory for this cube pass.
    pub fft_len_count: usize,
    /// Zero-based tensor axis index along which the transform runs.
    pub axis_dim: usize,
    /// Floating-point scalar element type stored in input and output buffers.
    pub element: ElemType,
}
