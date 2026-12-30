use cubecl::ir::ElemType;
use cubek_std::operand::PrngDistribution;

/// Work item described to [`PlaneMapMicrokernel`](super::PlaneMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneMapWorkItem {
    /// Pseudorandom distribution drawn by each lane of the plane.
    pub distribution: PrngDistribution,
    /// Output element type written by the draw.
    pub element: ElemType,
}
