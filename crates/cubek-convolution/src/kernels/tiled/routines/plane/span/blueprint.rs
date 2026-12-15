use crate::kernels::tiled::ConvPlacement;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;

/// What a span launch compiles. A cube's box of rows is the placement's output extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneSpanConvBlueprint {
    pub microkernel: UnitRegistersMatmulMicrokernel,
    pub placement: ConvPlacement,
    /// Whether the taps reach before a position, into the ring.
    pub reads_ring: bool,
}
