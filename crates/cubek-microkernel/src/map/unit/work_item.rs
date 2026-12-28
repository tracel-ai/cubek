use cubecl::ir::ElemType;
use cubek_std::operand::PrngDistribution;

use crate::map::QuantCodecKind;

/// Operation performed by a [`UnitMapMicrokernel`](super::UnitMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitMapMode {
    /// Coordinate-seeded pseudorandom draw from the given distribution.
    Generate(PrngDistribution),
    /// Symmetric quantization or dequantization codec.
    Codec(QuantCodecKind),
}

impl UnitMapMode {
    /// Number of output vector lines written per draw iteration.
    pub const fn lines_per_draw_count(self) -> usize {
        match self {
            Self::Generate(distribution) => distribution.lines_per_draw_count(),
            Self::Codec(_) => 1,
        }
    }
}

/// Work item described to [`UnitMapMicrokernel`](super::UnitMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitMapWorkItem {
    /// Mode executed by each unit.
    pub mode: UnitMapMode,
    /// Primary floating-point or output element type.
    pub element: ElemType,
}
