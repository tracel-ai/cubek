//! Pointwise map operations ([`MapOp`]).

use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Dimension;
use cubek_std::band::BandVisibility;
use cubek_std::operand::PrngDistribution;

/// Pointwise operation whose output at each point depends only on input values at that point and
/// its coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapOp {
    /// Passes the input through unchanged.
    Identity,
    /// Converts values to the output operand's element type.
    Cast,
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Elementwise division by the extent of `dim` in the composition's space, cast to float.
    DivExtent {
        /// Dimension whose extent divides each element of the input operand.
        dim: Dimension,
    },
    /// Reciprocal square root with additive epsilon (`1 / sqrt(x + eps)`), reading `x` from its
    /// first input operand and `eps` from its second input operand.
    RsqrtEps,
    /// Sigmoid-weighted linear unit (`x * sigmoid(x)`).
    Silu,
    /// Selects coordinate `index` along role dimension `dim`, dropping `dim` from the output
    /// subspace.
    Restrict {
        /// Dimension whose indices distinguish distinct roles.
        dim: Dimension,
        /// Coordinate index selected along `dim`.
        index: usize,
    },
    /// Base-2 exponential.
    Exp2,
    /// Diagonal or sliding-window band mask over a score matrix, optionally combined with an
    /// external mask operand or per-sequence attended-length bounds.
    BandMask {
        /// Which steps along the step axis each row sees.
        visibility: BandVisibility,
        /// Whether an external mask operand is applied alongside the band.
        has_external_mask: bool,
        /// Whether per-sequence attended lengths bound visible steps at runtime.
        has_lengths: bool,
    },
    /// Composes logical block indices with a per-sequence page table into physical block-page
    /// indices.
    ComposePageIndex {
        /// Number of blocks packed into each physical cache page.
        block_size_count: usize,
    },
    /// Quantizes values into `target_scheme`.
    QuantizeTo {
        /// Destination quantization scheme.
        target_scheme: QuantScheme,
    },
    /// Rectified linear unit multiplied by a second operand (`relu(x) * y`).
    ReluMul,
    /// Writes zero to every coordinate of the output operand.
    Zero,
    /// Coordinate-seeded pseudorandom draw from the given [`PrngDistribution`].
    Generate(PrngDistribution),
    /// Rounds a floating-point scale upward to the next representable value of the target scale
    /// dtype.
    RoundScaleUp,
}
