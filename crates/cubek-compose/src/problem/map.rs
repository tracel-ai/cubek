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

impl MapOp {
    /// Returns `true` when this map performs only an identity pass-through or element-type cast.
    #[allow(dead_code, reason = "shared crate-internal helper")]
    pub(crate) const fn is_noop(self) -> bool {
        matches!(self, Self::Identity | Self::Cast)
    }

    /// Returns the coordinate dimension explicitly referenced by this map, if any.
    #[allow(dead_code, reason = "shared crate-internal helper")]
    pub(crate) const fn referenced_dim(self) -> Option<Dimension> {
        match self {
            Self::DivExtent { dim } | Self::Restrict { dim, .. } => Some(dim),
            _ => None,
        }
    }

    /// Returns the [`BandVisibility`] carried by [`MapOp::BandMask`], or `None` for other maps.
    #[allow(dead_code, reason = "shared crate-internal helper")]
    pub(crate) const fn band_visibility(self) -> Option<BandVisibility> {
        match self {
            Self::BandMask { visibility, .. } => Some(visibility),
            _ => None,
        }
    }

    /// Returns the destination [`QuantScheme`] carried by [`MapOp::QuantizeTo`], or `None` for
    /// other maps.
    pub(crate) const fn quantize_target(self) -> Option<QuantScheme> {
        match self {
            Self::QuantizeTo { target_scheme } => Some(target_scheme),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::Dimension;
    use cubek_std::band::{BandAnchor, BandVisibility};

    use super::MapOp;

    #[test]
    fn map_op_queries_match_expected_variants() {
        const D: Dimension = Dimension(2);
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native);
        let visibility = BandVisibility::Causal {
            anchor: BandAnchor::Last,
        };

        assert!(MapOp::Identity.is_noop());
        assert!(MapOp::Cast.is_noop());
        assert!(!MapOp::Add.is_noop());
        assert!(!MapOp::Silu.is_noop());

        assert_eq!(MapOp::DivExtent { dim: D }.referenced_dim(), Some(D));
        assert_eq!(
            MapOp::Restrict { dim: D, index: 1 }.referenced_dim(),
            Some(D)
        );
        assert_eq!(MapOp::Mul.referenced_dim(), None);

        let band = MapOp::BandMask {
            visibility,
            has_external_mask: false,
            has_lengths: false,
        };
        assert_eq!(band.band_visibility(), Some(visibility));
        assert_eq!(MapOp::Exp2.band_visibility(), None);

        let quant = MapOp::QuantizeTo {
            target_scheme: scheme,
        };
        assert_eq!(quant.quantize_target(), Some(scheme));
        assert_eq!(MapOp::RoundScaleUp.quantize_target(), None);
    }
}
