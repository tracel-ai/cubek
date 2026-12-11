use super::keyed_extent::pow2_factor;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use serde::{Deserialize, Serialize};

/// Widest power-of-two vector width in `1..=64` admitted by a buffer's layout and start offset.
///
/// The ceiling of 64 lanes covers 512-bit vector loads of 8-bit elements and 16-byte bulk-copy
/// alignments down to 4-bit packed elements.
///
/// # Guarantees
///
/// - [`lane_count`](Self::lane_count) is always a power of two in `1..=MAX_LANE_COUNT`.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LineAlignment {
    lane_count: usize,
}

impl LineAlignment {
    /// Ceiling lane count distinguished by a tune key.
    pub const MAX_LANE_COUNT: usize = 64;
    /// Maximal alignment, reaching [`MAX_LANE_COUNT`](Self::MAX_LANE_COUNT).
    pub const MAX: Self = Self {
        lane_count: Self::MAX_LANE_COUNT,
    };
    /// Elementwise alignment (one element per line).
    pub const ONE: Self = Self { lane_count: 1 };

    /// Computes the widest power-of-two lane count admitted by both `layout` and `start`.
    pub fn of(layout: ElemAlignment, start: ElemAlignment) -> Self {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Aligned {
            operand: (),
            alignment: layout,
        });
        vectorization.require(VectorRequirement::Aligned {
            operand: (),
            alignment: start,
        });
        let lane_count = vectorization.width((), |_| Self::MAX_LANE_COUNT);
        Self { lane_count }
    }

    /// Computes the widest power-of-two lane count dividing `extent_count`, capped at
    /// [`MAX_LANE_COUNT`](Self::MAX_LANE_COUNT); returns [`ONE`](Self::ONE) for `0`.
    pub const fn within_extent_count(extent_count: usize) -> Self {
        let lanes = pow2_factor(extent_count);
        let lane_count = match lanes > Self::MAX_LANE_COUNT {
            true => Self::MAX_LANE_COUNT,
            false => lanes,
        };
        Self { lane_count }
    }

    pub const fn is_max(&self) -> bool {
        self.lane_count == Self::MAX_LANE_COUNT
    }

    pub const fn lane_count(self) -> usize {
        self.lane_count
    }

    pub const fn min(self, other: Self) -> Self {
        match self.lane_count <= other.lane_count {
            true => self,
            false => other,
        }
    }

    /// Converts to a dividing [`ElemAlignment`] for reconstructing a routine problem from a key.
    pub fn to_elem_alignment(self) -> ElemAlignment {
        ElemAlignment::dense_rows(self.lane_count)
    }
}

impl Default for LineAlignment {
    fn default() -> Self {
        Self::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_alignment_intersects_layout_and_start() {
        let wide = ElemAlignment::dense_rows(256);
        let narrow = ElemAlignment::dense_rows(4);
        assert_eq!(
            LineAlignment::of(wide, ElemAlignment::at_start(0, 2)),
            LineAlignment::MAX
        );
        assert_eq!(
            LineAlignment::of(wide, ElemAlignment::at_start(4, 2)).lane_count(),
            2
        );
        assert_eq!(
            LineAlignment::of(narrow, ElemAlignment::at_start(0, 2)).lane_count(),
            4
        );
        assert_eq!(
            LineAlignment::of(narrow, ElemAlignment::at_start(2, 2)),
            LineAlignment::ONE
        );
    }

    #[test]
    fn within_extent_count_extracts_capped_pow2_factor() {
        assert_eq!(LineAlignment::within_extent_count(0), LineAlignment::ONE);
        assert_eq!(LineAlignment::within_extent_count(1), LineAlignment::ONE);
        assert_eq!(LineAlignment::within_extent_count(12).lane_count(), 4);
        assert_eq!(LineAlignment::within_extent_count(64), LineAlignment::MAX);
        assert_eq!(LineAlignment::within_extent_count(256), LineAlignment::MAX);
    }

    #[test]
    fn default_is_max_and_min_picks_narrower() {
        assert_eq!(LineAlignment::default(), LineAlignment::MAX);
        assert!(LineAlignment::MAX.is_max());
        assert!(!LineAlignment::ONE.is_max());
        let four = LineAlignment::within_extent_count(4);
        let eight = LineAlignment::within_extent_count(8);
        assert_eq!(four.min(eight), four);
        assert_eq!(eight.min(four), four);
        assert_eq!(four.to_elem_alignment(), ElemAlignment::dense_rows(4));
    }
}
