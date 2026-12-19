//! Problem-level coordinate projection descriptors ([`ProjectionKind`], [`ResampleMode`],
//! [`NearestResampleMode`]).

use cubecl::tile::Dimension;

use super::TensorId;

/// Tie-breaking rule used when rounding coordinates for nearest-neighbor resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum NearestResampleMode {
    /// Rounds to the nearest sample center.
    Exact,
    /// Rounds downward toward negative infinity.
    Floor,
}

/// Reconstruction filter applied by a resampled operand projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ResampleMode {
    /// Nearest-neighbor lookup using the given rounding rule.
    Nearest(NearestResampleMode),
    /// Bilinear interpolation.
    Bilinear,
    /// Bicubic interpolation.
    Bicubic,
    /// Three-lobe Lanczos resampling.
    Lanczos3,
}

/// How logical coordinates of an operand's subspace map to its buffer cells.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProjectionKind {
    /// Direct identity mapping from subspace coordinates to buffer axes.
    Direct,
    /// Coordinates shifted by a device-side offset tensor.
    Shifted {
        /// Tensor holding the per-coordinate shift values.
        offset_input: TensorId,
    },
    /// Coordinates gathered through an index table tensor.
    Indexed {
        /// Tensor holding lookup indices.
        table_input: TensorId,
    },
    /// Coordinates routed to fixed slabs selected by an index table.
    Slabbed {
        /// Tensor selecting which slab each entry addresses.
        table_input: TensorId,
        /// Dimension indexing across slabs.
        slab_dim: Dimension,
    },
    /// Coordinates resolved through a page table of fixed-size pages.
    Paged {
        /// Tensor mapping logical page numbers to physical page slots.
        page_table_input: TensorId,
        /// Number of elements per page along the paged dimension.
        page_size_count: u32,
    },
    /// Sliding-window projection parameterized by stride, dilation, and padding.
    Windowed {
        /// Stride along each windowed axis, in elements. Position Usage.
        stride_counts: Vec<usize>,
        /// Dilation along each windowed axis, in elements. Position Usage.
        dilation_counts: Vec<usize>,
        /// Padding along each windowed axis, in elements. Position Usage.
        padding_counts: Vec<usize>,
    },
    /// Continuous-coordinate resampling projection.
    Resampled {
        /// Filter used to reconstruct samples.
        mode: ResampleMode,
    },
}

#[cfg(test)]
mod tests {
    use super::{NearestResampleMode, ProjectionKind, ResampleMode};
    use crate::operand::TensorId;

    #[test]
    fn paged_projection_preserves_table_and_page_size() {
        let projection = ProjectionKind::Paged {
            page_table_input: TensorId::new(3),
            page_size_count: 16,
        };
        assert_eq!(
            projection,
            ProjectionKind::Paged {
                page_table_input: TensorId::new(3),
                page_size_count: 16,
            }
        );
    }

    #[test]
    fn resample_modes_are_distinct() {
        assert_ne!(
            ResampleMode::Nearest(NearestResampleMode::Exact),
            ResampleMode::Nearest(NearestResampleMode::Floor)
        );
        assert_ne!(ResampleMode::Bilinear, ResampleMode::Bicubic);
    }
}
