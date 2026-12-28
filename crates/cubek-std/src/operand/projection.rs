//! Problem-level coordinate projection descriptors ([`ProjectionKind`], [`ResampleMode`],
//! [`NearestResampleMode`], [`ResampleRational`], [`ResampleAxis`], [`WindowDirection`]).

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

/// Reduced rational mapping an output coordinate to its source coordinate as
/// `(scale * out + offset) / divisor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ResampleRational {
    /// Numerator multiplier applied to the output coordinate.
    pub scale: usize,
    /// Numerator offset added to the scaled output coordinate.
    pub offset: isize,
    /// Positive denominator dividing the numerator.
    pub divisor: usize,
}

/// Per-axis resampling descriptor pairing a reduced coordinate ratio with the source axis extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ResampleAxis {
    /// Reduced rational coordinate map along this axis.
    pub rational: ResampleRational,
    /// Extent of the source operand along this axis, in elements.
    pub source_extent_count: usize,
}

/// Direction in which a sliding-window projection maps output coordinates to input coordinates.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum WindowDirection {
    /// Forward spatial sliding-window traversal.
    #[default]
    Forward,
    /// Transposed / gradient spatial sliding-window traversal.
    Gradient,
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
    /// Coordinates delimited into variable-length runs along `run_dim` by an exclusive-ends tensor.
    RunDelimited {
        /// Tensor holding exclusive end offsets for each run.
        ends_input: TensorId,
        /// Dimension partitioned into variable-length runs.
        run_dim: Dimension,
        /// Total extent across all runs along `run_dim`, when known on the host for launch-grid
        /// sizing. Excluded from compiled `CompositionBlueprint`s while included in
        /// `StageCacheResolver` grid digests so dynamic run totals update the launch grid without
        /// triggering kernel recompilation.
        total_extent_count: Option<usize>,
    },
    /// Coordinates resolved through a page table of fixed-size pages.
    Paged {
        /// Tensor mapping logical page numbers to physical page slots.
        page_table_input: TensorId,
        /// Number of elements per page along the paged dimension.
        page_size_count: u32,
    },
    /// Sliding-window projection parameterized by stride, dilation, padding, direction, and phase
    /// splitting.
    Windowed {
        /// Stride along each windowed axis, in elements. Position Usage.
        stride_counts: Vec<usize>,
        /// Dilation along each windowed axis, in elements. Position Usage.
        dilation_counts: Vec<usize>,
        /// Padding along each windowed axis, in elements. Position Usage.
        padding_counts: Vec<usize>,
        /// Traversal direction of the sliding window.
        direction: WindowDirection,
        /// Whether stride phases are split into disjoint phase groups.
        is_phased: bool,
    },
    /// Continuous-coordinate resampling projection.
    Resampled {
        /// Filter used to reconstruct samples.
        mode: ResampleMode,
        /// Per-axis coordinate ratios and source extents. Position Usage.
        axes: Vec<ResampleAxis>,
    },
}

impl ProjectionKind {
    /// Constructs a forward, unphased [`ProjectionKind::Windowed`] descriptor.
    pub fn windowed(
        stride_counts: Vec<usize>,
        dilation_counts: Vec<usize>,
        padding_counts: Vec<usize>,
    ) -> Self {
        Self::Windowed {
            stride_counts,
            dilation_counts,
            padding_counts,
            direction: WindowDirection::Forward,
            is_phased: false,
        }
    }

    /// Returns the auxiliary table or offset tensor referenced by this projection, if any.
    pub const fn auxiliary_tensor(&self) -> Option<TensorId> {
        match *self {
            Self::Shifted { offset_input } => Some(offset_input),
            Self::Indexed { table_input } | Self::Slabbed { table_input, .. } => Some(table_input),
            Self::RunDelimited { ends_input, .. } => Some(ends_input),
            Self::Paged {
                page_table_input, ..
            } => Some(page_table_input),
            Self::Direct | Self::Windowed { .. } | Self::Resampled { .. } => None,
        }
    }

    /// Returns whether this projection is a sliding-window projection.
    pub const fn is_windowed(&self) -> bool {
        matches!(self, Self::Windowed { .. })
    }

    /// Returns this projection with its auxiliary tensor identifier transformed by `map`.
    pub fn map_auxiliary_tensor(self, map: impl FnOnce(TensorId) -> TensorId) -> Self {
        match self {
            Self::Shifted { offset_input } => Self::Shifted {
                offset_input: map(offset_input),
            },
            Self::Indexed { table_input } => Self::Indexed {
                table_input: map(table_input),
            },
            Self::Slabbed {
                table_input,
                slab_dim,
            } => Self::Slabbed {
                table_input: map(table_input),
                slab_dim,
            },
            Self::RunDelimited {
                ends_input,
                run_dim,
                total_extent_count,
            } => Self::RunDelimited {
                ends_input: map(ends_input),
                run_dim,
                total_extent_count,
            },
            Self::Paged {
                page_table_input,
                page_size_count,
            } => Self::Paged {
                page_table_input: map(page_table_input),
                page_size_count,
            },
            other @ (Self::Direct | Self::Windowed { .. } | Self::Resampled { .. }) => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        NearestResampleMode, ProjectionKind, ResampleAxis, ResampleMode, ResampleRational,
        WindowDirection,
    };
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
    fn resample_modes_and_axes_are_distinct() {
        assert_ne!(
            ResampleMode::Nearest(NearestResampleMode::Exact),
            ResampleMode::Nearest(NearestResampleMode::Floor)
        );
        assert_ne!(ResampleMode::Bilinear, ResampleMode::Bicubic);
        let axis = ResampleAxis {
            rational: ResampleRational {
                scale: 1,
                offset: 0,
                divisor: 2,
            },
            source_extent_count: 8,
        };
        let proj = ProjectionKind::Resampled {
            mode: ResampleMode::Bilinear,
            axes: vec![axis],
        };
        assert!(matches!(proj, ProjectionKind::Resampled { axes, .. } if axes.len() == 1));
    }

    #[test]
    fn windowed_helper_defaults_to_forward_unphased() {
        let proj = ProjectionKind::windowed(vec![2, 2], vec![1, 1], vec![1, 1]);
        assert_eq!(
            proj,
            ProjectionKind::Windowed {
                stride_counts: vec![2, 2],
                dilation_counts: vec![1, 1],
                padding_counts: vec![1, 1],
                direction: WindowDirection::Forward,
                is_phased: false,
            }
        );
    }

    #[test]
    fn run_delimited_projection_preserves_ends_dim_and_total_extent() {
        let proj = ProjectionKind::RunDelimited {
            ends_input: TensorId::new(5),
            run_dim: cubecl::tile::Dimension(2),
            total_extent_count: Some(128),
        };
        assert_eq!(
            proj,
            ProjectionKind::RunDelimited {
                ends_input: TensorId::new(5),
                run_dim: cubecl::tile::Dimension(2),
                total_extent_count: Some(128),
            }
        );
    }
}
