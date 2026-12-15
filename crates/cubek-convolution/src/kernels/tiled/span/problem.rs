use crate::kernels::tiled::routines::BlockSlots;
use crate::kernels::tiled::{ConvProblem, SpatialDim};
use crate::launch::{EndPadding, SpatialWindow};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_std::routine::EstimatedProblem;

/// Whether each row adds offsets of its own to the filters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TapOffsets {
    Absent,
    /// The shape of the offsets' buffer.
    PerRow(Vec<usize>),
}

/// A causal per-channel convolution over packed sequences, as the host describes it. How long each
/// span is stays on the device.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvSpanProblem {
    /// The forward over the packed rows, one batch of them.
    pub conv: ConvProblem,
    pub table_shape: Vec<usize>,
    pub ring_shape: Vec<usize>,
    pub ring_alignment: ElemAlignment,
    /// Bytes the ring's view starts past its buffer's own start.
    pub ring_start_bytes: u64,
    pub offsets: TapOffsets,
    /// Whether some buffer the kernel places by its strides is stored in tiles.
    pub tiled: bool,
}

impl ConvSpanProblem {
    /// The causal window of `tap_count` taps `dilation` rows apart.
    pub fn window(tap_count: usize, dilation: usize) -> SpatialWindow {
        SpatialWindow {
            stride: 1,
            padding: tap_count.saturating_sub(1).saturating_mul(dilation),
            dilation,
            end: EndPadding::Omitted,
        }
    }

    /// Whether no row is written, so there is nothing to launch.
    pub fn writes_nothing(&self) -> bool {
        self.conv.forward_out_shape().contains(&0) || self.table_shape.first() == Some(&0)
    }

    /// The sequences the table states, none where it states no shape.
    pub fn sequence_count(&self) -> usize {
        self.table_shape.first().copied().unwrap_or(0)
    }

    /// The columns of the ring, none where it is not `[slots, columns, channels]`.
    pub fn ring_column_count(&self) -> usize {
        match self.ring_shape[..] {
            [_, columns, _] => columns,
            _ => 0,
        }
    }

    /// The packed rows.
    pub fn row_count(&self) -> usize {
        self.conv.spatial[0].out_cells
    }

    /// The rows before a position that its taps reach.
    pub fn past_row_count(&self) -> usize {
        let spatial = &self.conv.spatial[0];
        spatial.tap_count.saturating_sub(1) * spatial.window.dilation
    }

    /// The convolution a launch of blocks of `box_row_count` rows computes: a batch of one block
    /// for every slot.
    ///
    /// # Assumptions
    ///
    /// `box_row_count` is at least 1.
    pub fn over_slots_of_box_rows(&self, box_row_count: usize) -> ConvProblem {
        let slots = BlockSlots::of(self.sequence_count(), self.row_count(), box_row_count);
        let spatial = SpatialDim {
            gathered_cells: box_row_count,
            out_cells: box_row_count,
            ..self.conv.spatial[0]
        };
        ConvProblem {
            batch_count: slots.count,
            spatial: vec![spatial],
            ..self.conv.clone()
        }
    }
}

impl EstimatedProblem for ConvSpanProblem {
    fn demand(&self) -> Work {
        self.conv.demand()
    }
}
