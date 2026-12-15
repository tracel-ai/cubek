use crate::kernels::tiled::routines::BlockSlots;
use crate::kernels::tiled::{ConvDecline, ConvProblem, SpatialDim};
use crate::launch::{EndPadding, SpatialWindow};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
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

    /// Why no launch on `hw` computes this problem, whatever its settings.
    ///
    /// # Errors
    ///
    /// The decline naming what the problem states that no setting serves.
    pub fn check(&self, hw: &Hardware) -> Result<(), ConvDecline> {
        let conv = &self.conv;
        let channels = conv.group_count;
        if !conv.roles().grouping.is_depthwise() {
            return Err(ConvDecline::SpanChannels);
        }
        if conv.batch_count != 1 {
            return Err(ConvDecline::SpanInputBatch);
        }
        if self.tiled {
            return Err(ConvDecline::SpanTiled);
        }
        if !matches!(self.ring_shape[..], [_, _, ring] if ring == channels) {
            return Err(ConvDecline::SpanRingShape);
        }
        // A ring of no column has no column to wrap at.
        if self.ring_column_count() < self.past_row_count().max(1) {
            return Err(ConvDecline::SpanRingShorterThanPast);
        }
        if !matches!(self.table_shape[..], [_, 4]) {
            return Err(ConvDecline::SpanTableShape);
        }
        let taps = conv.spatial[0].tap_count;
        let offsets_fit = match &self.offsets {
            TapOffsets::Absent => true,
            TapOffsets::PerRow(shape) => {
                matches!(shape[..], [rows, groups, offset_taps] if rows == self.row_count()
                    && offset_taps == taps
                    && groups > 0
                    && channels.is_multiple_of(groups))
            }
        };
        if !offsets_fit {
            return Err(ConvDecline::SpanOffsetsShape);
        }
        if self.binding_count() > hw.properties.hardware.max_bindings as usize {
            return Err(ConvDecline::SpanBindings);
        }
        Ok(())
    }

    /// What the launch's accesses require of the operands' widths past the plane window's: the ring
    /// read at the input's width, and offset filters computed a value at a time. One channel has no
    /// run across it, so it is moved a value at a time too.
    pub fn ring_requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let ring_start =
            ElemAlignment::at_start(self.ring_start_bytes, self.conv.elements.lhs.size());
        let aligned =
            [self.ring_alignment, ring_start].map(|alignment| VectorRequirement::Aligned {
                operand: MatmulOperand::Lhs,
                alignment,
            });
        let elementwise = (self.offsets != TapOffsets::Absent || self.conv.group_count == 1)
            .then_some(MatmulOperand::ALL);
        aligned.into_iter().chain(
            elementwise
                .into_iter()
                .flatten()
                .map(|operand| VectorRequirement::Elementwise { operand }),
        )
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

impl ConvSpanProblem {
    /// The buffers every launch binds: the input, the filters, the output, the ring and the table.
    const TENSOR_COUNT: usize = 5;

    /// The buffers a launch binds.
    fn binding_count(&self) -> usize {
        Self::TENSOR_COUNT + usize::from(self.offsets != TapOffsets::Absent)
    }
}

impl EstimatedProblem for ConvSpanProblem {
    fn demand(&self) -> Work {
        self.conv.demand()
    }
}
