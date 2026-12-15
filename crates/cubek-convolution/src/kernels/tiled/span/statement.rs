use super::{ConvSpanProblem, TapOffsets};
use crate::kernels::tiled::{
    ConvForwardStatement, ConvSpatialStatement, ConvTermStatement, DenseAxes,
};
use cubecl::tile::launch::Decline;
use cubek_matmul::definition::MatmulElems;

/// A causal convolution over packed sequences stated by its extents and elements alone: the
/// dense, untiled [`ConvSpanTensors`](super::ConvSpanTensors) a caller would bind.
///
/// It states no element for the ring or the offsets: an answer about it assumes a ring at the
/// input's element and offsets of an element the device binds.
#[derive(Debug, Clone)]
pub struct ConvSpanStatement {
    pub channel_count: usize,
    pub tap_count: usize,
    /// How far apart two taps read, in rows.
    pub dilation: usize,
    /// The packed rows.
    pub row_count: usize,
    pub sequence_count: usize,
    pub ring_column_count: usize,
    /// The groups of the per-row tap offsets, where the filters have them.
    pub offset_group_count: Option<usize>,
    /// The elements of the input, the weight and the output, and the one summed in.
    pub dtypes: MatmulElems,
}

impl ConvSpanStatement {
    /// The problem dense tensors of this statement state.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`](crate::kernels::tiled::ConvDecline) reason, whatever the device.
    pub(crate) fn problem(&self) -> Result<ConvSpanProblem, Decline> {
        let forward = ConvForwardStatement {
            batch_count: 1,
            group_count: self.channel_count,
            in_channel_count: 1,
            out_channel_count: 1,
            spatial: vec![ConvSpatialStatement {
                input_cell_count: self.row_count,
                tap_count: self.tap_count,
                window: ConvSpanProblem::window(self.tap_count, self.dilation),
            }],
            terms: ConvTermStatement::default(),
            dtypes: self.dtypes.clone(),
        };
        let ring_shape = vec![
            self.sequence_count,
            self.ring_column_count,
            self.channel_count,
        ];
        let ring = DenseAxes::new(ring_shape)?;
        Ok(ConvSpanProblem {
            conv: forward.per_channel_problem()?,
            table_shape: vec![self.sequence_count, 4],
            ring_alignment: ring.alignment(),
            ring_shape: ring.shape,
            ring_start_bytes: 0,
            offsets: match self.offset_group_count {
                Some(group_count) => {
                    TapOffsets::PerRow(vec![self.row_count, group_count, self.tap_count])
                }
                None => TapOffsets::Absent,
            },
            tiled: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tiled::ConvDecline;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::definition::MatmulGlobalElems;

    #[test]
    fn a_ring_past_usize_is_declined() {
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        let overflowing = ConvSpanStatement {
            channel_count: 37,
            tap_count: 4,
            dilation: 1,
            row_count: 5,
            sequence_count: usize::MAX,
            ring_column_count: 8,
            offset_group_count: None,
            dtypes: MatmulElems::from_globals(&MatmulGlobalElems {
                lhs: F32,
                rhs: F32,
                out: F32,
            }),
        };
        assert_eq!(
            overflowing.problem().err(),
            Some(ConvDecline::ExtentOverflow.into())
        );
    }
}
