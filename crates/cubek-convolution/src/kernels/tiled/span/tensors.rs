use super::{ConvSpanProblem, TapOffsets};
use crate::kernels::tiled::{ConvDecline, ConvTensors};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::definition::MatmulElems;
use cubek_std::InputBinding;

/// The buffers of one causal convolution over packed sequences.
#[derive(Clone)]
pub struct ConvSpanTensors {
    /// The packed rows, `[1, rows, channels]`.
    pub input: InputBinding,
    /// One filter a channel, `[channels, taps, 1]`, the last tap reading the row written.
    pub weight: InputBinding,
    /// Added to the filters row by row, `[rows, groups, taps]`, the groups cutting the channels
    /// into equal runs that share a filter's offsets.
    pub offsets: Option<InputBinding>,
    /// The past of every stream, `[slots, columns, channels]` at the input's element, advanced in
    /// place.
    pub ring: TensorBinding,
    /// `u32` `[sequences, 4]`: slot, positions held, first row, rows.
    pub table: TensorBinding,
    /// `[1, rows, channels]`.
    pub out: TensorBinding,
    /// How far apart two taps read, in rows.
    pub dilation: usize,
    /// The elements of the input, the weight and the output, and the one summed in.
    pub dtypes: MatmulElems,
}

/// The forward over the packed rows, the span problem, and the offsets' buffer and element.
type StatedSpan = (
    ConvTensors,
    ConvSpanProblem,
    Option<(TensorBinding, ElemType)>,
);

impl ConvSpanTensors {
    /// The forward these tensors state over the packed rows, the problem a span routine prepares
    /// and the offsets' buffer and element.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`] reason, whatever the device.
    pub(crate) fn stated(&self, client: &Client) -> Result<StatedSpan, Decline> {
        let InputBinding::Normal(weight, _) = &self.weight else {
            return Err(ConvDecline::Quantized.into());
        };
        let taps = weight.shape.get(1).copied().unwrap_or(0);
        let window = ConvSpanProblem::window(taps, self.dilation);
        let offsets = match &self.offsets {
            Some(InputBinding::Normal(offsets, element)) => Some((offsets.clone(), *element)),
            Some(_) => return Err(ConvDecline::Quantized.into()),
            None => None,
        };
        let forward = ConvTensors::per_channel_forward(
            client,
            self.input.clone(),
            self.weight.clone(),
            None,
            self.out.clone(),
            &[window],
            self.dtypes.clone(),
        )?;
        let problem = ConvSpanProblem {
            conv: forward.problem(),
            table_shape: self.table.shape.to_vec(),
            ring_shape: self.ring.shape.to_vec(),
            ring_alignment: ElemAlignment::from(&self.ring),
            ring_start_bytes: self.ring.handle.offset_start.unwrap_or(0),
            offsets: match &offsets {
                Some((offsets, _)) => TapOffsets::PerRow(offsets.shape.to_vec()),
                None => TapOffsets::Absent,
            },
            tiled: self.holds_a_tiled_tensor(),
        };
        Ok((forward, problem, offsets))
    }

    /// Whether some buffer the kernel places by its strides is stored in tiles.
    fn holds_a_tiled_tensor(&self) -> bool {
        let tiled = |binding: &InputBinding| matches!(binding, InputBinding::Normal(tensor, _) if tensor.tiling.is_tiled());
        [&self.ring, &self.table, &self.out]
            .iter()
            .any(|tensor| tensor.tiling.is_tiled())
            || [Some(&self.input), self.offsets.as_ref()]
                .into_iter()
                .flatten()
                .any(tiled)
    }
}

#[cfg(test)]
mod tests;
