//! The 2-D max-pooling problem description ([`PoolRoutineProblem`]) and its composable graph
//! lowering.

use crate::kernels::space::{BATCH, CHANNEL, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, WindowDimension};
use cubecl::ir::ElemType;
use cubecl::tile::Monoid;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// An NHWC input max pooled to the output's height and width, as the host describes it.
#[derive(Debug, Clone)]
pub struct PoolRoutineProblem {
    pub batch: usize,
    pub input: [usize; 2],
    pub output: [usize; 2],
    pub channels: usize,
    /// The window along the rows, then along the columns.
    pub windows: [WindowDimension; 2],
    /// The element both tensors are stored in.
    pub element: ElemType,
    /// The alignment of the input's and the output's buffers in elements.
    pub elem_alignments: [ElemAlignment; 2],
    /// Bytes each operand's view starts past its backing buffer's start (`[input, output]`).
    pub start_bytes: [u64; 2],
}

impl PoolRoutineProblem {
    /// Whether every tap of every output position reads inside the input, so the gather's reads
    /// go unchecked.
    pub fn taps_in_bounds(&self) -> bool {
        (0..2).all(|axis| self.windows[axis].in_bounds(self.output[axis], self.input[axis]))
    }
}

impl Composable for PoolRoutineProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let [rows, cols] = self.windows;
        recorder.dims(&[
            (BATCH, self.batch),
            (OUTPUT_H, self.output[0]),
            (OUTPUT_W, self.output[1]),
            (TAP_H, rows.taps),
            (TAP_W, cols.taps),
            (CHANNEL, self.channels),
        ]);
        let input = recorder.input(&[BATCH, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, CHANNEL]);
        recorder.set_windowed_projection(
            input,
            &[rows.stride, cols.stride],
            &[rows.dilation, cols.dilation],
            &[rows.padding, cols.padding],
        );
        let out = recorder.reduce(input, Monoid::Max, &[TAP_H, TAP_W]);
        recorder.output(out).dynamic(&[BATCH, OUTPUT_H, OUTPUT_W]);
        recorder.bind_placed(
            input,
            self.element,
            Placement {
                elem_alignment: self.elem_alignments[0],
                start_bytes: self.start_bytes[0],
            },
        );
        recorder.bind_placed(
            out,
            self.element,
            Placement {
                elem_alignment: self.elem_alignments[1],
                start_bytes: self.start_bytes[1],
            },
        );
    }
}

impl EstimatedProblem for PoolRoutineProblem {
    /// One comparison a tap, every input read once and every output written once.
    fn demand(&self) -> Work {
        let outputs = self.batch * self.output[0] * self.output[1] * self.channels;
        let taps = self.windows[0].taps * self.windows[1].taps;
        let inputs = self.batch * self.input[0] * self.input[1] * self.channels;
        Work {
            compute_ops: outputs * taps,
            bytes: (inputs + outputs) * self.element.size(),
        }
    }
}
