//! The forward interpolation problem description ([`InterpolateRoutineProblem`]) and its
//! composable graph lowering.

use crate::definition::{
    InterpolateCost, InterpolateForwardProblem, InterpolateMode, InterpolateProblem, NearestMode,
    get_transform, mode_properties,
};
use crate::kernels::coordinate::rational_of;
use crate::kernels::space::{BATCH, CHANNEL, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W};
use cubecl::ir::ElemType;
use cubecl::tile::Monoid;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_std::operand::{NearestResampleMode, ResampleAxis, ResampleMode, ResampleRational};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// An NHWC input resampled to the output's height and width, as the host describes it.
#[derive(Debug, Clone)]
pub struct InterpolateRoutineProblem {
    pub forward: InterpolateForwardProblem,
    /// The element both tensors are stored in.
    pub element: ElemType,
    /// The alignment of the input's and the output's buffers in elements.
    pub elem_alignments: [ElemAlignment; 2],
    /// Bytes each operand's view starts past its backing buffer's start (`[input, output]`).
    pub start_bytes: [u64; 2],
}

impl InterpolateRoutineProblem {
    /// The taps along each resampled dimension of one output position.
    pub fn taps(&self) -> usize {
        mode_properties(self.forward.options.mode).taps
    }

    /// The taps on either side of the one an output position lands nearest.
    pub fn radius(&self) -> usize {
        (self.taps() - 1) / 2
    }

    /// Where an output row lands among the input rows.
    pub fn row(&self) -> ResampleRational {
        let forward = &self.forward;
        rational_of(get_transform(
            forward.input_height,
            forward.output_height,
            forward.options,
        ))
    }

    /// Where an output column lands among the input columns.
    pub fn col(&self) -> ResampleRational {
        let forward = &self.forward;
        rational_of(get_transform(
            forward.input_width,
            forward.output_width,
            forward.options,
        ))
    }

    /// Whether every tap of every output position reads inside the input, so the gather's reads
    /// go unchecked.
    pub fn taps_in_bounds(&self) -> bool {
        let forward = &self.forward;
        let (taps, radius) = (self.taps(), self.radius());
        tap_range_in_bounds(
            self.row(),
            forward.output_height,
            forward.input_height,
            taps,
            radius,
        ) && tap_range_in_bounds(
            self.col(),
            forward.output_width,
            forward.input_width,
            taps,
            radius,
        )
    }
}

impl Composable for InterpolateRoutineProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let forward = &self.forward;
        let taps = self.taps();
        let row = self.row();
        let col = self.col();
        recorder.dims(&[
            (BATCH, forward.batch),
            (OUTPUT_H, forward.output_height),
            (OUTPUT_W, forward.output_width),
            (TAP_H, taps),
            (TAP_W, taps),
            (CHANNEL, forward.channels),
        ]);
        let input = recorder.input(&[BATCH, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, CHANNEL]);
        recorder.set_resampled_projection(
            input,
            to_resample_mode(forward.options.mode),
            &[
                ResampleAxis {
                    rational: row,
                    source_extent_count: forward.input_height,
                },
                ResampleAxis {
                    rational: col,
                    source_extent_count: forward.input_width,
                },
            ],
        );
        let out = recorder.reduce(input, Monoid::Sum, &[TAP_H, TAP_W]);
        recorder.output(out).dynamic(&[BATCH]);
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

impl EstimatedProblem for InterpolateRoutineProblem {
    fn demand(&self) -> Work {
        InterpolateCost::new(
            InterpolateProblem::Forward(self.forward.clone()),
            self.element,
        )
        .work()
    }
}

fn to_resample_mode(mode: InterpolateMode) -> ResampleMode {
    match mode {
        InterpolateMode::Nearest(NearestMode::Exact) => {
            ResampleMode::Nearest(NearestResampleMode::Exact)
        }
        InterpolateMode::Nearest(NearestMode::Floor) => {
            ResampleMode::Nearest(NearestResampleMode::Floor)
        }
        InterpolateMode::Bilinear => ResampleMode::Bilinear,
        InterpolateMode::Bicubic => ResampleMode::Bicubic,
        InterpolateMode::Lanczos3 => ResampleMode::Lanczos3,
    }
}

fn tap_range_in_bounds(
    source: ResampleRational,
    outputs: usize,
    input: usize,
    taps: usize,
    radius: usize,
) -> bool {
    let first = source.offset.div_euclid(source.divisor as isize) - radius as isize;
    let numerator = (outputs.saturating_sub(1) as isize) * source.scale as isize + source.offset;
    let last = numerator.div_euclid(source.divisor as isize) + (taps - 1 - radius) as isize;
    first >= 0 && last < input as isize
}
