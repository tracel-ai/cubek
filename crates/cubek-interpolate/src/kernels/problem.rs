//! Declarative [`ProblemComposition`] builder for 2-D NHWC image interpolation.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ProblemComposition, ValueSpec};

use crate::definition::{InterpolateMode, InterpolateOptions};

/// Batch dimension `N`.
pub const N: Dimension = Dimension(0);
/// Output height `OH`.
pub const OH: Dimension = Dimension(1);
/// Output width `OW`.
pub const OW: Dimension = Dimension(2);
/// Channel dimension `C`.
pub const C: Dimension = Dimension(3);
/// Input height `IH`.
pub const IH: Dimension = Dimension(4);
/// Input width `IW`.
pub const IW: Dimension = Dimension(5);

/// Domain-transform payload carrying resampling filter mode and corner alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterpolateTransform {
    pub mode: InterpolateMode,
    pub align_corners: bool,
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
}

/// Mathematical specification of 2-D NHWC resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterpolateComposeProblem {
    pub batch: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub channels: usize,
    pub elem: ElemType,
    pub options: InterpolateOptions,
}

impl InterpolateComposeProblem {
    /// Build a 1-node [`ProblemComposition<InterpolateTransform>`] mapping `input[N, IH, IW, C]`
    /// to `output[N, OH, OW, C]`.
    pub fn composition(&self) -> ProblemComposition<InterpolateTransform> {
        let space = Space::new(&[
            (N, self.batch),
            (OH, self.out_h),
            (OW, self.out_w),
            (C, self.channels),
            (IH, self.in_h),
            (IW, self.in_w),
        ]);
        let mut comp = ProblemComposition::new(space);
        let input = comp.add_input(ValueSpec::input(vec![N, IH, IW, C], self.elem));
        let outputs = comp.extension(
            vec![input],
            vec![ValueSpec::intermediate(vec![N, OH, OW, C], self.elem)],
            InterpolateTransform {
                mode: self.options.mode,
                align_corners: self.options.align_corners,
                in_h: self.in_h,
                in_w: self.in_w,
                out_h: self.out_h,
                out_w: self.out_w,
            },
        );
        comp.mark_output(outputs[0]);
        comp
    }
}
