//! Declarative [`ProblemComposition`] builder for 2-D NHWC max pooling.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ProblemComposition, ValueSpec};

use crate::definition::MaxPoolOptions;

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

/// Domain-transform payload carrying the static pooling window geometry for `PoolMicrokernelSet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxPool2dTransform {
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub dilation_h: usize,
    pub dilation_w: usize,
}

impl From<&MaxPoolOptions<2>> for MaxPool2dTransform {
    fn from(opt: &MaxPoolOptions<2>) -> Self {
        Self {
            kernel_h: opt.window.kernel_size[0],
            kernel_w: opt.window.kernel_size[1],
            stride_h: opt.window.stride[0],
            stride_w: opt.window.stride[1],
            pad_h: opt.window.padding[0],
            pad_w: opt.window.padding[1],
            dilation_h: opt.dilation[0],
            dilation_w: opt.dilation[1],
        }
    }
}

/// Mathematical specification of 2-D NHWC max pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2dProblem {
    pub batch: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub channels: usize,
    pub elem: ElemType,
    pub transform: MaxPool2dTransform,
}

impl MaxPool2dProblem {
    /// Build a 1-node [`ProblemComposition<MaxPool2dTransform>`] mapping `input[N, IH, IW, C]`
    /// to `output[N, OH, OW, C]`.
    pub fn composition(&self) -> ProblemComposition<MaxPool2dTransform> {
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
            self.transform,
        );
        comp.mark_output(outputs[0]);
        comp
    }
}
