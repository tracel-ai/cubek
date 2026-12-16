//! Declarative [`ProblemComposition`] builder for 1-D, 2-D, and 3-D tiled convolution
//! (`Forward`, `BackwardData`, `BackwardWeight`) over `cubek-compose`.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ProblemComposition, ValueSpec};
use cubek_std::expr::ExprTree;
use serde::{Deserialize, Serialize};

use crate::components::ConvolutionOperation;
use crate::launch::SpatialWindow;

/// Whether a forward convolution carries a per-output-channel bias.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvBias {
    #[default]
    None,
    PerChannel,
}

/// Strategy tag naming tiled compositional convolution on `Strategy::Tile`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvRoutineKind {
    #[default]
    CubeStaged,
    PlaneWindow,
}

impl core::fmt::Display for ConvRoutineKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeStaged => f.write_str("cube_staged"),
            Self::PlaneWindow => f.write_str("plane_window"),
        }
    }
}

/// Output dimensions in flattened `[OUT_ROWS, OUT_COLS]` form plus input dims in `[IN_A, IN_B]`.
pub const OUT_0: Dimension = Dimension(0);
pub const OUT_1: Dimension = Dimension(1);
pub const IN_0: Dimension = Dimension(2);
pub const IN_1: Dimension = Dimension(3);

/// Comptime-hashable spatial geometry (padded to 3-D; trailing unused dims have extent 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTransform {
    pub operation: ConvolutionOperation,
    pub spatial_rank: usize,
    pub batch: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub groups: usize,
    pub in_spatial: [usize; 3],
    pub out_spatial: [usize; 3],
    pub kernel: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
}

impl ConvTransform {
    /// Build a [`ConvTransform`] from tensor shapes and spatial windows.
    pub fn new(
        operation: ConvolutionOperation,
        in_shape: &[usize],
        weight_shape: &[usize],
        out_shape: &[usize],
        windows: &[SpatialWindow],
    ) -> Option<Self> {
        let spatial_rank = windows.len();
        if !(1..=3).contains(&spatial_rank)
            || in_shape.len() != spatial_rank + 2
            || weight_shape.len() != spatial_rank + 2
            || out_shape.len() != spatial_rank + 2
        {
            return None;
        }
        let batch = in_shape[0];
        if out_shape[0] != batch {
            return None;
        }
        let in_channels = in_shape[spatial_rank + 1];
        let out_channels = weight_shape[0];
        let weight_ci = weight_shape[spatial_rank + 1];
        if out_shape[spatial_rank + 1] != out_channels
            || weight_ci == 0
            || !in_channels.is_multiple_of(weight_ci)
        {
            return None;
        }
        let groups = in_channels / weight_ci;
        if groups == 0 || !out_channels.is_multiple_of(groups) {
            return None;
        }

        let mut in_spatial = [1usize; 3];
        let mut out_spatial = [1usize; 3];
        let mut kernel = [1usize; 3];
        let mut stride = [1usize; 3];
        let mut padding = [0usize; 3];
        let mut dilation = [1usize; 3];
        for i in 0..spatial_rank {
            in_spatial[i] = in_shape[1 + i];
            out_spatial[i] = out_shape[1 + i];
            kernel[i] = weight_shape[1 + i];
            stride[i] = windows[i].stride.max(1);
            padding[i] = windows[i].padding;
            dilation[i] = windows[i].dilation.max(1);
        }

        Some(Self {
            operation,
            spatial_rank,
            batch,
            in_channels,
            out_channels,
            groups,
            in_spatial,
            out_spatial,
            kernel,
            stride,
            padding,
            dilation,
        })
    }

    pub fn out_rows_cols(&self) -> (usize, usize) {
        match self.operation {
            ConvolutionOperation::Forward => (
                self.batch * self.out_spatial.iter().product::<usize>(),
                self.out_channels,
            ),
            ConvolutionOperation::BackwardData | ConvolutionOperation::ForwardTransposed => (
                self.batch * self.in_spatial.iter().product::<usize>(),
                self.in_channels,
            ),
            ConvolutionOperation::BackwardWeight => (
                self.out_channels * self.kernel.iter().product::<usize>(),
                self.in_channels / self.groups,
            ),
        }
    }

    pub fn input_lens(&self) -> (usize, usize) {
        let act_in = self.batch * self.in_spatial.iter().product::<usize>() * self.in_channels;
        let act_out = self.batch * self.out_spatial.iter().product::<usize>() * self.out_channels;
        let w_len =
            self.out_channels * self.kernel.iter().product::<usize>() * (self.in_channels / self.groups);
        match self.operation {
            ConvolutionOperation::Forward => (act_in, w_len),
            ConvolutionOperation::BackwardData | ConvolutionOperation::ForwardTransposed => {
                (act_out, w_len)
            }
            ConvolutionOperation::BackwardWeight => (act_in, act_out),
        }
    }
}

/// Declarative compositional specification of a tiled convolution (with optional fused bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledConvProblem {
    pub transform: ConvTransform,
    pub lhs_elem: ElemType,
    pub rhs_elem: ElemType,
    pub out_elem: ElemType,
    pub has_bias: bool,
}

impl TiledConvProblem {
    /// Build a [`ProblemComposition<ConvTransform>`] executing the convolution and optionally
    /// fusing per-channel bias addition in the same kernel launch.
    pub fn composition(&self) -> ProblemComposition<ConvTransform> {
        let (out_rows, out_cols) = self.transform.out_rows_cols();
        let (in0_len, in1_len) = self.transform.input_lens();
        let space = Space::new(&[
            (OUT_0, out_rows),
            (OUT_1, out_cols),
            (IN_0, in0_len),
            (IN_1, in1_len),
        ]);
        let mut comp = ProblemComposition::new(space);
        let lhs = comp.add_input(ValueSpec::input(vec![IN_0], self.lhs_elem));
        let rhs = comp.add_input(ValueSpec::input(vec![IN_1], self.rhs_elem));
        let conv_out = comp.extension(
            vec![lhs, rhs],
            vec![ValueSpec::intermediate(vec![OUT_0, OUT_1], self.out_elem)],
            self.transform,
        )[0];

        if self.has_bias {
            let bias = comp.add_input(ValueSpec::input(vec![OUT_1], self.out_elem));
            let biased = comp.map(
                vec![conv_out, bias],
                ExprTree::add(),
                ValueSpec::intermediate(vec![OUT_0, OUT_1], self.out_elem),
            );
            comp.mark_output(biased);
        } else {
            comp.mark_output(conv_out);
        }
        comp
    }
}
