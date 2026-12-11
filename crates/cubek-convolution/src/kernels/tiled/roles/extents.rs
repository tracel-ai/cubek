use crate::kernels::tiled::CO;
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};

/// One dim of one operand's view, where a problem reads an extent from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewDim {
    pub operand: MatmulOperand,
    pub dim: usize,
}

impl ViewDim {
    /// The dim `dim` of `operand`'s view.
    pub const fn at(operand: MatmulOperand, dim: usize) -> Self {
        Self { operand, dim }
    }

    /// The extent of this dim in `views`.
    pub fn read(self, views: &MatmulOperands<Vec<usize>>) -> usize {
        self.read_shape(views.get_ref(self.operand))
    }

    /// The extent of this dim in `shape`, the shape of its operand's view.
    ///
    /// # Assumptions
    ///
    /// `shape` has this dim.
    pub fn read_shape(self, shape: &[usize]) -> usize {
        shape[self.dim]
    }
}

/// The run of dims of one operand's view that hold the spatial extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewRun {
    pub operand: MatmulOperand,
    pub first: usize,
    pub dim_count: usize,
}

impl ViewRun {
    /// The extents of the run in `views`, one per spatial dim.
    ///
    /// # Assumptions
    ///
    /// The operand's view holds the whole run.
    pub fn read(self, views: &MatmulOperands<Vec<usize>>) -> &[usize] {
        &views.get_ref(self.operand)[self.first..self.first + self.dim_count]
    }
}

/// Where each extent of a problem lives in the operands' views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvExtents {
    pub batch: ViewDim,
    /// The group dim of the gathered input, where the channels are split by group: its channel
    /// dim where each group is one channel.
    pub groups: Option<ViewDim>,
    /// The spatial extents of the gathered input.
    pub gathered: ViewRun,
    pub channels_in: ViewDim,
    pub channels_out: ViewDim,
    pub kernel: ViewRun,
    pub out: ViewRun,
}

impl ConvExtents {
    /// The channels of the gathered input, whichever of the input and output channels `inner` names.
    pub fn lhs_channels(&self, inner: Dimension) -> ViewDim {
        match inner == CO {
            true => self.channels_out,
            false => self.channels_in,
        }
    }
}
