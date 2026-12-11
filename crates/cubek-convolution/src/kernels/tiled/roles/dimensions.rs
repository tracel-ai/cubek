use super::extents::{ViewDim, ViewRun};
use super::groups::ConvGrouping;
use super::phases::ConvPhasing;
use crate::kernels::tiled::{ConvDimension, SpatialDimCount};
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::MatmulOperand;

/// The output's dimensions by the part each plays. The outer dimensions and the one across take a
/// tile each of a launch's cubes or planes, after the rows and the columns. A forward that flattens
/// its batch into the rows and has no groups has no dimension across.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvFreeDimensions {
    pub outer: Vec<Dimension>,
    pub across: Option<Dimension>,
    pub m: Dimension,
    pub n: Dimension,
}

impl ConvFreeDimensions {
    /// The dimensions in the order the instruction reads them.
    pub fn in_order(&self) -> impl Iterator<Item = Dimension> + '_ {
        (self.outer.iter().copied())
            .chain(self.across)
            .chain([self.m, self.n])
    }

    /// The last two of `dimensions` as the rows and the columns, the one before them across and
    /// the rest outer.
    pub fn split(dimensions: &[Dimension]) -> Self {
        let [before @ .., m, n] = dimensions else {
            panic!("a convolution's output has a rows and a columns dimension");
        };
        let (outer, across) = match before {
            [outer @ .., across] => (outer.to_vec(), Some(*across)),
            [] => (Vec::new(), None),
        };
        Self {
            outer,
            across,
            m: *m,
            n: *n,
        }
    }
}

/// The contracted dimensions a box walks whole. `beside` fills a step of the contraction where `k`
/// alone is shorter than the instruction's `k`. A weight backward that flattens its batch and
/// output positions into `k` has none beside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvContractedDimensions {
    pub outer: Vec<Dimension>,
    pub beside: Option<Dimension>,
    pub k: Dimension,
}

impl ConvContractedDimensions {
    /// The dimensions in the order a box walks them.
    pub fn in_order(&self) -> impl Iterator<Item = Dimension> + '_ {
        (self.outer.iter().copied())
            .chain(self.beside)
            .chain([self.k])
    }

    /// The last of `dimensions` as `k`, the one before it beside `k` and the rest outer.
    pub fn split(dimensions: &[Dimension]) -> Self {
        let [before @ .., k] = dimensions else {
            panic!("a convolution contracts a k dimension");
        };
        let (outer, beside) = match before {
            [outer @ .., beside] => (outer.to_vec(), Some(*beside)),
            [] => (Vec::new(), None),
        };
        Self {
            outer,
            beside,
            k: *k,
        }
    }
}

/// The out and tap dimensions of a convolution over `spatial_dims` spatial dims, and where their
/// extents sit in the operands' views.
#[derive(Debug)]
pub struct SpatialDimensions {
    pub spatial_dims: SpatialDimCount,
    pub grouping: ConvGrouping,
    pub phasing: ConvPhasing,
    pub outs: Vec<Dimension>,
    pub taps: Vec<Dimension>,
}

impl SpatialDimensions {
    pub fn new(
        spatial_dims: SpatialDimCount,
        grouping: ConvGrouping,
        phasing: ConvPhasing,
    ) -> Self {
        let (outs, taps) = ConvDimension::spatial(spatial_dims)
            .map(|[out, tap]| (out, tap))
            .unzip();
        Self {
            spatial_dims,
            grouping,
            phasing,
            outs,
            taps,
        }
    }

    /// The channels dim of `operand`'s view, after the batch or filters, the groups and the
    /// spatial dims.
    pub fn channels(&self, operand: MatmulOperand) -> ViewDim {
        ViewDim::at(
            operand,
            self.spatial_dims.0 + 1 + self.grouping.dimension_count(),
        )
    }

    /// The group dim of the gathered input, the lhs, which is split but never reordered.
    pub fn groups(&self) -> Option<ViewDim> {
        (self.grouping.dimension_count() > 0)
            .then(|| ViewDim::at(MatmulOperand::Lhs, self.spatial_dims.0 + 1))
    }

    /// The spatial dims of `operand`'s view, from `first`.
    pub fn run(&self, operand: MatmulOperand, first: usize) -> ViewRun {
        ViewRun {
            operand,
            first,
            dim_count: self.spatial_dims.0,
        }
    }
}
