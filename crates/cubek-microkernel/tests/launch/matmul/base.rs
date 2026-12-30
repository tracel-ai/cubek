//! What every matmul microkernel launched alone shares: `out = lhs · rhs` over one cube's box,
//! `lhs` row-major `m × k`, `rhs` `k × n` row-major or its transpose and `out` `m × n`, every
//! operand bound one element a line or as wide as a routine binds it, and the box one cube of the
//! microkernel's levels covers.

use core::fmt::Debug;
use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline, Grid, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Launcher, Level, Partitioning, Space, TileSpec, TileTensorLaunch};
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulDimensions, MatmulDimensionsKind, MatmulLayout, MatmulOperand,
    MatmulOperands, MatmulReading, MatmulRows, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::OperandSource;

use crate::launch::Lines;

/// The elements of a float product: what both inputs are stored in, what it sums in and what it
/// writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulElements {
    pub input: ElemType,
    pub sum: ElemType,
    pub out: ElemType,
}

impl MatmulElements {
    /// The element each operand is stored in.
    pub fn stored(&self) -> MatmulOperands<ElemType> {
        MatmulOperands {
            lhs: self.input,
            rhs: self.input,
            out: self.out,
        }
    }

    /// The width each operand binds at as `lines` says, `vectorization` holding what the
    /// microkernel, and the launch walking it, require of them.
    pub fn widths(
        &self,
        hw: &Hardware,
        lines: Lines,
        vectorization: &Vectorization<MatmulOperand>,
    ) -> MatmulOperands<usize> {
        let stored = self.stored();
        stored.map(|operand, _| {
            lines.width(operand, vectorization, |member| {
                hw.vector_ceiling(stored.get(member))
            })
        })
    }

    /// A float product of row-major inputs into a buffer, its tiles cut by the launch.
    pub fn work_item(&self) -> MatmulWorkItem {
        self.work_item_of(MatmulRows::Tiled, MatmulLayout::Row)
    }

    /// [`work_item`](Self::work_item) with its rows held as `rows` says and its rhs laid as `rhs`.
    pub fn work_item_of(&self, rows: MatmulRows, rhs: MatmulLayout) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: self.stored(),
            sum: self.sum,
            layouts: MatmulOperands {
                lhs: MatmulLayout::Row,
                rhs,
                out: MatmulLayout::Row,
            },
            blocks: None,
            rows,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }
}

/// The rows a product holds whole, every one beside each step of the rhs: a decode step's few.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WholeRows(pub usize);

/// A matmul microkernel ready to launch alone on one cube's box.
pub trait MatmulLaunch: Debug {
    /// The elements of the product.
    fn elements(&self) -> MatmulElements;

    /// `m`, `n` and `k` of the problem.
    fn shape(&self) -> [usize; 3];

    /// How the rhs is laid: `[k, n]` row-major, or its transpose, `[n, k]`.
    fn rhs_layout(&self) -> MatmulLayout {
        MatmulLayout::Row
    }

    /// How the lhs is laid: `[m, k]` row-major, or its transpose, `[k, m]`.
    fn lhs_layout(&self) -> MatmulLayout {
        MatmulLayout::Row
    }

    /// `out = lhs · rhs`, `lhs` laid as [`lhs_layout`](Self::lhs_layout) says, `rhs` laid as [`rhs_layout`](Self::rhs_layout)
    /// says and `out` `m × n`.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline>;
}

/// The problem one instance of a launch's outermost scope covers (one cube, or the one plane or
/// unit a cube holds), `steps` steps of `K` deep, and the microkernel's levels over it.
#[derive(Debug, Clone)]
pub struct OneCube {
    /// `m`, `n` and `k`.
    pub shape: [usize; 3],
    pub partitioning: Partitioning,
}

impl OneCube {
    /// Extents no one cube reaches, to read its box off.
    const UNBOUNDED: usize = 1 << 20;

    /// The box `levels` give one instance of `scope`, the launch's outermost, `steps` of its
    /// leaf's `K` deep.
    pub fn new(levels: Vec<Level>, scope: ComputeScope, steps: usize) -> Self {
        let probe = Self::probe(&levels, Self::UNBOUNDED);
        let depth = probe.leaf().extent(K) * steps;
        Self::deep(levels, scope, depth)
    }

    /// The box `levels` give one instance of `scope`, `depth` deep along `K`, for a leaf that
    /// leaves `K` whole.
    pub fn deep(levels: Vec<Level>, scope: ComputeScope, depth: usize) -> Self {
        let instance = Self::probe(&levels, depth).box_of(scope);
        let shape = [instance.extent(M), instance.extent(N), depth];
        let [m, n, k] = shape;
        let partitioning = Partitioning::new(Space::new(&[(M, m), (N, n), (K, k)]), levels);
        Self {
            shape,
            partitioning,
        }
    }

    /// `levels` over a space of `k` along `K` and extents along `M` and `N` no one cube reaches.
    fn probe(levels: &[Level], k: usize) -> Partitioning {
        let unbounded = Space::new(&[(M, Self::UNBOUNDED), (N, Self::UNBOUNDED), (K, k)]);
        Partitioning::new(unbounded, levels.to_vec())
    }

    /// The box as a matmul microkernel reads it: every dimension plain, no batch, no overhang.
    pub fn cube_space(&self) -> MatmulCubeSpace {
        MatmulCubeSpace {
            space: self.partitioning.box_of(ComputeScope::Cube),
            leaf: self.partitioning.leaf(),
            dimensions_kind: MatmulDimensionsKind::Plain,
            overhangs_output: false,
            batched: false,
        }
    }

    /// The launcher of the box's one cube, of planes `plane_width` wide.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot place it.
    pub(crate) fn launcher(&self, client: &Client, plane_width: u32) -> Result<Launcher, Decline> {
        let partitioning = &self.partitioning;
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width),
        };
        Launcher::new(client, partitioning.clone(), partitioning.space(), grid)
    }
}

impl MatmulElements {
    /// `lhs`, `rhs` and `out` bound over `[m, k]`, `[k, n]` (or `[n, k]`, as `rhs_layout` says)
    /// and `[m, n]`, each `widths` values a line, the reads and writes past the problem masked,
    /// carrying `launcher`'s cube unit count so staged rings know each unit's share.
    pub(crate) fn bound(
        &self,
        launcher: &Launcher,
        [lhs, rhs, out]: [TensorArg; 3],
        rhs_layout: MatmulLayout,
        widths: MatmulOperands<usize>,
    ) -> [TileTensorLaunch; 3] {
        let rhs_dimensions: &[_] = match rhs_layout {
            MatmulLayout::Col => &[N, K],
            _ => &[K, N],
        };
        let dimensions = MatmulOperands {
            lhs: &[M, K][..],
            rhs: rhs_dimensions,
            out: &[M, N],
        };
        self.bound_over(launcher, [lhs, rhs, out], dimensions, widths)
    }

    /// [`bound`](Self::bound) with each operand over its `dimensions`, outermost first.
    pub(crate) fn bound_over(
        &self,
        launcher: &Launcher,
        [lhs, rhs, out]: [TensorArg; 3],
        dimensions: MatmulOperands<&[Dimension]>,
        widths: MatmulOperands<usize>,
    ) -> [TileTensorLaunch; 3] {
        [
            bound(launcher, lhs, self.input, widths.lhs, dimensions.lhs),
            bound(launcher, rhs, self.input, widths.rhs, dimensions.rhs),
            bound(launcher, out, self.out, widths.out, dimensions.out),
        ]
    }

    /// [`bound`](Self::bound) over a row rhs, both inputs as the `u32` words their values lie in,
    /// which the kernel decodes.
    ///
    /// # Panics
    ///
    /// On inputs that are no float, or on lines of theirs holding part of a word.
    pub(crate) fn bound_in_words(
        &self,
        launcher: &Launcher,
        [lhs, rhs, out]: [TensorArg; 3],
        widths: MatmulOperands<usize>,
    ) -> [TileTensorLaunch; 3] {
        let ElemType::Float(kind) = self.input else {
            panic!(
                "only a float input is read out of words, not {:?}",
                self.input
            );
        };
        let values_per_word = size_of::<u32>() / self.input.size();
        let in_words = |arg, width: usize, dimensions: &[_]| {
            assert!(
                width.is_multiple_of(values_per_word),
                "a line of {width} values holds part of a word"
            );
            TileTensorLaunch::new(
                arg,
                u32::elem_type_native(),
                width / values_per_word,
                checked(launcher, dimensions).packed(kind),
            )
        };
        [
            in_words(lhs, widths.lhs, &[M, K]),
            in_words(rhs, widths.rhs, &[K, N]),
            bound(launcher, out, self.out, widths.out, &[M, N]),
        ]
    }
}

/// `arg`, holding `element`, bound over `dimensions` `width` values a line.
fn bound(
    launcher: &Launcher,
    arg: TensorArg,
    element: ElemType,
    width: usize,
    dimensions: &[Dimension],
) -> TileTensorLaunch {
    TileTensorLaunch::new(arg, element, width, checked(launcher, dimensions))
}

/// An operand over `dimensions`, its reads and writes past the problem masked, under `launcher`'s
/// cube units.
fn checked(launcher: &Launcher, dimensions: &[Dimension]) -> TileSpec {
    TileSpec::direct(dimensions)
        .boundary(BoundaryPolicy::Every(Boundary::Zero))
        .cube_units(launcher.cube_dim().num_elems() as usize)
}
