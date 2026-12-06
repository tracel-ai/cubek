//! `silu(gate) ⊙ up` of a product whose columns lie in pairs of runs, gated in the product's own
//! launch as each cube hands its box over ([`GatedProduct`]).

use crate::kernels::pairs_sink::{SwigluPairsOperand, SwigluPairsSink};
use cubecl::tile::launch::{Decline, SinkLaunch, Unbound};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Launcher};
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_microkernel::matmul::MatmulSink;
use cubek_microkernel::swiglu::cube::CubeBoxedSwigluMicrokernel;
use cubek_std::matmul_dimensions::{N, NI};

/// What a gated product declines before launching anything: a half output that is not a dense
/// float `[rows, columns]` matrix whose columns are whole runs, or a run of nothing.
pub const GATED_HALF_UNREAD: Decline = Decline::Unserved {
    why: "a gated product writes a dense float [rows, columns] matrix, its columns whole runs of a \
          pair",
};

/// What a gated product declines of a product it was not prepared beside: one whose output is not
/// twice the half's, whose boxes are not whole pairs of runs, or whose lines cross a run.
pub const GATED_PRODUCT_UNPREPARED: Decline = Decline::Unserved {
    why: "a gated product launches a product prepared with its sink, its output twice the half's \
          and its boxes whole pairs of runs",
};

/// `silu(gate) ⊙ up` of a product `P` whose columns lie in pairs of runs of `run` columns,
/// `[g0 | u0 | g1 | u1 …]`, written into `half` at half the product's width: `half[r, c · run + j]
/// = silu(P[r, c · 2run + j]) · P[r, c · 2run + run + j]`.
///
/// The product is launched through its own prepared launch ([`SinkLaunch`]), prepared with
/// [`sink`](Self::sink): each cube drains its box into shared memory and hands it over whole, and
/// the cube's units gate it into its window of `half`, the product's partitioning folded along
/// its columns. The box holds the product's output element, a packed product's `f32` among them;
/// each factor is rounded to the half's element first and gated in `f32`, as a product written
/// into a buffer of the half's element then a SwiGLU over the same pairs of runs computes it.
#[derive(Debug, Clone)]
pub struct GatedProduct {
    half: PlainTensor,
    run: usize,
}

impl GatedProduct {
    /// The gate of a product into `half`, its columns in pairs of runs of `run`.
    ///
    /// # Errors
    ///
    /// [`GATED_HALF_UNREAD`].
    pub fn new(half: PlainTensor, run: usize) -> Result<Self, Decline> {
        let shape = half.shape();
        let served = matches!(half.elem, cubecl::ir::ElemType::Float(_))
            && shape.len() == 2
            && half.is_dense()
            && run > 0
            && shape[1].is_multiple_of(run);
        match served {
            true => Ok(Self { half, run }),
            false => Err(GATED_HALF_UNREAD),
        }
    }

    /// What a product gated in pairs of runs of `run` is prepared to hand its sink: each cube's
    /// box whole, its columns whole pairs.
    pub fn sink(run: usize) -> MatmulSink {
        MatmulSink::WholeBoxes {
            column_group: 2 * run,
        }
    }

    /// Launch `product`, gated into the half output.
    ///
    /// # Assumptions
    ///
    /// - `product` was prepared with [`sink`](Self::sink) at this run, its columns lying in
    ///   pairs of runs.
    ///
    /// # Errors
    ///
    /// [`GATED_PRODUCT_UNPREPARED`], and what [`Launcher::folded`] declines of the product's
    /// launch.
    ///
    /// # Panics
    ///
    /// Where the half does not bind as the product's output, folded, does: the product's
    /// derived output breaks the first Assumption.
    pub fn launch(self, product: impl SinkLaunch) -> Result<(), Decline> {
        let launcher = product.launcher();
        let columns = match launcher.space().contains(NI) {
            true => NI,
            false => N,
        };
        let half_columns = self.half.shape()[1];
        let cube_box = launcher.partitioning().box_of(ComputeScope::Cube);
        let width = product.width();
        let prepared = self.half.shape().iter().product::<usize>() * 2 == product.elements()
            && cube_box.extent(columns).is_multiple_of(2 * self.run)
            && self.run.is_multiple_of(width);
        if !prepared {
            return Err(GATED_PRODUCT_UNPREPARED);
        }
        let folded = launcher.folded(columns, 2)?;
        let cube_dim = launcher.cube_dim();
        let units = cube_dim.num_elems() as usize
            - launcher.partitioning().fillers() as usize * cube_dim.x as usize;
        let elements = product.elements();
        let (half, run) = (self.half, self.run);
        product.launch::<SwigluPairsSink>(move |unbound: Unbound| {
            let dimensions = unbound.spec.dimensions().to_vec();
            let box_rows = dimensions
                .iter()
                .filter(|&&dimension| dimension != columns && cube_box.contains(dimension))
                .map(|&dimension| cube_box.extent(dimension))
                .product();
            let microkernel = CubeBoxedSwigluMicrokernel {
                run,
                box_rows,
                box_columns: cube_box.extent(columns),
                width,
                units,
                element: half.elem,
            };
            let bound = bind_half(&folded, &half, &unbound, &dimensions, columns, half_columns)
                .expect("the half binds as the product's output, folded along its columns");
            SwigluPairsOperand {
                half: bound,
                folded: folded.partitioning_arg(),
                product: unbound,
                elements,
                columns,
                microkernel,
            }
        });
        Ok(())
    }
}

/// `half` bound under `folded` as the product's dense output `unbound` is, `columns` halved: each
/// of the product's dims at its extent, halved along `columns`, and each stride stepping whole
/// rows of the product halved, as a dense row of the half is half a row of the product.
fn bind_half(
    folded: &Launcher,
    half: &PlainTensor,
    unbound: &Unbound,
    dimensions: &[Dimension],
    columns: Dimension,
    half_columns: usize,
) -> Result<cubecl::tile::TileTensorLaunch, Decline> {
    let product_columns = 2 * half_columns;
    let (mut shape, mut strides) = (Vec::new(), Vec::new());
    for ((&extent, &stride), &dimension) in unbound
        .geometry
        .shape()
        .iter()
        .zip(unbound.geometry.strides())
        .zip(dimensions)
    {
        shape.push(match dimension == columns {
            true => extent / 2,
            false => extent,
        });
        strides.push(match stride >= product_columns {
            true => stride / 2,
            false => stride,
        });
    }
    let mut binding = half.binding.clone();
    binding.shape = shape.into();
    binding.strides = strides.into();
    folded
        .arg(binding, half.elem)
        .dimensions(dimensions)
        .vectorize(unbound.vector_value_count)
        .build()
        .map(|bound| bound.arg())
}
