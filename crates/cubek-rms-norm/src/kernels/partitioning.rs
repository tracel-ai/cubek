//! How an RMS-norm routine places its microkernel's rows over a problem.

use cubecl::tile::{
    Levels, Partitioning, Space,
    space::{ComputeScope, PlaneOrder},
};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_microkernel::row_store::RowStore;

/// How a routine of this kind places its microkernel's rows over a problem: a cube for every box
/// of rows of every batch entry, and inside the cube's box the levels the routine and its
/// microkernel state; or, for a routine whose planes share nothing, a plane of the launch for every
/// row, the launch grouping its planes in cubes as an order says
/// ([`over_planes`](Self::over_planes)).
///
/// # Assumptions
///
/// - The levels inside a box leave a row whole in one cube, or in one plane of the launch.
///
/// # Guarantees
///
/// - Every row of every batch entry falls in exactly one cube's box, or one plane's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RmsNormPartitioning {
    partitioning: Partitioning,
    /// How the rows are stored, which decides what the kernel leaves to the launch.
    store: RowStore,
}

impl RmsNormPartitioning {
    /// `space`, every dimension of the problem, partitioned with `inside` a cube's box, its rows
    /// stored as `store` says.
    ///
    /// # Assumptions
    ///
    /// - `space` states its rows and its dim as `store` does ([`RowStore::rows_dimensions`],
    ///   [`RowStore::width_dimensions`]).
    ///
    /// # Guarantees
    ///
    /// - A cube for every box of rows of every batch entry.
    pub fn new(space: Space, inside: Levels, store: RowStore) -> Self {
        Self {
            partitioning: Partitioning::new(space, inside.cubes(&[R]).batches(&[B]).build()),
            store,
        }
    }

    /// `space` partitioned with `inside` a plane's box, every row's box a plane of the launch's,
    /// the planes taking them in `order`: a plain store's alone, since no cube holds the planes.
    ///
    /// # Assumptions
    ///
    /// - `space` states plain rows and dim.
    ///
    /// # Guarantees
    ///
    /// - A plane of the launch for every row of every batch entry, under a plain store.
    pub fn over_planes(space: Space, inside: Levels, order: PlaneOrder) -> Self {
        Self {
            partitioning: Partitioning::new(space, inside.launch_planes(&[R, B], order).build()),
            store: RowStore::Plain,
        }
    }

    /// The box one cube covers: its rows of one batch entry, all of `D`. Where the planes span the
    /// launch, the rows of a cube's planes, which take consecutive rows.
    ///
    /// # Guarantees
    ///
    /// - The dim whole, as the levels state it: the box of the stated levels, not clipped to the
    ///   problem's rows.
    pub fn cube_box(&self) -> Space {
        cube_box_of(&self.partitioning)
    }

    /// The partitioning a kernel compiles against: the batch and the rows of a plain store left to
    /// the launch ([`RowStore::dynamic_dimensions`]), the dim compiled in, since every owner sizes
    /// its registers by it.
    ///
    /// # Guarantees
    ///
    /// - The same levels over the same space, only the batch and a plain store's rows dynamic.
    pub fn to_kernel(&self) -> Partitioning {
        kernel_of(&self.partitioning, self.store)
    }

    /// The tile engine's partitioning, for the launch and the binding.
    ///
    /// # Guarantees
    ///
    /// - Every extent static, as the launch binds them.
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }
}

impl RmsNormPartitioning {
    /// Rebuilds the static launch partitioning from the compiled `kernel` partitioning's levels.
    ///
    /// Assumes `kernel`'s levels partition `space` under `store`.
    pub(crate) fn from_prepared(space: Space, kernel: &Partitioning, store: RowStore) -> Self {
        Self {
            partitioning: Partitioning::new(space, kernel.levels().to_vec()),
            store,
        }
    }
}

/// The box one cube of `partitioning` covers, its planes' rows where they span the launch.
fn cube_box_of(partitioning: &Partitioning) -> Space {
    let outer = &partitioning.levels()[0];
    match outer.plane_order() {
        None => partitioning.box_of(ComputeScope::Cube),
        Some(order) => {
            let plane = partitioning.box_of(ComputeScope::Plane);
            Space::new(&[
                (R, plane.extent(R) * order.planes_per_cube()),
                (D, plane.extent(D)),
                (B, plane.extent(B)),
            ])
        }
    }
}

/// `partitioning` with the batch and the dimensions `store` leaves to the launch dynamic.
fn kernel_of(partitioning: &Partitioning, store: RowStore) -> Partitioning {
    let dynamic = [&[B], store.dynamic_dimensions()].concat();
    Partitioning::new(
        partitioning.space().clone().with_dynamic(&dynamic),
        partitioning.levels().to_vec(),
    )
}
