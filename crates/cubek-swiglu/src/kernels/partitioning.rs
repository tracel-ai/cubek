//! How a SwiGLU routine places its microkernel's runs over a problem.

use cubecl::tile::{Levels, Partitioning, Space, space::ComputeScope};
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::swiglu::R;

/// How a routine of this kind places its microkernel's runs over a problem: a cube for every box
/// of rows and of a run of their width, both halves of it, and inside the cube's box the levels
/// the routine and its microkernel state.
///
/// # Assumptions
///
/// - The levels inside a box keep both halves of a run in one cube.
///
/// # Guarantees
///
/// - Every run of every row falls in exactly one cube's box, with its gate and its up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwigluPartitioning {
    partitioning: Partitioning,
    /// How the output's rows are stored, which decides what the kernel leaves to the launch.
    store: RowStore,
}

impl SwigluPartitioning {
    /// `space`, every dimension of the problem, partitioned with `inside` a cube's box, the rows
    /// stored as `store` says: the boxes of rows ride the grid's `x`, the most cubes a device
    /// spawns along any dimension, and the runs of a row its `y`.
    ///
    /// # Assumptions
    ///
    /// - `space` states its rows and its width as `store` does ([`RowStore::rows_dimensions`],
    ///   [`RowStore::width_dimensions`]).
    ///
    /// # Guarantees
    ///
    /// - A cube for every box of rows and run of their width.
    pub fn new(space: Space, inside: Levels, store: RowStore) -> Self {
        Self {
            partitioning: Partitioning::new(space, inside.cubes(&[R, store.cut()]).build()),
            store,
        }
    }

    /// The box one cube covers: its rows, and the run of their width it holds.
    ///
    /// # Guarantees
    ///
    /// - Both halves of the run: the box of the stated levels, not clipped to the problem.
    pub fn cube_box(&self) -> Space {
        self.partitioning.box_of(ComputeScope::Cube)
    }

    /// The partitioning a kernel compiles against: the rows of a plain store left to the launch
    /// ([`RowStore::dynamic_dimensions`]), the width compiled in, since it is a model's `d_ff` and
    /// the autotune key holds it exactly.
    ///
    /// # Guarantees
    ///
    /// - The same levels over the same space, only a plain store's rows dynamic.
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

impl SwigluPartitioning {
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

/// `partitioning` with the dimensions `store` leaves to the launch dynamic.
fn kernel_of(partitioning: &Partitioning, store: RowStore) -> Partitioning {
    Partitioning::new(
        partitioning
            .space()
            .clone()
            .with_dynamic(store.dynamic_dimensions()),
        partitioning.levels().to_vec(),
    )
}
