use crate::matmul::MatmulWorkItem;
use crate::matmul::plane::{
    PlaneFragmentDepth, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
    PlaneFragmentRowsAlong,
};
use core::num::NonZeroUsize;
use cubecl::tile::space::ComputeScope;
use cubek_std::Hardware;

/// The grid of fragments a plane holds: its counts along `m` and `n`, how deep along `K` it walks
/// a stage, who holds each tile, how deep each fragment is and where its instruction's rows lie.
/// A resolved plane counts them in its own instruction's calls, its settings in the device's
/// matrix unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentGrid {
    /// Fragments along `m`.
    pub along_m: NonZeroUsize,
    /// Fragments along `n`.
    pub along_n: NonZeroUsize,
    /// Steps of `K` a stage.
    pub depth: NonZeroUsize,
    /// Who holds each of the plane's tiles: the plane itself, or a plane group.
    pub holder: ComputeScope,
    /// How deep along `K` each fragment is.
    pub fragment_depth: PlaneFragmentDepth,
    /// The dimension the instruction's rows, and its accumulator's, lie along.
    pub rows_along: PlaneFragmentRowsAlong,
}

impl From<PlaneFragmentMatmulMicrokernelSettings> for PlaneFragmentGrid {
    fn from(settings: PlaneFragmentMatmulMicrokernelSettings) -> Self {
        Self {
            along_m: settings.along_m,
            along_n: settings.along_n,
            depth: settings.depth,
            holder: settings.holder,
            fragment_depth: settings.fragment_depth,
            rows_along: settings.rows_along,
        }
    }
}

impl PlaneFragmentGrid {
    /// The edges along the caller's `m` and `n` of the tile a plane holds for `item` on `hw`,
    /// where this grid counts the device's matrix unit for its elements: the counts times the unit
    /// and the calls of it every load fills whole.
    ///
    /// # Guarantees
    ///
    /// - `None` where `hw` offers no matrix unit for `item`'s elements, or commits to no single
    ///   plane width, which a plane's units need.
    pub fn unit_tile(&self, hw: &Hardware, item: &MatmulWorkItem) -> Option<[usize; 2]> {
        hw.plane_dim().ok()?;
        let ([m, n, _], [calls_m, calls_n, _]) =
            PlaneFragmentMatmulMicrokernel::unit_of(hw, item, self.rows_along, None)?;
        Some([
            self.along_m.get() * m * calls_m,
            self.along_n.get() * n * calls_n,
        ])
    }
}
