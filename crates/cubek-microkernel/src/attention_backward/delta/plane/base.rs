use crate::attention::{DV, G, Q};
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

mod microkernel;

/// Queries of one head a plane owns, one a unit, as many as the device's plane width: each
/// unit's dot product of the output with its gradient along the whole value dim, a line of each
/// at a time.
///
/// # Guarantees
///
/// - [`delta`](Self::delta) writes `delta = Σ_dv out_gradient · out`, summed in `EA`, for every
///   query of the plane.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernel {
    /// Queries a plane owns: its units, one a query.
    #[cube(comptime)]
    queries: NonZeroUsize,
    /// The value dim a row of the output spans.
    #[cube(comptime)]
    val_dim: NonZeroUsize,
}

/// The plane dot product's settings: it has no knob, its queries being the device's plane width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernelSettings;

impl PlaneDeltaMicrokernelSettings {
    pub const DEFAULT: Self = Self;
}

impl core::fmt::Display for PlaneDeltaMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries=plane")
    }
}

#[cube]
impl PlaneDeltaMicrokernel {
    /// One plane's queries, one a unit: `delta = Σ_dv out_gradient · out`, summed in `EA`. Run by
    /// one plane, each unit reading its query's row of `out_gradient` and `out` and writing its
    /// cell of `delta`; no barrier.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its planes, and every tile is windowed to it.
    pub fn delta<EA: Float>(&self, plane: &Region, delta: &Tile, out_gradient: &Tile, out: &Tile) {
        microkernel::plane_delta::<EA>(plane, delta, out_gradient, out)
    }
}

impl PlaneDeltaMicrokernel {
    /// The levels inside one plane's queries, which a routine states the rest of the partitioning
    /// around: its queries of one head, one a unit, each over the whole value dim.
    pub fn tiling(&self) -> Levels {
        tiling(self.queries, self.val_dim)
    }

    /// Queries one plane owns, one a unit: the device's plane width.
    pub fn seq_q(&self) -> usize {
        self.queries.get()
    }
}

/// Its queries.
impl core::fmt::Display for PlaneDeltaMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries={}", self.queries)
    }
}

impl Microkernel for PlaneDeltaMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = PlaneDeltaMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane dot product runs a query a unit, on a device that \
         offers plane operations and commits to one plane width";

    /// Its one setting.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::Settings::DEFAULT]
    }

    /// One, a query a unit of the device's plane, at the item's value dim; none on a device that
    /// commits to no plane width. An item with no value dim has nothing to sum.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let queries = hw
            .plane_dim()
            .ok()
            .and_then(|width| NonZeroUsize::new(width as usize));
        queries
            .zip(NonZeroUsize::new(item.val_dim))
            .map(|(queries, val_dim)| Self { queries, val_dim })
            .into_iter()
    }

    /// The output and its gradient are read a line of each at a time, so they share a width; the
    /// dot products are written a value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        vectorization.require(VectorRequirement::Together {
            operand: AttentionBackwardOperand::Out,
            with: AttentionBackwardOperand::OutGradient,
        });
        vectorization.require(VectorRequirement::Elementwise {
            operand: AttentionBackwardOperand::Delta,
        });
    }

    /// No multiplication: each unit keeps its query's sum and a value of the output and of its
    /// gradient at a time, on plain arithmetic. Its reads are its routine's to count, which
    /// places its planes.
    fn estimate(
        &self,
        _item: &AttentionBackwardWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: DELTA_REGISTERS,
        });
    }
}

/// 32-bit registers a unit holds: its query's sum, and a value of the output and of its gradient.
const DELTA_REGISTERS: u32 = 3;

/// A plane's `queries` queries of one head, one a unit, each over a value dim of `val_dim`.
fn tiling(queries: NonZeroUsize, val_dim: NonZeroUsize) -> Levels {
    Levels::leaf(&[(Q, 1), (G, 1), (DV, val_dim.get())]).units(&[(Q, queries.get())])
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    fn item() -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: ElemType::Float(FloatKind::F16),
            sum: ElemType::Float(FloatKind::F32),
            group: 1,
            head_dim: 64,
            val_dim: 64,
        }
    }

    /// A device of 64-wide planes runs it, a query a unit of the plane.
    #[test]
    fn a_plane_owns_as_many_queries_as_its_width() {
        let plane = PlaneDeltaMicrokernel::best(
            &devices::cdna_wave64(),
            &item(),
            &PlaneDeltaMicrokernelSettings::DEFAULT,
        )
        .expect("a device of 64-wide planes runs the plane dot product");
        assert_eq!(plane.queries.get(), 64);
    }

    /// A device that commits to no plane width, or offers no plane operations, runs none.
    #[test]
    fn a_device_without_one_plane_width_runs_none() {
        for hw in [devices::rdna_range(), devices::wgpu_no_subgroups()] {
            let settings = PlaneDeltaMicrokernelSettings::DEFAULT;
            assert_eq!(
                PlaneDeltaMicrokernel::candidates(&hw, &item(), &settings).count(),
                0
            );
        }
    }
}
