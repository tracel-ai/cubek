use crate::attention::{DV, G, Q};
use crate::attention_backward::delta::plane::PlaneDeltaMicrokernelSettings;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

mod microkernel;

/// Queries of one head a plane owns, one a unit, as many as the device's plane width: each
/// unit's dot product of the output with its gradient along the whole value dim, a line of each
/// at a time.
///
/// The device code takes nothing of it: [`delta`](Self::delta) is run on any plane's queries, and
/// only the partitioning around it, which [`tiling`](Self::tiling) states, places them.
///
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
///
/// # Guarantees
///
/// - [`delta`](Self::delta) writes `delta = Σ_dv out_gradient · out`, summed in `EA`, for every
///   query of the plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernel {
    /// Queries a plane owns: its units, one a query.
    queries: NonZeroUsize,
}

#[cube]
impl PlaneDeltaMicrokernel {
    /// One plane's queries, one a unit. Run by one plane, each unit reading its query's row of
    /// `out_gradient` and `out`.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its planes, and every tile is windowed to it.
    ///
    /// # Guarantees
    ///
    /// - Each unit's cell of `delta` holds its query's `Σ_dv out_gradient · out`, summed in `EA`.
    /// - It issues no barrier.
    pub fn delta<EA: Float>(plane: &Region, delta: &Tile, out_gradient: &Tile, out: &Tile) {
        microkernel::plane_delta::<EA>(plane, delta, out_gradient, out)
    }
}

impl PlaneDeltaMicrokernel {
    /// The levels inside one plane's queries, which a routine states the rest of the partitioning
    /// around: its queries of one head, one a unit, each over the whole value dim of `item`.
    pub fn tiling(&self, item: &AttentionBackwardWorkItem) -> Levels {
        tiling(self, item)
    }

    /// Queries one plane owns, one a unit: the device's plane width.
    #[cfg(feature = "testing")]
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

    fn refusal(
        hw: &Hardware,
        _item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> Decline {
        Self::plane_refusal(hw, settings)
    }

    /// Its one setting.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::Settings::DEFAULT]
    }

    /// An item with a value dim: the dot product contracts it, and reads no head dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        item.value_dim().map(drop)
    }

    /// One, a query a unit of the device's plane; none on a device that commits to no plane
    /// width, or for an item with no value dim.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        item.value_dim()
            .ok()
            .and(queries(hw))
            .map(|queries| Self { queries })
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

/// [`PlaneDeltaMicrokernel::tiling`]: the plane's queries of one head, one a unit, each over the
/// item's value dim.
fn tiling(plane: &PlaneDeltaMicrokernel, item: &AttentionBackwardWorkItem) -> Levels {
    Levels::leaf(&[(Q, 1), (G, 1), (DV, item.val_dim)]).units(&[(Q, plane.queries.get())])
}

/// The device's plane width, one query a unit; `None` where it commits to none.
fn queries(hw: &Hardware) -> Option<NonZeroUsize> {
    hw.plane_dim()
        .ok()
        .and_then(|width| NonZeroUsize::new(width as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward::ATTENTION_BACKWARD_NO_DIMS;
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
        assert_eq!(plane.seq_q(), 64);
    }

    /// Only an empty value dim declines, on its cause: the dot product contracts the value dim
    /// alone, so an item with no head dim still runs.
    #[test]
    fn only_an_empty_value_dim_declines() {
        let (hw, settings) = (
            devices::cdna_wave64(),
            PlaneDeltaMicrokernelSettings::DEFAULT,
        );
        let no_values = AttentionBackwardWorkItem {
            val_dim: 0,
            ..item()
        };
        let no_heads = AttentionBackwardWorkItem {
            head_dim: 0,
            ..item()
        };
        assert_eq!(
            PlaneDeltaMicrokernel::best(&hw, &no_values, &settings),
            Err(ATTENTION_BACKWARD_NO_DIMS)
        );
        assert!(PlaneDeltaMicrokernel::best(&hw, &no_heads, &settings).is_ok());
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
