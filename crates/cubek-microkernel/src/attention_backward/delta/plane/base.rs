use crate::attention::{DV, G, Q};
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Levels, Partitioning};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Queries of one head a plane owns, one a unit: each unit's dot product of the output with its
/// gradient along the whole value dim, a line of each at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernel {
    pub settings: PlaneDeltaMicrokernelSettings,
    /// The value dim a row of the output spans.
    pub val_dim: NonZeroUsize,
}

/// The queries a plane owns, one a unit: as many as the plane's units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernelSettings {
    pub seq_q: NonZeroUsize,
}

impl PlaneDeltaMicrokernelSettings {
    pub const DEFAULT: Self = Self {
        seq_q: NonZeroUsize::new(32).unwrap(),
    };
}

impl core::fmt::Display for PlaneDeltaMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries={}", self.seq_q)
    }
}

impl PlaneDeltaMicrokernel {
    /// The levels inside one plane's queries, which a routine states the rest of the partitioning
    /// around: its queries of one head, one a unit, each over the whole value dim.
    pub fn tiling(&self) -> Levels {
        Levels::leaf(&[(Q, 1), (G, 1), (DV, self.val_dim.get())])
            .units(&[(Q, self.settings.seq_q.get())])
    }
}

/// Its queries.
impl core::fmt::Display for PlaneDeltaMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}

impl Microkernel for PlaneDeltaMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = PlaneDeltaMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = Partitioning;

    const DECLINE: &'static str = "the plane dot product runs a query a unit, on a device that \
         commits to a plane of as many units as its queries";

    /// Thirty-two queries a plane, one a unit of a plane of thirty-two.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::Settings::DEFAULT]
    }

    /// One, at the item's value dim; an item with no value dim has nothing to sum.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let one_a_unit = hw
            .plane_dim()
            .is_ok_and(|units| units as usize == settings.seq_q.get());
        NonZeroUsize::new(item.val_dim)
            .filter(|_| one_a_unit)
            .map(|val_dim| Self { settings, val_dim })
            .into_iter()
    }

    /// The output and its gradient are read a line of each at a time, so they share a width; the
    /// dot products are written a value a query.
    fn vectorize(
        &self,
        _partitioning: &Partitioning,
        vectorization: &mut Vectorization<AttentionBackwardOperand>,
    ) {
        use AttentionBackwardOperand as Operand;
        vectorization.require(VectorRequirement::Together {
            operand: Operand::Out,
            with: Operand::OutGradient,
        });
        vectorization.require(VectorRequirement::Elementwise {
            operand: Operand::Delta,
        });
    }

    /// No multiplication: each unit keeps its query's sum and a value of the output and of its
    /// gradient at a time, on plain arithmetic. Its reads are its routine's to count, which
    /// places its planes.
    fn estimate(
        &self,
        _item: &AttentionBackwardWorkItem,
        _partitioning: &Partitioning,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 3,
        });
    }
}

mod microkernel;

pub use microkernel::*;
