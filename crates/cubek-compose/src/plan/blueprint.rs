//! Shared launch [`Blueprint`] produced by every Routine's `prepare`.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Partitioning, Space};
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Residency;
use cubek_std::scope::Scope;

use crate::plan::{HypercubeMerge, HypercubeSchedule, MicrokernelComposition};
use crate::problem::ValueId;

/// How one [`ValueId`] of a [`Blueprint`] is materialized in [`TileTable`](crate::expand::TileTable).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TileBinding {
    /// External read-only input `TileTensor` at `inputs[index]`.
    Input(usize),
    /// External mutable output `TileTensor` at `outputs[index]`.
    Output(usize),
    /// Fused intermediate tile allocated inside the kernel over the active region's subspace.
    Intermediate {
        dimensions: Vec<Dimension>,
        elem: ElemType,
        residency: Residency,
    },
}

/// Optional shared-memory staging and cross-cube merge specification carried in a [`Blueprint`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StagingPlan {
    /// Which operand values are staged through `Stages` (empty for unstaged shared-memory cubes).
    pub staged_values: Vec<ValueId>,
    /// Pipeline ring depth in flight (`1`, `2`, `3`).
    pub stage_depth: u8,
    /// Optional dedicated warp-specialization filler planes (`0` when disabled).
    pub filler_planes: u8,
    /// Hypercube merge mode when launched by `HypercubeRoutine`.
    pub hypercube_merge: Option<HypercubeMerge>,
    /// Hypercube scheduling mode when launched by `HypercubeRoutine`.
    pub hypercube_schedule: Option<HypercubeSchedule>,
}

/// Every compile-time decision of one launch, shared across all four scope Routines.
///
/// Holds no `Settings` and exposes no `Result`-returning inherent methods.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Blueprint<E = ()> {
    /// Enclosing launch scope (`Unit`, `Plane`, `Cube`, or `Hypercube`).
    pub scope: Scope,
    /// Space partitioning from cubes down to leaf regions.
    pub partitioning: Partitioning,
    /// Active region's static subspace extents (used to size fused intermediate shared tiles).
    pub region_space: Space,
    /// How every `ValueId` in `0..bindings.len()` maps to an input, output, or intermediate tile.
    pub bindings: Vec<TileBinding>,
    /// Vector width per value id, settled by `Vectorization`.
    pub widths: Vec<usize>,
    /// Block-scale binding mode per value id.
    pub block_scales: Vec<BlockScales>,
    /// Optional cube staging / hypercube merge plan (`None` for `UnitRoutine` and `PlaneRoutine`).
    pub staging: Option<StagingPlan>,
    /// Compile-time tree of microkernel invocations and tile wiring.
    pub composition: MicrokernelComposition<E>,
}
