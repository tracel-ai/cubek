//! Per-routine compile-time launch blueprints (`UnitBlueprint`, `PlaneBlueprint`, `CubeBlueprint`).
//!
//! Host-only launch metadata (`Partitioning`, `Grid`, vector widths) lives on
//! [`PreparedLaunch`](crate::plan::PreparedLaunch) rather than inside these `#[comptime]`
//! blueprints so kernels recompile only when compile-time structure changes.

use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubek_std::scope::Scope;

use crate::plan::MicrokernelComposition;

/// How one [`ValueId`](crate::problem::ValueId) is materialized in
/// [`TileTable`](crate::expand::TileTable).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TileBinding {
    /// External read-only input `TileTensor` at `inputs[index]`.
    Input(usize),
    /// External mutable output `TileTensor` at `outputs[index]`.
    Output(usize),
    /// Fused intermediate tile allocated in local shared memory over its static subspace `space`.
    Intermediate { space: Space, elem: ElemType },
    /// Shared-memory staging box mirroring `outputs[index]`'s exact partitioning placement
    /// (`output.smem_box()`), enabling walked accumulators to drain into shared memory before a
    /// fused cube epilogue reads them.
    OutputBox(usize),
    /// Intermediate fused inside a streamed/walked microkernel (zero shared memory allocated).
    Virtual,
}

/// Minimal compile-time plan shared across scope blueprints: tile bindings and microkernel tree.
///
/// # Assumptions
///
/// Every [`ValueId`](crate::problem::ValueId) referenced by `composition` is a valid index into
/// `bindings`.
///
/// # Guarantees
///
/// Holds no runtime `Partitioning`, no vector widths, and no unused scope fields.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelPlan<E = ()> {
    /// Binding per `ValueId` in `0..bindings.len()` (Position Usage and Arrival Usage).
    pub bindings: Vec<TileBinding>,
    /// Compile-time tree of microkernel invocations.
    pub composition: MicrokernelComposition<E>,
}

/// Compile-time blueprint for `UnitRoutine` (one thread per cube).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitBlueprint<E = ()> {
    pub kernel: KernelPlan<E>,
}

/// Compile-time blueprint for `PlaneRoutine` (one plane per cube).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneBlueprint<E = ()> {
    pub kernel: KernelPlan<E>,
}

/// Compile-time blueprint for `CubeRoutine` (multiple planes cooperating via shared memory).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeBlueprint<E = ()> {
    pub kernel: KernelPlan<E>,
}

/// Tagged union of the scope-specific blueprints produced by Kernel Selection.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LaunchBlueprint<E = ()> {
    Unit(UnitBlueprint<E>),
    Plane(PlaneBlueprint<E>),
    Cube(CubeBlueprint<E>),
}

impl<E> LaunchBlueprint<E> {
    /// Execution scope matching the active blueprint variant.
    pub const fn scope(&self) -> Scope {
        match self {
            Self::Unit(_) => Scope::Unit,
            Self::Plane(_) => Scope::Plane,
            Self::Cube(_) => Scope::Cube,
        }
    }
}
