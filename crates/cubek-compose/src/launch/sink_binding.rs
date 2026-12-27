//! Unified bound sink launch payload ([`SinkBinding`]), prepared-launch sink operand bundle
//! ([`SinkOperands`]), and hypercube exchange bundle ([`HypercubeExchange`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Unbound;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkOutputShape};
use cubek_std::tensor::ArrivalCounters;

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};

/// Bound cross-cube scratch slots and arrival counters used by a hypercube-scope sink launch.
pub struct HypercubeExchange {
    /// Bound scratch partial-sum tile tensor used to exchange split-reduction partials.
    pub slots: TileTensorLaunch,
    /// Caller-owned arrival counters zeroed immediately before launching the kernel.
    pub arrivals: ArrivalCounters,
}

/// Runtime operands and device client bound to construct a [`PreparedSink`](super::PreparedSink)
/// directly from a [`PreparedLaunch`](super::PreparedLaunch).
///
/// # Assumptions
///
/// - Every tensor or descriptor in `operands` and `hypercube.slots` was bound through the launcher
///   that produced `partitioning` and `unbound`, matching the paired [`PreparedLaunch`](super::PreparedLaunch).
/// - When the paired [`PreparedLaunch`](super::PreparedLaunch) runs at [`Scope::Hypercube`],
///   `hypercube` is `Some` with sized `slots` and `arrivals`.
/// - `elements` matches the `[accum, lhs, rhs, out]` element types expected by the blueprint.
pub struct SinkOperands {
    /// Target device client on which the kernel launches.
    pub client: Client,
    /// Runtime partitioning argument carrying dynamic extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot operand bundle (plain tensors or TMA descriptors).
    pub operands: KernelOperandsLaunch,
    /// Unbound output specification handed to the caller's destination constructor.
    pub unbound: Unbound,
    /// Optional cross-cube exchange state required when launching at [`Scope::Hypercube`].
    pub hypercube: Option<HypercubeExchange>,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
}

/// Fully bound runtime inputs and metadata required to launch a prepared sink without failing.
///
/// # Assumptions
///
/// - Every tensor or descriptor in `operands`, `tma_output`, and `hypercube.slots` was bound
///   through the same launcher that produced `partitioning` and `unbound`, matching `blueprint`
///   and `grid`.
/// - When `scope` is [`Scope::Hypercube`], `hypercube` is `Some`, its `slots` hold at least the
///   partitioning's arrival slots in `elements[0]`, and its `arrivals` hold at least the
///   partitioning's arrival counters.
/// - `elements` matches the `[accum, lhs, rhs, out]` element types expected by `blueprint`.
pub struct SinkBinding {
    /// Execution scope owning the output region handed to the sink.
    pub scope: Scope,
    /// Target device client on which the kernel launches.
    pub client: Client,
    /// Runtime partitioning argument carrying dynamic extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot operand bundle (plain tensors or TMA descriptors).
    pub operands: KernelOperandsLaunch,
    /// Unbound output specification handed to the caller's destination constructor.
    pub unbound: Unbound,
    /// Optional TMA output descriptor used when a cube-scope stage stores via TMA.
    pub tma_output: Option<TileTensorLaunch>,
    /// Optional cross-cube exchange state required when `scope` is [`Scope::Hypercube`].
    pub hypercube: Option<HypercubeExchange>,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
    /// Immutable output shape and grid geometry exposed to the caller before launch.
    pub output_shape: SinkOutputShape,
    /// Contract imposed by the caller's external sink.
    pub contract: SinkContract,
    /// Compile-time blueprint crossed into the composition kernel.
    pub blueprint: CompositionBlueprint,
    /// Validated launch grid and cube shared-memory footprint.
    pub grid: Grid,
    /// Whether this binding admits an external output sink.
    pub supports_sink: bool,
    /// Whether this binding provides explicit region-handoff staging.
    pub supports_region_handoff: bool,
}
