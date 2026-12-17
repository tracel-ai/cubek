//! Scope-tagged sink binding payload ([`SinkBinding`]).

use crate::launch::cube_sink_launcher::CubeSinkBinding;
use crate::launch::hypercube_sink_launcher::HypercubeSinkBinding;
use crate::launch::plane_sink_launcher::PlaneSinkBinding;
use crate::launch::unit_sink_launcher::UnitSinkBinding;

/// Scope-tagged bound launch payload passed to construct a [`PreparedSink`](crate::PreparedSink).
pub enum SinkBinding {
    /// Unit-scope sink binding.
    Unit(Box<UnitSinkBinding>),
    /// Plane-scope sink binding.
    Plane(Box<PlaneSinkBinding>),
    /// Cube-scope sink binding.
    Cube(Box<CubeSinkBinding>),
    /// Hypercube-scope sink binding.
    Hypercube(Box<HypercubeSinkBinding>),
}
