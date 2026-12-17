//! Scope-dispatching sink launcher ([`SinkLauncher`]).

use cubecl::tile::launch::{DestinationLaunch, Unbound};
use cubek_std::sink::SinkOutputShape;

use crate::launch::cube_sink_launcher::CubeSinkLauncher;
use crate::launch::hypercube_sink_launcher::HypercubeSinkLauncher;
use crate::launch::plane_sink_launcher::PlaneSinkLauncher;
use crate::launch::unit_sink_launcher::UnitSinkLauncher;

/// Private behavior enum dispatching sink launches to the active scope's launcher.
enum SinkLauncherDispatch {
    Unit(Box<UnitSinkLauncher>),
    Plane(Box<PlaneSinkLauncher>),
    Cube(Box<CubeSinkLauncher>),
    Hypercube(Box<HypercubeSinkLauncher>),
}

/// Crate-private sink launcher wrapping [`SinkLauncherDispatch`].
pub struct SinkLauncher {
    dispatch: SinkLauncherDispatch,
}

impl SinkLauncher {
    /// Creates a sink launcher backed by a unit-scope launcher.
    pub fn unit(launcher: UnitSinkLauncher) -> Self {
        Self {
            dispatch: SinkLauncherDispatch::Unit(Box::new(launcher)),
        }
    }

    /// Creates a sink launcher backed by a plane-scope launcher.
    pub fn plane(launcher: PlaneSinkLauncher) -> Self {
        Self {
            dispatch: SinkLauncherDispatch::Plane(Box::new(launcher)),
        }
    }

    /// Creates a sink launcher backed by a cube-scope launcher.
    pub fn cube(launcher: CubeSinkLauncher) -> Self {
        Self {
            dispatch: SinkLauncherDispatch::Cube(Box::new(launcher)),
        }
    }

    /// Creates a sink launcher backed by a hypercube-scope launcher.
    pub fn hypercube(launcher: HypercubeSinkLauncher) -> Self {
        Self {
            dispatch: SinkLauncherDispatch::Hypercube(Box::new(launcher)),
        }
    }

    /// Returns the immutable output shape and dispatch grid of the wrapped launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        match &self.dispatch {
            SinkLauncherDispatch::Unit(launcher) => launcher.output_shape(),
            SinkLauncherDispatch::Plane(launcher) => launcher.output_shape(),
            SinkLauncherDispatch::Cube(launcher) => launcher.output_shape(),
            SinkLauncherDispatch::Hypercube(launcher) => launcher.output_shape(),
        }
    }

    /// Launches the wrapped sink kernel into `O`.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        match self.dispatch {
            SinkLauncherDispatch::Unit(launcher) => launcher.launch::<O>(sink),
            SinkLauncherDispatch::Plane(launcher) => launcher.launch::<O>(sink),
            SinkLauncherDispatch::Cube(launcher) => launcher.launch::<O>(sink),
            SinkLauncherDispatch::Hypercube(launcher) => launcher.launch::<O>(sink),
        }
    }
}
