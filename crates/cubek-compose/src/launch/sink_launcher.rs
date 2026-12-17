//! Scope-dispatching sink launcher ([`SinkLauncher`]).

use cubecl::tile::launch::{DestinationLaunch, Unbound};
use cubek_std::sink::SinkOutputShape;

use crate::launch::cube_sink_launcher::CubeSinkLauncher;

/// Private behavior enum dispatching sink launches to the active scope's launcher.
enum SinkLauncherDispatch {
    Cube(CubeSinkLauncher),
}

/// Crate-private sink launcher wrapping [`SinkLauncherDispatch`].
pub struct SinkLauncher {
    dispatch: SinkLauncherDispatch,
}

impl SinkLauncher {
    /// Creates a sink launcher backed by a cube-scope launcher.
    pub fn cube(launcher: CubeSinkLauncher) -> Self {
        Self {
            dispatch: SinkLauncherDispatch::Cube(launcher),
        }
    }

    /// Returns the immutable output shape and dispatch grid of the wrapped launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        match &self.dispatch {
            SinkLauncherDispatch::Cube(launcher) => launcher.output_shape(),
        }
    }

    /// Launches the wrapped sink kernel into `O`.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        match self.dispatch {
            SinkLauncherDispatch::Cube(launcher) => launcher.launch::<O>(sink),
        }
    }
}
