//! Prepared RMS-norm launch metadata ([`RmsNormPrepared`]) for autotuning deduplication.

use cubek_compose::PreparedLaunch;
use cubek_std::routine::LaunchSettings;

/// Prepared RMS-norm launch metadata for a tuning key, deduping candidates whose compiled
/// blueprint and cube dimensions coincide.
#[derive(Clone, Debug)]
pub struct RmsNormPrepared {
    prepared: PreparedLaunch,
}

impl RmsNormPrepared {
    /// The cubes and units the launch spawns.
    pub fn launch(&self) -> &LaunchSettings {
        &self.prepared.grid().launch
    }
}

impl RmsNormPrepared {
    pub(crate) fn new(prepared: PreparedLaunch) -> Self {
        Self { prepared }
    }
}

impl PartialEq for RmsNormPrepared {
    fn eq(&self, other: &Self) -> bool {
        prepared_eq(&self.prepared, &other.prepared)
    }
}

fn prepared_eq(left: &PreparedLaunch, right: &PreparedLaunch) -> bool {
    left.blueprint() == right.blueprint()
        && left.grid().launch.cube_dim == right.grid().launch.cube_dim
}
