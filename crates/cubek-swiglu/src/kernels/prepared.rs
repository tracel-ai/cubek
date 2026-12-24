//! Prepared standalone SwiGLU launch metadata ([`SwigluPrepared`]) for autotuning deduplication
//! and roofline priority estimation.

use cubek_compose::PreparedLaunch;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::LaunchSettings;

/// Prepared standalone SwiGLU launch metadata for a tuning key, holding its launch grid,
/// analytical performance estimate, and compiled blueprint identity for candidate deduplication.
///
/// # Guarantees
///
/// - Two prepared launches compare equal if and only if they compile the same kernel: the same
///   blueprint and the same `cube_dim`.
#[derive(Clone, Debug)]
pub struct SwigluPrepared {
    prepared: PreparedLaunch,
    estimate: KernelEstimate,
}

impl SwigluPrepared {
    /// The cubes and units the launch spawns.
    pub fn launch(&self) -> &LaunchSettings {
        &self.prepared.grid().launch
    }

    /// Analytical performance estimate of the prepared launch.
    pub fn estimate(&self) -> &KernelEstimate {
        &self.estimate
    }
}

impl SwigluPrepared {
    pub(crate) fn new(prepared: PreparedLaunch, estimate: KernelEstimate) -> Self {
        Self { prepared, estimate }
    }
}

impl PartialEq for SwigluPrepared {
    fn eq(&self, other: &Self) -> bool {
        prepared_eq(&self.prepared, &other.prepared)
    }
}

impl Eq for SwigluPrepared {}

fn prepared_eq(left: &PreparedLaunch, right: &PreparedLaunch) -> bool {
    left.blueprint() == right.blueprint()
        && left.grid().launch.cube_dim == right.grid().launch.cube_dim
}
