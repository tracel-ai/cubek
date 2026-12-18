//! Launch-preparer role trait ([`LaunchPreparer`]) and pure preparation output
//! ([`PreparedStage`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;
use cubek_std::sink::{SinkContract, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::planning::StagePlan;
use crate::settings::ScopeSettings;

/// Result of purely preparing one [`StagePlan`] at a chosen [`ScopeSettings`].
#[derive(Debug, Clone)]
pub struct PreparedStage {
    /// Compile-time blueprint crossed into the scope's launch function.
    pub blueprint: CompositionBlueprint,
    /// Validated launch grid and cube resource footprint.
    pub grid: Grid,
    /// Output shape and dispatch metadata exposed to sink callers.
    pub output_shape: SinkOutputShape,
    /// Total non-retained scratch workspace required by the stage, in bytes.
    pub workspace_bytes: usize,
    /// Analytical cost estimate for the prepared launch, when computable.
    pub estimate: Option<KernelEstimate>,
}

/// Strategy preparing and estimating launches for one execution scope without touching a runtime
/// client.
///
/// # Assumptions
///
/// - `stage` was produced by compiling a validated composition.
/// - `hw` accurately describes the target device.
///
/// # Guarantees
///
/// - Every method is pure and deterministic for identical inputs.
/// - `prepare` returns [`Decline`] when a launch cannot execute on `hw` or violates `contract`,
///   never merely because it would be slow.
pub trait LaunchPreparer {
    /// Lists candidate settings admitted by `hw` for `stage`.
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings>;

    /// Purely prepares `stage` on `hw` under `settings` and an optional [`SinkContract`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `hw`, `stage`, `settings`, or `contract` cannot be served.
    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline>;

    /// Computes a [`KernelEstimate`] for `stage` on `hw` under `settings`, or `None` when
    /// preparation declines.
    fn estimate(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Option<KernelEstimate>;
}
