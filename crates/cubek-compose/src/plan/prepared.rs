//! Prepared single-launch ([`PreparedLaunch`]) and multi-launch ([`PreparedPlan`]) handles
//! carrying deduplicable [`Blueprint`]s, [`Grid`]s, [`KernelEstimate`]s, and [`WorkspaceSpec`].

use cubecl::tune::Work;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::workspace::WorkspaceSpec;

use crate::plan::{Blueprint, PlanSettings, RoutineSettings};

/// One prepared GPU launch produced by one of the four scope Routines.
#[derive(Debug, Clone)]
pub struct PreparedLaunch<E = ()> {
    pub scope: Scope,
    pub settings: RoutineSettings,
    pub blueprint: Blueprint<E>,
    pub grid: Grid,
    pub estimate: KernelEstimate,
    pub workspace: WorkspaceSpec,
}

impl<E> PreparedLaunch<E> {
    /// Analytical predicted execution time in seconds on `hw`.
    pub fn predicted_time_secs(&self, hw: &Hardware) -> f64 {
        estimate_time_secs(hw, &self.estimate)
    }
}

/// A complete prepared plan of one or more sequential GPU launches.
#[derive(Debug, Clone)]
pub struct PreparedPlan<E = ()> {
    pub settings: PlanSettings,
    pub launches: Vec<PreparedLaunch<E>>,
    pub workspace: WorkspaceSpec,
    pub demand: Work,
}

impl<E: PartialEq> PreparedPlan<E> {
    /// Whether `self` and `other` compile to the exact same sequence of launch `Blueprint`s
    /// (used for autotune candidate deduplication).
    pub fn blueprints_eq(&self, other: &Self) -> bool {
        self.launches.len() == other.launches.len()
            && self
                .launches
                .iter()
                .zip(&other.launches)
                .all(|(a, b)| a.scope == b.scope && a.blueprint == b.blueprint)
    }
}

impl<E> PreparedPlan<E> {
    /// Borrow per-launch analytical estimates for external autotune predictors.
    pub fn estimates(&self) -> Vec<KernelEstimate> {
        self.launches.iter().map(|l| l.estimate.clone()).collect()
    }

    /// Total workspace required across all launches in this plan.
    pub const fn workspace_spec(&self) -> WorkspaceSpec {
        self.workspace
    }

    /// Total analytical predicted execution time across all launches on `hw`.
    pub fn predicted_time_secs(&self, hw: &Hardware) -> f64 {
        self.launches
            .iter()
            .map(|l| l.predicted_time_secs(hw))
            .sum()
    }
}

/// Simple roofline analytical time proxy from `KernelEstimate` and `Hardware` properties
/// (used for ordering candidates from shortest to longest predicted time).
pub(crate) fn estimate_time_secs(hw: &Hardware, estimate: &KernelEstimate) -> f64 {
    let demand = estimate.demand.unwrap_or(Work {
        compute_ops: 0,
        bytes: 0,
    });
    let workers = (hw.properties.hardware.num_streaming_multiprocessors.unwrap_or(1) as f64)
        .max(1.0);
    let cubes = estimate.cubes.unwrap_or(1) as f64;
    // Penalize plans that leave streaming multiprocessors idle.
    let saturation = (cubes / workers).clamp(0.05, 1.0);
    // Relative compute vs memory cost weighted by shared-memory occupancy pressure.
    let smem_budget = hw.shared_memory_budget().max(1) as f64;
    let smem_ratio = (estimate.cube.shared_memory as f64 / smem_budget).clamp(0.0, 1.0);
    let occupancy_factor = 1.0 + 0.5 * smem_ratio;
    let compute = (demand.compute_ops as f64) / (workers * 1e12);
    let memory = (demand.bytes as f64) / (workers * 1e10);
    compute.max(memory) * occupancy_factor / saturation
}
