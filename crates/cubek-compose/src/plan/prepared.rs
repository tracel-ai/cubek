//! Prepared single-launch ([`PreparedLaunch`]) and multi-launch ([`PreparedPlan`]) handles
//! carrying host launch state (`Partitioning`, `Grid`, vector widths), per-routine
//! [`LaunchBlueprint`]s, [`KernelEstimate`]s, and [`WorkspaceSpec`].

use cubecl::tile::Partitioning;
use cubecl::tune::Work;
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, KernelEstimate};
use cubek_std::routine::Grid;
use cubek_std::workspace::WorkspaceSpec;

use crate::plan::{LaunchBlueprint, PlanSettings, RoutineSettings};

/// Minimum fraction of hardware parallelism credited in the roofline saturation proxy.
const MIN_SATURATION: f64 = 0.02;
/// Maximum saturation cap.
const MAX_SATURATION: f64 = 1.0;
/// Shared-memory occupancy pressure floor.
const MIN_SMEM_RATIO: f64 = 0.0;
/// Shared-memory occupancy pressure ceiling.
const MAX_SMEM_RATIO: f64 = 1.0;
/// Relative compute throughput boost for hardware matrix instructions over scalar vector math.
const MATRIX_THROUGHPUT_FACTOR: f64 = 4.0;
/// Baseline peak compute scaling per multiprocessor (FLOP/s order of magnitude).
const BASE_COMPUTE_FLOPS_PER_SEC: f64 = 1e12;
/// Baseline memory bandwidth scaling per multiprocessor (bytes/s order of magnitude).
const BASE_MEMORY_BYTES_PER_SEC: f64 = 1e10;
/// Minimum per-launch kernel dispatch & synchronization overhead (seconds).
const KERNEL_LAUNCH_OVERHEAD_SECS: f64 = 10e-6;
/// Target concurrent active planes per multiprocessor to hide memory and instruction latency.
const TARGET_PLANES_PER_WORKER: f64 = 8.0;

/// One prepared GPU launch produced by a scope routine.
#[derive(Debug, Clone)]
pub struct PreparedLaunch<E = ()> {
    pub settings: RoutineSettings,
    /// Host-side partitioning passed as a runtime kernel argument.
    pub partitioning: Partitioning,
    /// Resolved vector width per `ValueId` used by host tensor binding (Position Usage).
    pub widths: Vec<usize>,
    /// Per-routine compile-time blueprint.
    pub blueprint: LaunchBlueprint<E>,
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
    /// Sequential launches of this plan (Position Usage and Arrival Usage).
    pub launches: Vec<PreparedLaunch<E>>,
    pub workspace: WorkspaceSpec,
    pub demand: Work,
}

impl<E: PartialEq> PreparedPlan<E> {
    /// Whether `self` and `other` compile to the exact same sequence of launch blueprints.
    pub fn blueprints_eq(&self, other: &Self) -> bool {
        self.settings.cut == other.settings.cut
            && self.launches.len() == other.launches.len()
            && self.launches.iter().zip(&other.launches).all(|(a, b)| {
                a.blueprint == b.blueprint
                    && a.widths == b.widths
                    && a.grid.launch.cube_dim == b.grid.launch.cube_dim
                    && a.grid.cubes() == b.grid.cubes()
            })
    }
}

impl<E> PreparedPlan<E> {
    /// Iterate over per-launch analytical estimates without allocating.
    pub fn estimates(&self) -> impl Iterator<Item = &KernelEstimate> + '_ {
        self.launches.iter().map(|launch| &launch.estimate)
    }

    /// Total workspace required across all launches in this plan.
    pub const fn workspace_spec(&self) -> WorkspaceSpec {
        self.workspace
    }

    /// Total analytical predicted execution time across all launches on `hw`, including
    /// inter-stage global scratch traffic for multi-launch cuts.
    pub fn predicted_time_secs(&self, hw: &Hardware) -> f64 {
        let launches_time: f64 = self
            .launches
            .iter()
            .map(|launch| launch.predicted_time_secs(hw))
            .sum();
        if self.workspace.scratch_bytes == 0 {
            return launches_time;
        }
        let workers = (hw.properties.hardware.num_streaming_multiprocessors.unwrap_or(1) as f64)
            .max(1.0);
        // Each cut scratch buffer is written by stage 1 and read back by stage 2 in global memory.
        let scratch_time =
            (2.0 * self.workspace.scratch_bytes as f64) / (workers * BASE_MEMORY_BYTES_PER_SEC);
        launches_time + scratch_time
    }
}

/// Analytical roofline time proxy accounting for SIMD lane occupancy (`cube.units` vs
/// `plane_size`), multiprocessor saturation, matrix instruction throughput, and shared memory.
fn estimate_time_secs(hw: &Hardware, estimate: &KernelEstimate) -> f64 {
    let demand = estimate.demand.unwrap_or(Work {
        compute_ops: 0,
        bytes: 0,
    });
    let workers = (hw.properties.hardware.num_streaming_multiprocessors.unwrap_or(1) as f64)
        .max(1.0);
    let plane_size = (hw.plane_size().unwrap_or(32) as f64).max(1.0);
    let cubes = estimate.cubes.unwrap_or(1) as f64;
    let units = (estimate.cube.units.max(1)) as f64;

    // A 1-unit cube leaves (plane_size - 1) SIMD lanes dark; full planes/multi-plane cubes utilize
    // hardware SIMD lanes and saturate streaming multiprocessors far more efficiently.
    let simd_efficiency = (units / plane_size).clamp(1.0 / plane_size, 1.0);
    let planes_per_cube = (units / plane_size).max(1.0);
    let active_planes = (cubes * planes_per_cube) / (workers * TARGET_PLANES_PER_WORKER);
    let saturation = active_planes.clamp(MIN_SATURATION, MAX_SATURATION);

    let smem_budget = hw.shared_memory_budget().max(1) as f64;
    let smem_ratio = (estimate.cube.shared_memory as f64 / smem_budget)
        .clamp(MIN_SMEM_RATIO, MAX_SMEM_RATIO);
    let occupancy_factor = 1.0 + 0.25 * (smem_ratio - 0.25).max(0.0);
    let wave_hiding = 1.0
        + if planes_per_cube < 4.0 {
            0.02 / planes_per_cube
        } else {
            0.0
        }
        + if cubes < workers * 2.0 { 0.05 } else { 0.0 };
    let cube_dispatch = 2e-9 * (cubes / workers);

    let compute_boost = match estimate.work.as_ref().map(|w| w.instruction) {
        Some(ArithmeticInstruction::Matrix) => MATRIX_THROUGHPUT_FACTOR,
        Some(ArithmeticInstruction::Vector) | None => 1.0,
    };
    let compute = (demand.compute_ops as f64) / (workers * BASE_COMPUTE_FLOPS_PER_SEC * compute_boost);
    let memory = (demand.bytes as f64) / (workers * BASE_MEMORY_BYTES_PER_SEC);
    KERNEL_LAUNCH_OVERHEAD_SECS
        + cube_dispatch
        + compute.max(memory) * occupancy_factor * wave_hiding / (saturation * simd_efficiency)
}
