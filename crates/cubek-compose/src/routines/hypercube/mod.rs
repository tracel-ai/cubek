//! `HypercubeRoutine` and its generic `hypercube_kernel<E, M>` Launch Function (supports both
//! `LastArrival` and `Atomic` merges, and both `EvenSplit` and `StreamPortion` schedules).

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::scope::Scope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::{MicrokernelSet, TileTable, expand};
use crate::plan::{
    Blueprint, HypercubeMerge, HypercubeSchedule, HypercubeSettings, NodeMicrokernelSetting,
    PreparedLaunch, RoutineSettings, StagingPlan,
};
use crate::problem::{DimensionRole, ProblemComposition};
use crate::routines::CubeRoutine;

/// Hypercube-scope Routine: multiple cubes split a reduced dimension and combine partials either
/// deterministically through `LastArrival` or directly via `Atomic` updates.
pub struct HypercubeRoutine;

impl HypercubeRoutine {
    /// Generate structural `HypercubeSettings` for compositions with a reduced dimension.
    pub fn settings_for(
        hw: &Hardware,
        roles: &[(Dimension, DimensionRole)],
        microkernels: Vec<NodeMicrokernelSetting>,
        has_contract: bool,
        has_reused_intermediate: bool,
    ) -> Vec<HypercubeSettings> {
        let has_reduced = roles.iter().any(|(_, r)| *r == DimensionRole::Reduced);
        if !has_reduced {
            return Vec::new();
        }
        let inner_cubes = CubeRoutine::settings_for(
            hw,
            roles,
            microkernels,
            has_contract,
            has_reused_intermediate,
        );
        let Some(lead_cube) = inner_cubes.into_iter().next() else {
            return Vec::new();
        };

        let mut settings = Vec::new();
        for &split_count in &[2u32, 4, 8] {
            for (merge, schedule) in [
                (HypercubeMerge::LastArrival, HypercubeSchedule::EvenSplit),
                (
                    HypercubeMerge::LastArrival,
                    HypercubeSchedule::StreamPortion,
                ),
                (HypercubeMerge::Atomic, HypercubeSchedule::EvenSplit),
            ] {
                settings.push(HypercubeSettings {
                    split_count,
                    merge,
                    schedule,
                    cube: lead_cube.clone(),
                });
            }
        }
        settings
    }

    /// Pure host `prepare` for `HypercubeRoutine`.
    ///
    /// # Errors
    ///
    /// Declines when `split_count < 2`, no reduced dimension exists, or the device lacks required
    /// memory-scope / atomic capabilities.
    pub fn prepare_launch<E: Clone + core::fmt::Debug>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        settings: &HypercubeSettings,
    ) -> Result<PreparedLaunch<E>, Decline> {
        if settings.split_count < 2 {
            return Err(Decline::Unserved {
                why: "HypercubeRoutine requires split_count >= 2",
            });
        }
        let roles = problem.dimension_roles();
        if !roles.iter().any(|(_, r)| *r == DimensionRole::Reduced) {
            return Err(Decline::Unserved {
                why: "HypercubeRoutine requires at least one reduced dimension",
            });
        }

        if settings.merge == HypercubeMerge::LastArrival
            && !hw.properties.features.plane.contains(cubecl::features::Plane::Ops)
        {
            return Err(Decline::Unserved {
                why: "device lacks plane operations required by HypercubeRoutine",
            });
        }

        let mut inner = CubeRoutine::prepare_launch(hw, problem, &settings.cube)?;
        let output_bytes: u64 = problem
            .outputs()
            .iter()
            .map(|&vid| {
                let spec = problem.value(vid);
                let cells: u64 = spec
                    .dimensions
                    .iter()
                    .map(|&d| problem.space.extent(d) as u64)
                    .product();
                cells.saturating_mul(spec.elem.size() as u64)
            })
            .sum();

        let workspace = match settings.merge {
            HypercubeMerge::LastArrival => WorkspaceSpec {
                scratch_bytes: output_bytes.saturating_mul(u64::from(settings.split_count)),
                arrival_counter_count: inner.grid.cubes().unwrap_or(1).min(u64::from(u32::MAX))
                    as u32,
            },
            HypercubeMerge::Atomic => WorkspaceSpec::EMPTY,
        };

        let staging = inner.blueprint.staging.take().map(|mut s| {
            s.hypercube_merge = Some(settings.merge);
            s.hypercube_schedule = Some(settings.schedule);
            s
        });
        inner.blueprint.staging = staging.or_else(|| {
            Some(StagingPlan {
                staged_values: Vec::new(),
                stage_depth: 0,
                filler_planes: 0,
                hypercube_merge: Some(settings.merge),
                hypercube_schedule: Some(settings.schedule),
            })
        });

        inner.blueprint.scope = Scope::Hypercube;
        Ok(PreparedLaunch {
            scope: Scope::Hypercube,
            settings: RoutineSettings::Hypercube(settings.clone()),
            blueprint: inner.blueprint,
            grid: inner.grid,
            estimate: inner.estimate,
            workspace,
        })
    }
}

/// Generic `Hypercube` Launch Function expanding `blueprint.composition` across split cubes at
/// compile time.
///
/// # Operand Leaves
///
/// - `inputs`: read-only input `TileTensor` sequence matching the composition's declared inputs.
/// - `outputs`: mutable output `TileTensor` sequence matching the composition's declared outputs.
/// - `partials`: mutable workspace partial `TileTensor` sequence (empty under `HypercubeMerge::Atomic`).
/// - `arrivals`: mutable `Atomic<u32>` arrival-counter arrays (empty under `HypercubeMerge::Atomic`).
/// - `partitioning`: `Partitioning` mapping cubes and planes onto regions of the shared `Space`.
#[cube(launch_unchecked)]
pub fn hypercube_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    _partials: &mut Sequence<TileTensor<'_>>,
    _arrivals: ComptimeOption<&'static [Atomic<u32>]>,
    partitioning: Partitioning,
    #[comptime] blueprint: Blueprint<E>,
) {
    for cube in &partitioning {
        let mut tiles = TileTable::open_region(
            inputs,
            outputs,
            scalars,
            &partitioning,
            &cube,
            comptime!(blueprint.region_space.clone()),
            comptime!(blueprint.bindings.clone()),
        );
        expand::<E, M>(
            comptime!(blueprint.composition.clone()),
            comptime!(blueprint.scope),
            &cube,
            &mut tiles,
        );
    }
}
