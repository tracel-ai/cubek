//! `PlaneRoutine` and its generic `plane_kernel<E, M>` Launch Function.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::microkernel::Residency;
use cubek_std::scope::Scope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::{MicrokernelSet, TileTable, expand};
use crate::plan::{
    Blueprint, NodeMicrokernelSetting, PlaneSettings, PreparedLaunch, RoutineSettings,
};
use crate::problem::{DimensionRole, ProblemComposition};
use crate::routines::shared::{
    assign_microkernels, build_partitioning, check_resources, resolve_widths,
};

/// Plane-scope Routine: each plane executes its region using plane shuffles or MMA fragments with
/// no shared-memory staging ring.
pub struct PlaneRoutine;

impl PlaneRoutine {
    /// Generate structural `PlaneSettings` for `roles` on `hw`.
    pub fn settings_for(
        hw: &Hardware,
        roles: &[(Dimension, DimensionRole)],
        microkernels: Vec<NodeMicrokernelSetting>,
        has_reused_intermediate: bool,
    ) -> Vec<PlaneSettings> {
        if !hw
            .properties
            .features
            .plane
            .contains(cubecl::features::Plane::Ops)
        {
            return Vec::new();
        }
        let residencies: &[Residency] = if has_reused_intermediate {
            &[Residency::Registers, Residency::SharedMemory]
        } else {
            &[Residency::Registers]
        };
        let mut settings = Vec::new();
        for tile in [8u32, 16, 32] {
            for &intermediate_residency in residencies {
                let region_extents: Vec<(Dimension, u32)> = roles
                    .iter()
                    .map(|&(d, role)| match role {
                        DimensionRole::Parallel => (d, tile),
                        DimensionRole::Reduced => (d, tile),
                        DimensionRole::Role => (d, 1),
                    })
                    .collect();
                settings.push(PlaneSettings {
                    region_extents,
                    microkernels: microkernels.clone(),
                    intermediate_residency,
                });
            }
        }
        settings
    }

    /// Pure host `prepare` for `PlaneRoutine`.
    ///
    /// # Errors
    ///
    /// Declines with `Decline::Unserved` when plane operations are unsupported on `hw` or limits
    /// are exceeded.
    pub fn prepare_launch<E: Clone + core::fmt::Debug>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        settings: &PlaneSettings,
    ) -> Result<PreparedLaunch<E>, Decline> {
        if !hw
            .properties
            .features
            .plane
            .contains(cubecl::features::Plane::Ops)
        {
            return Err(Decline::Unserved {
                why: "device lacks plane operations required by PlaneRoutine",
            });
        }
        let plane_width = hw.plane_dim()?;
        let partitioning = build_partitioning(problem, &settings.region_extents, 1)?;
        let composition = assign_microkernels(
            problem,
            Scope::Plane,
            &settings.microkernels,
            settings.intermediate_residency,
        )?;
        let widths = resolve_widths(hw, problem, &partitioning);
        let shared_memory = match settings.intermediate_residency {
            Residency::SharedMemory => 4096,
            _ => 0,
        };
        let (blueprint, grid, estimate) = check_resources(
            hw,
            problem,
            Scope::Plane,
            settings.intermediate_residency,
            partitioning,
            composition,
            widths,
            None,
            plane_width,
            shared_memory,
        )?;
        Ok(PreparedLaunch {
            scope: Scope::Plane,
            settings: RoutineSettings::Plane(settings.clone()),
            blueprint,
            grid,
            estimate,
            workspace: WorkspaceSpec::EMPTY,
        })
    }
}

/// Generic `Plane` Launch Function expanding `blueprint.composition` per plane at compile time.
///
/// # Operand Leaves
///
/// - `inputs`: read-only input `TileTensor` sequence matching the composition's declared inputs.
/// - `outputs`: mutable output `TileTensor` sequence matching the composition's declared outputs.
/// - `partitioning`: `Partitioning` mapping cubes and planes onto regions of the shared `Space`.
#[cube(launch_unchecked)]
pub fn plane_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] blueprint: Blueprint<E>,
) {
    for plane in &partitioning {
        let mut tiles = TileTable::open_region(
            inputs,
            outputs,
            scalars,
            &partitioning,
            &plane,
            comptime!(blueprint.region_space.clone()),
            comptime!(blueprint.bindings.clone()),
        );
        expand::<E, M>(
            comptime!(blueprint.composition.clone()),
            comptime!(blueprint.scope),
            &plane,
            &mut tiles,
        );
    }
}
