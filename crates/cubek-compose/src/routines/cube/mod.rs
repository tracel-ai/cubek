//! `CubeRoutine` and its generic `cube_kernel<E, M>` Launch Function (0+ staged operands in
//! `Stages` plus cross-plane shared-memory cooperation).

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::microkernel::Residency;
use cubek_std::scope::Scope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::{MicrokernelSet, TileTable, expand};
use crate::plan::{
    Blueprint, CubeSettings, NodeMicrokernelSetting, PreparedLaunch, RoutineSettings, StagingPlan,
};
use crate::problem::{DimensionRole, ProblemComposition};
use crate::routines::shared::{
    assign_microkernels, build_partitioning, check_resources, resolve_widths,
};

/// Cube-scope Routine: planes inside each cube cooperate via shared memory, optionally pipelining
/// operands through `Stages` (with TMA / async / unit-copy decided per operand by Lowering).
pub struct CubeRoutine;

impl CubeRoutine {
    /// Generate structural `CubeSettings` over `DimensionRole`s and `Hardware` capabilities.
    pub fn settings_for(
        hw: &Hardware,
        roles: &[(Dimension, DimensionRole)],
        microkernels: Vec<NodeMicrokernelSetting>,
        has_contract: bool,
        has_reused_intermediate: bool,
    ) -> Vec<CubeSettings> {
        if !hw
            .properties
            .features
            .plane
            .contains(cubecl::features::Plane::Ops)
        {
            return Vec::new();
        }

        let boxes: &[u32] = if has_contract {
            &[16, 32, 64]
        } else {
            &[32, 64, 128]
        };
        let planes_list: &[u32] = &[2, 4, 8];
        let stage_depths: &[u8] = if has_contract { &[1, 2, 3] } else { &[0] };
        let residencies: &[Residency] = if has_reused_intermediate {
            &[Residency::Registers, Residency::SharedMemory]
        } else {
            &[Residency::Registers]
        };

        let mut settings = Vec::new();
        for &tile in boxes {
            for &plane_count in planes_list {
                for &stage_depth in stage_depths {
                    for &intermediate_residency in residencies {
                        let region_extents: Vec<(Dimension, u32)> = roles
                            .iter()
                            .map(|&(d, role)| match role {
                                DimensionRole::Parallel => (d, tile),
                                DimensionRole::Reduced => (d, tile),
                                DimensionRole::Role => (d, 1),
                            })
                            .collect();
                        settings.push(CubeSettings {
                            region_extents,
                            plane_count,
                            planes_along_reduced: 1,
                            stage_depth,
                            filler_planes: 0,
                            plane_group_size: 1,
                            intermediate_residency,
                            microkernels: microkernels.clone(),
                        });
                    }
                }
            }
        }

        // Add reduced-axis cross-plane cooperation settings (replaces CubeShuffle / CubeGroups).
        if roles.iter().any(|(_, r)| *r == DimensionRole::Reduced) {
            for &planes_along_reduced in &[2u32, 4] {
                let region_extents: Vec<(Dimension, u32)> = roles
                    .iter()
                    .map(|&(d, role)| match role {
                        DimensionRole::Parallel => (d, 16),
                        DimensionRole::Reduced => (d, 32),
                        DimensionRole::Role => (d, 1),
                    })
                    .collect();
                settings.push(CubeSettings {
                    region_extents,
                    plane_count: planes_along_reduced,
                    planes_along_reduced,
                    stage_depth: 0,
                    filler_planes: 0,
                    plane_group_size: 1,
                    intermediate_residency: Residency::SharedMemory,
                    microkernels: microkernels.clone(),
                });
            }
        }

        settings
    }

    /// Pure host `prepare` for `CubeRoutine`.
    ///
    /// # Errors
    ///
    /// Declines when plane operations are missing or cube/shared-memory limits are exceeded.
    pub fn prepare_launch<E: Clone + core::fmt::Debug>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        settings: &CubeSettings,
    ) -> Result<PreparedLaunch<E>, Decline> {
        if !hw
            .properties
            .features
            .plane
            .contains(cubecl::features::Plane::Ops)
        {
            return Err(Decline::Unserved {
                why: "device lacks plane operations required by CubeRoutine",
            });
        }
        let plane_width = hw.plane_dim()?;
        let total_planes = settings
            .plane_count
            .saturating_add(u32::from(settings.filler_planes));
        let max_units = hw.properties.hardware.max_units_per_cube;
        if total_planes.saturating_mul(plane_width) > max_units {
            return Err(Decline::Unserved {
                why: "cube plane count exceeds device max_units_per_cube",
            });
        }

        let partitioning =
            build_partitioning(problem, &settings.region_extents, settings.plane_count)?;
        let composition = assign_microkernels(
            problem,
            Scope::Cube,
            &settings.microkernels,
            settings.intermediate_residency,
        )?;
        let widths = resolve_widths(hw, problem, &partitioning);

        let staged_values = if settings.stage_depth > 0 {
            problem.inputs()
        } else {
            Vec::new()
        };
        let stage_tile_bytes: usize = staged_values
            .iter()
            .map(|&vid| {
                let spec = problem.value(vid);
                let cells: usize = spec
                    .dimensions
                    .iter()
                    .map(|&d| {
                        settings
                            .region_extents
                            .iter()
                            .find(|(rd, _)| *rd == d)
                            .map(|(_, s)| *s as usize)
                            .unwrap_or(1)
                            .min(problem.space.extent(d))
                    })
                    .product();
                cells.saturating_mul(spec.elem.size())
            })
            .sum();
        let ring_bytes = stage_tile_bytes.saturating_mul(usize::from(settings.stage_depth));
        let scratch_bytes = match settings.intermediate_residency {
            Residency::SharedMemory => 4096,
            _ => 0,
        };
        let shared_memory = ring_bytes.saturating_add(scratch_bytes);

        let staging = Some(StagingPlan {
            staged_values,
            stage_depth: settings.stage_depth,
            filler_planes: settings.filler_planes,
            hypercube_merge: None,
            hypercube_schedule: None,
        });

        let (blueprint, grid, estimate) = check_resources(
            hw,
            problem,
            Scope::Cube,
            settings.intermediate_residency,
            partitioning,
            composition,
            widths,
            staging,
            plane_width,
            shared_memory,
        )?;

        Ok(PreparedLaunch {
            scope: Scope::Cube,
            settings: RoutineSettings::Cube(settings.clone()),
            blueprint,
            grid,
            estimate,
            workspace: WorkspaceSpec::EMPTY,
        })
    }
}

/// Generic `Cube` Launch Function expanding `blueprint.composition` per cube at compile time.
///
/// # Operand Leaves
///
/// - `inputs`: read-only input `TileTensor` sequence matching the composition's declared inputs.
/// - `outputs`: mutable output `TileTensor` sequence matching the composition's declared outputs.
/// - `partitioning`: `Partitioning` mapping cubes and planes onto regions of the shared `Space`.
#[cube(launch_unchecked)]
pub fn cube_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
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
