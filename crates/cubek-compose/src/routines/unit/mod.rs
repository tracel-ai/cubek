//! `UnitRoutine` and its generic `unit_kernel<E, M>` Launch Function (universal fallback floor).

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::microkernel::Residency;
use cubek_std::scope::Scope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::{MicrokernelSet, TileTable, expand};
use crate::plan::{
    Blueprint, NodeMicrokernelSetting, PreparedLaunch, RoutineSettings, UnitSettings,
};
use crate::problem::{DimensionRole, ProblemComposition};
use crate::routines::shared::{
    assign_microkernels, build_partitioning, check_resources, resolve_widths,
};

/// Universal fallback Routine: each thread executes its leaf region in registers with zero
/// plane, shared-memory, or hardware-feature requirements.
pub struct UnitRoutine;

impl UnitRoutine {
    /// Generate structural `UnitSettings` for `roles` on `hw`.
    pub fn settings_for(
        _hw: &Hardware,
        roles: &[(Dimension, DimensionRole)],
        microkernels: Vec<NodeMicrokernelSetting>,
    ) -> Vec<UnitSettings> {
        let mut settings = Vec::new();
        for tile in [1u32, 2, 4] {
            let region_extents: Vec<(Dimension, u32)> = roles
                .iter()
                .map(|&(d, role)| match role {
                    DimensionRole::Parallel => (d, tile),
                    DimensionRole::Reduced => (d, tile),
                    DimensionRole::Role => (d, 1),
                })
                .collect();
            settings.push(UnitSettings {
                region_extents,
                microkernels: microkernels.clone(),
            });
        }
        settings
    }

    /// Pure host `prepare` for `UnitRoutine`.
    ///
    /// # Errors
    ///
    /// Returns `Decline::Unserved` when the space is empty or exceeds device grid limits.
    pub fn prepare_launch<E: Clone + core::fmt::Debug>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        settings: &UnitSettings,
    ) -> Result<PreparedLaunch<E>, Decline> {
        let partitioning = build_partitioning(problem, &settings.region_extents, 1)?;
        let composition =
            assign_microkernels(problem, Scope::Unit, &settings.microkernels, Residency::Registers)?;
        let widths = resolve_widths(hw, problem, &partitioning);
        let (blueprint, grid, estimate) = check_resources(
            hw,
            problem,
            Scope::Unit,
            Residency::Registers,
            partitioning,
            composition,
            widths,
            None,
            1,
            0,
        )?;
        Ok(PreparedLaunch {
            scope: Scope::Unit,
            settings: RoutineSettings::Unit(settings.clone()),
            blueprint,
            grid,
            estimate,
            workspace: WorkspaceSpec::EMPTY,
        })
    }
}

/// Generic `Unit` Launch Function expanding `blueprint.composition` at compile time.
///
/// # Operand Leaves
///
/// - `inputs`: read-only input `TileTensor` sequence matching the composition's declared inputs.
/// - `outputs`: mutable output `TileTensor` sequence matching the composition's declared outputs.
/// - `partitioning`: `Partitioning` mapping cubes and units onto regions of the shared `Space`.
#[cube(launch_unchecked)]
pub fn unit_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] blueprint: Blueprint<E>,
) {
    for region in &partitioning {
        let mut tiles = TileTable::open_region(
            inputs,
            outputs,
            scalars,
            &partitioning,
            &region,
            comptime!(blueprint.region_space.clone()),
            comptime!(blueprint.bindings.clone()),
        );
        expand::<E, M>(
            comptime!(blueprint.composition.clone()),
            comptime!(blueprint.scope),
            &region,
            &mut tiles,
        );
    }
}
