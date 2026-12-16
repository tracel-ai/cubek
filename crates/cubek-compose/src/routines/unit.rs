//! `UnitRoutine`: one thread per cube, guaranteed zero-feature floor for every valid stage.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::scope::Scope as ExecScope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::MicrokernelSet;
use crate::plan::{
    ContractChoice, LaunchBlueprint, PreparedLaunch, ProblemFormats, RoutineSettings,
    UnitBlueprint, UnitSettings,
};
use crate::problem::ProblemComposition;
use crate::routines::launch_common::run_composed_partitioning;
use crate::routines::preparer::StagePreparer;

/// Number of units launched per cube by `UnitRoutine`.
const UNIT_CUBE_UNIT_COUNT: u32 = 1;
/// Number of planes per cube in `UnitRoutine`.
const UNIT_PLANE_COUNT: u32 = 1;
/// Parallel leaf extents explored by `UnitRoutine`.
const UNIT_PARALLEL_TILE_EXTENTS: [u32; 2] = [1, 4];

/// Scope-level Routine preparing single-unit launches (`UnitBlueprint` + `unit_kernel`).
pub struct UnitRoutine;

impl UnitRoutine {
    /// Enumerate candidate [`UnitSettings`] for `problem`.
    pub fn settings_for<E>(problem: &ProblemComposition<E>) -> Vec<UnitSettings> {
        let mut settings = Vec::with_capacity(UNIT_PARALLEL_TILE_EXTENTS.len());
        for tile in UNIT_PARALLEL_TILE_EXTENTS {
            let region_extents = StagePreparer::default_region_extents(problem, tile);
            let candidate = UnitSettings { region_extents };
            if !settings.contains(&candidate) {
                settings.push(candidate);
            }
        }
        settings
    }

    /// Pure host preparation producing a [`PreparedLaunch`] carrying a [`UnitBlueprint`].
    pub fn prepare<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        settings: &UnitSettings,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<PreparedLaunch<E>, Decline> {
        let stage = StagePreparer::prepare(
            hw,
            problem,
            formats,
            &settings.region_extents,
            ExecScope::Unit,
            ContractChoice::Shuffle,
            UNIT_PLANE_COUNT,
            UNIT_CUBE_UNIT_COUNT,
            value_alignment_ceilings,
        )?;
        Ok(PreparedLaunch {
            settings: RoutineSettings::Unit(settings.clone()),
            partitioning: stage.partitioning,
            widths: stage.widths,
            blueprint: LaunchBlueprint::Unit(UnitBlueprint {
                kernel: stage.kernel,
            }),
            grid: stage.grid,
            estimate: stage.estimate,
            workspace: WorkspaceSpec::default(),
        })
    }
}

/// Generic Launch Function for `UnitRoutine`.
///
/// # Operand Leaves
///
/// - `inputs`: read-only `Sequence<TileTensor>` bound in `ProblemComposition::inputs()` order.
/// - `outputs`: mutable `Sequence<TileTensor>` bound in `ProblemComposition::outputs()` order.
/// - `scalars`: runtime `Sequence<f32>` parameters indexed by `ExprNode::Scalar`.
/// - `partitioning`: cube-level `Partitioning` over the composition's `Space`.
#[cube(launch_unchecked)]
pub fn unit_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: &Partitioning,
    #[comptime] blueprint: UnitBlueprint<E>,
) {
    run_composed_partitioning::<E, M>(
        inputs,
        outputs,
        scalars,
        partitioning,
        blueprint.kernel,
        ExecScope::Unit,
    );
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::devices;

    use super::*;

    #[test]
    fn prepares_on_featureless_hardware() {
        let hw = devices::lacking_every_feature(devices::h100());
        let d = Dimension(0);
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(d, 16)]));
        let x = pc.input(&[d]);
        let out = pc.map(&[x], |e, [x]| e.mul(x, x));
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(1, 1, f32_ty);

        let settings = UnitRoutine::settings_for(&comp);
        let launch = UnitRoutine::prepare(&hw, &comp, &formats, &settings[0], None).expect("admitted");
        assert!(matches!(launch.blueprint, LaunchBlueprint::Unit(_)));
    }
}
