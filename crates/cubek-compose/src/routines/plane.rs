//! `PlaneRoutine`: one plane per cube cooperating over each region.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::scope::Scope as ExecScope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::MicrokernelSet;
use crate::plan::{
    ContractChoice, LaunchBlueprint, PlaneBlueprint, PlaneSettings, PreparedLaunch, ProblemFormats,
    RoutineSettings,
};
use crate::problem::{ProblemComposition, ProblemNode};
use crate::routines::launch_common::run_composed_partitioning;
use crate::routines::preparer::StagePreparer;
use crate::routines::walked::try_prepare_plane_shuffle_gemv;

/// Number of planes per cube launched by `PlaneRoutine`.
const PLANE_ROUTINE_PLANE_COUNT: u32 = 1;
/// Parallel leaf extents explored by `PlaneRoutine` for contractions (explores GEMV K-splits).
const PLANE_CONTRACT_TILE_EXTENTS: [u32; 3] = [4, 8, 16];
/// Parallel leaf extents explored by `PlaneRoutine` for general compositions.
const PLANE_PARALLEL_TILE_EXTENTS: [u32; 2] = [8, 16];
/// Parallel leaf extents explored by `PlaneRoutine` for reductions (includes 1 row per plane).
const PLANE_REDUCE_TILE_EXTENTS: [u32; 3] = [1, 4, 8];

/// Scope-level Routine preparing single-plane launches (`PlaneBlueprint` + `plane_kernel`).
pub struct PlaneRoutine;

impl PlaneRoutine {
    /// Enumerate candidate [`PlaneSettings`] for `problem` on `hw`.
    pub fn settings_for<E>(hw: &Hardware, problem: &ProblemComposition<E>) -> Vec<PlaneSettings> {
        if hw.plane_size().is_err() {
            return Vec::new();
        }
        let has_contract = problem
            .nodes
            .iter()
            .any(|node| matches!(node, ProblemNode::Contract { .. }));
        let choices: &[ContractChoice] = if has_contract {
            &[ContractChoice::Shuffle, ContractChoice::Fragment]
        } else {
            &[ContractChoice::Shuffle]
        };

        let has_reduce = problem
            .nodes
            .iter()
            .any(|node| matches!(node, ProblemNode::Reduce { .. }));
        let tiles: &[u32] = if has_contract {
            &PLANE_CONTRACT_TILE_EXTENTS
        } else if has_reduce {
            &PLANE_REDUCE_TILE_EXTENTS
        } else {
            &PLANE_PARALLEL_TILE_EXTENTS
        };

        let mut settings = Vec::new();
        for &tile in tiles {
            let region_extents = StagePreparer::default_region_extents(problem, tile);
            for &contract in choices {
                let candidate = PlaneSettings {
                    region_extents: region_extents.clone(),
                    contract,
                };
                if !settings.contains(&candidate) {
                    settings.push(candidate);
                }
            }
        }
        settings
    }

    /// Pure host preparation producing a [`PreparedLaunch`] carrying a [`PlaneBlueprint`].
    pub fn prepare<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        settings: &PlaneSettings,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<PreparedLaunch<E>, Decline> {
        let plane_size = hw.plane_size()?;
        StagePreparer::check_unroll_bounds(problem)?;
        if settings.contract == ContractChoice::Shuffle
            && let Some(stage) = try_prepare_plane_shuffle_gemv(
                hw,
                problem,
                formats,
                plane_size,
                &settings.region_extents,
                value_alignment_ceilings,
            )?
        {
            return Ok(PreparedLaunch {
                settings: RoutineSettings::Plane(settings.clone()),
                partitioning: stage.partitioning,
                widths: stage.widths,
                blueprint: LaunchBlueprint::Plane(PlaneBlueprint {
                    kernel: stage.kernel,
                }),
                grid: stage.grid,
                estimate: stage.estimate,
                workspace: WorkspaceSpec::default(),
            });
        }
        let stage = StagePreparer::prepare(
            hw,
            problem,
            formats,
            &settings.region_extents,
            ExecScope::Plane,
            settings.contract,
            PLANE_ROUTINE_PLANE_COUNT,
            plane_size,
            value_alignment_ceilings,
        )?;
        Ok(PreparedLaunch {
            settings: RoutineSettings::Plane(settings.clone()),
            partitioning: stage.partitioning,
            widths: stage.widths,
            blueprint: LaunchBlueprint::Plane(PlaneBlueprint {
                kernel: stage.kernel,
            }),
            grid: stage.grid,
            estimate: stage.estimate,
            workspace: WorkspaceSpec::default(),
        })
    }
}

/// Generic Launch Function for `PlaneRoutine`.
///
/// # Operand Leaves
///
/// - `inputs`: read-only `Sequence<TileTensor>` bound in `ProblemComposition::inputs()` order.
/// - `outputs`: mutable `Sequence<TileTensor>` bound in `ProblemComposition::outputs()` order.
/// - `scalars`: runtime `Sequence<f32>` parameters indexed by `ExprNode::Scalar`.
/// - `partitioning`: cube-level `Partitioning` over the composition's `Space`.
#[cube(launch_unchecked)]
pub fn plane_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: &Partitioning,
    #[comptime] blueprint: PlaneBlueprint<E>,
) {
    run_composed_partitioning::<E, M>(
        inputs,
        outputs,
        scalars,
        partitioning,
        blueprint.kernel,
        ExecScope::Plane,
    );
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::devices;

    use super::*;

    #[test]
    fn declines_when_hardware_lacks_plane_feature() {
        let hw = devices::lacking_every_feature(devices::h100());
        let d = Dimension(0);
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(d, 16)]));
        let x = pc.input(&[d]);
        let out = pc.map(&[x], |e, [x]| e.mul(x, x));
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(1, 1, f32_ty);

        let settings = PlaneSettings {
            region_extents: vec![(d, 8)],
            contract: ContractChoice::Shuffle,
        };
        assert!(matches!(
            PlaneRoutine::prepare(&hw, &comp, &formats, &settings, None),
            Err(err) if !matches!(err, Decline::Broken { .. })
        ));
    }
}
