//! `CubeRoutine`: multiple planes cooperating inside one cube via shared memory.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Partitioning, TileTensor};
use cubek_std::Hardware;
use cubek_std::scope::Scope as ExecScope;
use cubek_std::workspace::WorkspaceSpec;

use crate::expand::MicrokernelSet;
use crate::plan::{
    ContractChoice, CubeBlueprint, CubeSettings, LaunchBlueprint, PreparedLaunch, ProblemFormats,
    RoutineSettings,
};
use crate::problem::{DimensionRole, ProblemComposition, ProblemNode};
use crate::routines::launch_common::run_composed_partitioning;
use crate::routines::preparer::StagePreparer;
use crate::routines::walked::{try_prepare_cube_staged_contract, try_prepare_streamed_attention};

/// Parallel leaf extents explored by `CubeRoutine` for reductions and contractions.
const CUBE_PARALLEL_TILE_EXTENTS: [u32; 3] = [1, 4, 16];
/// Parallel leaf extents explored by `CubeRoutine` for pure pointwise maps (preserves vector width).
const CUBE_MAP_TILE_EXTENTS: [u32; 2] = [16, 32];
/// Plane counts per cube explored by `CubeRoutine`.
const CUBE_PLANE_COUNTS: [u32; 3] = [2, 4, 8];
/// Plane counts per cube explored for attention stages (enables 16-plane KV-split decode).
const CUBE_ATTENTION_PLANE_COUNTS: [u32; 4] = [2, 4, 8, 16];

/// Scope-level Routine preparing multi-plane cube launches (`CubeBlueprint` + `cube_kernel`).
pub struct CubeRoutine;

impl CubeRoutine {
    /// Enumerate candidate [`CubeSettings`] for `problem` on `hw`.
    pub fn settings_for<E>(hw: &Hardware, problem: &ProblemComposition<E>) -> Vec<CubeSettings> {
        let Ok(plane_size) = hw.plane_size() else {
            return Vec::new();
        };
        let has_parallel = problem
            .dimension_roles()
            .iter()
            .any(|&(_, role)| role == DimensionRole::Parallel);
        if !has_parallel {
            return Vec::new();
        }
        let has_contract = problem
            .nodes
            .iter()
            .any(|node| matches!(node, ProblemNode::Contract { .. }));
        let has_reduce = problem
            .nodes
            .iter()
            .any(|node| matches!(node, ProblemNode::Reduce { .. }));
        let has_softmax = problem.nodes.iter().any(|node| {
            matches!(
                node,
                ProblemNode::Reduce {
                    algebra: cubek_std::expr::ReductionAlgebra::OnlineSoftmax
                        | cubek_std::expr::ReductionAlgebra::OnlineSoftmaxProduct,
                    ..
                }
            )
        });
        let contract_choices: &[ContractChoice] = if has_contract {
            &[ContractChoice::Fragment, ContractChoice::Shuffle]
        } else {
            &[ContractChoice::Shuffle]
        };
        let tiles: &[u32] = if !has_contract && !has_reduce {
            &CUBE_MAP_TILE_EXTENTS
        } else {
            &CUBE_PARALLEL_TILE_EXTENTS
        };
        let plane_counts: &[u32] = if has_contract && has_softmax {
            &CUBE_ATTENTION_PLANE_COUNTS
        } else {
            &CUBE_PLANE_COUNTS
        };

        let mut settings = Vec::new();
        for &tile in tiles {
            let region_extents = StagePreparer::default_region_extents(problem, tile);
            for &plane_count in plane_counts {
                if plane_count.saturating_mul(plane_size) > hw.properties.hardware.max_units_per_cube
                {
                    continue;
                }
                for &contract in contract_choices {
                    let candidate = CubeSettings {
                        region_extents: region_extents.clone(),
                        plane_count,
                        contract,
                    };
                    if !settings.contains(&candidate) {
                        settings.push(candidate);
                    }
                }
            }
        }
        settings
    }

    /// Pure host preparation producing a [`PreparedLaunch`] carrying a [`CubeBlueprint`].
    pub fn prepare<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        settings: &CubeSettings,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<PreparedLaunch<E>, Decline> {
        let plane_size = hw.plane_size()?;
        if settings.plane_count == 0 || settings.plane_count > 32 {
            return Err(Decline::Unserved {
                why: "CubeRoutine requires between 1 and 32 planes per cube",
            });
        }
        let has_parallel = problem
            .dimension_roles()
            .iter()
            .any(|&(_, role)| role == DimensionRole::Parallel);
        if !has_parallel {
            return Err(Decline::Unserved {
                why: "CubeRoutine requires at least one parallel dimension to distribute across planes",
            });
        }
        StagePreparer::check_unroll_bounds(problem)?;

        // 1. Single-launch KV-streaming FlashAttention (`Stages::smem` + `walk_every(&[KV])`).
        if let Some(stage) = try_prepare_streamed_attention(
            hw,
            problem,
            formats,
            settings.plane_count,
            plane_size,
            &settings.region_extents,
            value_alignment_ceilings,
        )? {
            return Ok(PreparedLaunch {
                settings: RoutineSettings::Cube(settings.clone()),
                partitioning: stage.partitioning,
                widths: stage.widths,
                blueprint: LaunchBlueprint::Cube(CubeBlueprint {
                    kernel: stage.kernel,
                }),
                grid: stage.grid,
                estimate: stage.estimate,
                workspace: WorkspaceSpec::default(),
            });
        }

        // 2. K-walked multi-plane CubeStaged GEMM (`Stages::smem_factors` + MMA / software tiled).
        if let Some(stage) = try_prepare_cube_staged_contract(
            hw,
            problem,
            formats,
            settings.contract,
            settings.plane_count,
            plane_size,
            &settings.region_extents,
            value_alignment_ceilings,
        )? {
            return Ok(PreparedLaunch {
                settings: RoutineSettings::Cube(settings.clone()),
                partitioning: stage.partitioning,
                widths: stage.widths,
                blueprint: LaunchBlueprint::Cube(CubeBlueprint {
                    kernel: stage.kernel,
                }),
                grid: stage.grid,
                estimate: stage.estimate,
                workspace: WorkspaceSpec::default(),
            });
        }

        // 3. General flat cube-scoped composition (RMSNorm, SwiGLU, Reduce, Scan, Conv, etc.).
        let stage = StagePreparer::prepare(
            hw,
            problem,
            formats,
            &settings.region_extents,
            ExecScope::Cube,
            settings.contract,
            settings.plane_count,
            plane_size,
            value_alignment_ceilings,
        )?;
        Ok(PreparedLaunch {
            settings: RoutineSettings::Cube(settings.clone()),
            partitioning: stage.partitioning,
            widths: stage.widths,
            blueprint: LaunchBlueprint::Cube(CubeBlueprint {
                kernel: stage.kernel,
            }),
            grid: stage.grid,
            estimate: stage.estimate,
            workspace: WorkspaceSpec::default(),
        })
    }
}

/// Generic Launch Function for `CubeRoutine`.
///
/// # Operand Leaves
///
/// - `inputs`: read-only `Sequence<TileTensor>` bound in `ProblemComposition::inputs()` order.
/// - `outputs`: mutable `Sequence<TileTensor>` bound in `ProblemComposition::outputs()` order.
/// - `scalars`: runtime `Sequence<f32>` parameters indexed by `ExprNode::Scalar`.
/// - `partitioning`: cube-level `Partitioning` over the composition's `Space`.
#[cube(launch_unchecked)]
pub fn cube_kernel<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: &Partitioning,
    #[comptime] blueprint: CubeBlueprint<E>,
) {
    run_composed_partitioning::<E, M>(
        inputs,
        outputs,
        scalars,
        partitioning,
        blueprint.kernel,
        ExecScope::Cube,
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
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(d, 32)]));
        let x = pc.input(&[d]);
        let out = pc.map(&[x], |e, [x]| e.mul(x, x));
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(1, 1, f32_ty);

        let settings = CubeSettings {
            region_extents: vec![(d, 16)],
            plane_count: 2,
            contract: ContractChoice::Shuffle,
        };
        assert!(matches!(
            CubeRoutine::prepare(&hw, &comp, &formats, &settings, None),
            Err(err) if !matches!(err, Decline::Broken { .. })
        ));
    }
}
