use super::base::CubeStagedTmaBinding;
use super::base::{
    self, CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineWalk, CubeStagedPlacement,
};
use crate::kernels::{
    CubeOrderLabel, MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedStore,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

/// `out = lhs · rhs` on a plane group MMA: groups of planes issue each instruction together out of
/// stages the TMA engine lands swizzled, issued by planes set aside to fill, which release a stage
/// only once the MMAs reading it are done; each group's sum drains straight into its output.
///
/// Declined where the device or product takes no plane group MMA, where the TMA engine cannot land
/// the stages, and where the sum would be merged, along `K` or through a bounce.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedWgmmaMatmulRoutine;

/// Blueprint of [`CubeStagedWgmmaMatmulRoutine`].
pub type CubeStagedWgmmaMatmulRoutineBlueprint = CubeStagedMatmulRoutineBlueprint;

/// Declined when [`CubeStagedWgmmaMatmulRoutine`] is given settings whose plane holder is not
/// [`ComputeScope::MMA_PLANE_GROUP`].
const MATMUL_WGMMA_REQUIRES_PLANE_GROUP: Decline = Decline::Unserved {
    why: "cube-staged-wgmma requires a plane-group MMA holder",
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedWgmmaMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    pub cube_order: CubeOrder,
}

impl CubeStagedWgmmaMatmulRoutine {
    /// How it fills its stages: the TMA engine, issued by one plane set aside, which a plane group
    /// MMA needs to release a stage only once its MMAs are done with it.
    const FILL: CubeStagedFill = CubeStagedFill {
        engine: CopyEngine::Tma,
        filling_planes: 1,
    };
}

impl core::fmt::Display for CubeStagedWgmmaMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-wgmma-matmul {}{}",
            self.microkernel,
            CubeOrderLabel(self.cube_order)
        )
    }
}

impl Routine for CubeStagedWgmmaMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedWgmmaMatmulRoutineSettings;
    type Blueprint = CubeStagedWgmmaMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Two plane groups along `m`, each one `64 × 128` instruction four steps of `K` a stage (a
    /// 128-byte swizzle span of `f16`), two stages in flight. None without a bulk tensor copy and
    /// a plane group MMA.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !hw.bulk_tensor_copy() || hw.properties.features.matmul.wgmma.iter().next().is_none() {
            return Vec::new();
        }
        vec![Self::Settings {
            microkernel: CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(1, 16, 4),
                MatmulPlaneLayout::new(2, 1),
            )
            .pipelined(Pipelining::DOUBLE)
            .held_by(ComputeScope::MMA_PLANE_GROUP),
            cube_order: CubeOrder::RowMajor,
        }]
    }

    fn vectorize(
        microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        base::vectorize(microkernel, partitioning, vectorization);
    }

    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        base::estimate(problem, blueprint, grid, estimate);
    }

    /// As [`CubeStagedFillerMatmulRoutine`](crate::kernels::CubeStagedFillerMatmulRoutine)'s
    /// over one filling plane; the microkernel refuses a plane group MMA its fill and drain do not
    /// serve.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if settings.microkernel.plane.holder != ComputeScope::MMA_PLANE_GROUP {
            return Err(MATMUL_WGMMA_REQUIRES_PLANE_GROUP);
        }
        // The problem its microkernel plans on, every packed input read as it reads it.
        let (read, picked) = CubeStagedPlacement::planned(
            hw,
            problem,
            &settings.microkernel,
            Self::FILL,
            CubeStagedStore::Fragments,
        )?;
        let placement = CubeStagedPlacement::new(
            hw,
            &read,
            &settings.microkernel,
            settings.cube_order,
            Self::FILL,
            CubeStagedStore::Fragments,
            picked,
        )?;
        placement.check_tma_fill(hw)?;
        placement.prepare(hw)
    }
}

impl MatmulRoutine<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>
    for CubeStagedWgmmaMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedWgmmaMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedWgmmaMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}
