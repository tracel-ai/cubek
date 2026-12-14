use super::base::{
    self, CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineWalk, CubeStagedTmaBinding,
};
use crate::kernels::{
    CubeOrderLabel, MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};

/// `out = lhs · rhs` with the TMA engine landing each stage, as
/// [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine) does where it lands them,
/// issued by planes set aside to do nothing else: those walk the slots filling each a lap ahead, and the
/// rest walk them contracting, then each stores its own fragments. The two meet only on each
/// slot's barriers.
///
/// Unsupported where the TMA engine cannot land the stages, and where planes
/// cannot be set aside: one stage in flight, a fragment that can bounce through a scratch, or
/// planes splitting `K`
/// ([`CubeStagedFillingDecline`](cubek_microkernel::matmul::cube::CubeStagedFillingDecline)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedFillerMatmulRoutine;

/// Blueprint of [`CubeStagedFillerMatmulRoutine`].
pub type CubeStagedFillerMatmulRoutineBlueprint = CubeStagedMatmulRoutineBlueprint;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedFillerMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages, beside the ones that contract.
    pub filling_planes: NonZeroUsize,
    pub cube_order: CubeOrder,
}

impl CubeStagedFillerMatmulRoutine {
    /// Boxes against a packed input staged as it is stored, in fragments of the decoding
    /// instruction a plane (along `m`, `n` and `k`) and planes a cube (along `m` and `n`), beside
    /// a plane set aside to fill: it issues the descriptors and hands the scales to the copy
    /// engine, and the planes that contract only decode and multiply. Their instruction lays its
    /// rows along `n`: the weight decodes straight into the `A` it fills, and the activation's
    /// lane runs load into `B` as they lie, where an `A` interleaves two of its rows a register at
    /// a time. Each box is four steps of `K` deep: its stages keep the packed input's scales beside
    /// the codes, read four to a word along `KB`, and a stage shallower than a word of them would
    /// cut one.
    ///
    /// Measured on Qwen3-4B's projections at 512 rows and Qwen3-8B's at 2048 on an RTX PRO 6000
    /// (sm_120): the fewest boxes and rings that come within 3% of the TMA engine's fastest on
    /// every projection. A TMA fill without a filling plane never was the fastest, nor its
    /// instruction's rows along `m`.
    const STORED: [CubeStagedMatmulMicrokernelSettings; 3] = [
        CubeStagedMatmulMicrokernelSettings::stored((4, 2, 4), (2, 2), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
        CubeStagedMatmulMicrokernelSettings::stored((8, 2, 4), (2, 4), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
        // Eight planes along `n`: no two planes decode the same rhs fragment.
        CubeStagedMatmulMicrokernelSettings::stored((8, 1, 4), (1, 8), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
    ];

    /// The settings a product against a packed input races on `hw`: the boxes staged as stored
    /// (`STORED`), one plane filling. None without a bulk tensor copy.
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeStagedFillerMatmulRoutineSettings> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        Self::STORED
            .into_iter()
            .map(|microkernel| CubeStagedFillerMatmulRoutineSettings {
                microkernel,
                filling_planes: NonZeroUsize::MIN,
                cube_order: CubeOrder::RowMajor,
            })
            .collect()
    }
}

impl core::fmt::Display for CubeStagedFillerMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-tma-filler-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}

impl Routine for CubeStagedFillerMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedFillerMatmulRoutineSettings;
    type Blueprint = CubeStagedFillerMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// As [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)'s boxes, from
    /// the same race: the `64 × 128` box beside a filling plane, which puts twice the cubes on a
    /// narrow projection a prompt's chunk of rows would leave cores idle under; and the `128 ×
    /// 128` box on two by four planes, each four by four fragments four steps deep, which the long
    /// projections of Qwen3-8B want: its output projection takes 73.7 µs against the deep box's
    /// 86.0, its down projection 184.3 against 227.3. One plane filling. None without a bulk
    /// tensor copy.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        [
            ((2, 8, 2), (2, 2), Pipelining::DOUBLE),
            ((4, 4, 4), (2, 4), Pipelining::TRIPLE),
        ]
        .map(|(grid, planes, ring)| Self::Settings {
            microkernel: boxed(grid, planes).pipelined(ring),
            filling_planes: NonZeroUsize::MIN,
            cube_order: CubeOrder::RowMajor,
        })
        .into()
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = match problem.packings() != MatmulOperands::all(None) {
            true => Self::packed_settings(hw),
            false => Self::settings(hw),
        };
        first_served(
            settings
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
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

    /// As [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)'s through the TMA
    /// engine, its planes set aside where resolving admits them, launched beside the rest.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let fill = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: settings.filling_planes.get(),
        };
        base::prepare_filled(
            hw,
            problem,
            &settings.microkernel,
            settings.cube_order,
            fill,
        )
    }
}

impl MatmulRoutine<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>
    for CubeStagedFillerMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedFillerMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedFillerMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}
