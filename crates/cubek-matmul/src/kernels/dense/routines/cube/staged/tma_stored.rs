use super::base::{
    self, CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineWalk, CubeStagedPlacement,
    CubeStagedTmaBinding,
};
use super::block_scaled::{self, StagedShape};
use crate::kernels::{
    CUBE_STRIPS, CubeOrderLabel, MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedStore, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};

/// `out = lhs · rhs` with the TMA engine landing each stage
/// ([`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)), or planes set
/// aside issuing it ([`CubeStagedFillerMatmulRoutine`](crate::kernels::CubeStagedFillerMatmulRoutine)),
/// and the box stored by the TMA engine too: the planes drain it into shared memory laid dense,
/// and one bulk copy stores it, clipped at the output's edge, every row of the box leaving whole
/// ([`CubeStagedStore::Tma`]).
///
/// Declined where its fill is, and where a descriptor cannot store the box
/// ([`CubeStagedTmaStoreDecline`](cubek_microkernel::matmul::cube::CubeStagedTmaStoreDecline)): an
/// output a sink or one whose rows are one element wide, among others.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedTmaStoredMatmulRoutine;

/// Blueprint of [`CubeStagedTmaStoredMatmulRoutine`].
pub type CubeStagedTmaStoredMatmulRoutineBlueprint = CubeStagedMatmulRoutineBlueprint;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedTmaStoredMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages, beside the ones that contract: none, or as many as
    /// [`CubeStagedFillerMatmulRoutine`](crate::kernels::CubeStagedFillerMatmulRoutine) sets
    /// aside.
    pub filling_planes: usize,
    pub cube_order: CubeOrder,
}

impl CubeStagedTmaStoredMatmulRoutine {
    /// The settings a block-scaled product read as stored races on `hw`: the boxes
    /// `block_scaled_whole_box_settings` and `block_scaled_extended_whole_box_settings` list, each
    /// kept where this routine serves it on a product of its own box. None without a bulk tensor
    /// copy.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<CubeStagedTmaStoredMatmulRoutineSettings> {
        let mut listed = Self::block_scaled_whole_box_settings(
            hw,
            CubeStagedTmaStoredMatmulRoutineSettings::new,
            |problem, setting| Self::prepare(hw, problem, setting),
        );
        for setting in Self::block_scaled_extended_whole_box_settings(
            hw,
            CubeStagedTmaStoredMatmulRoutineSettings::new,
            |problem, setting| Self::prepare(hw, problem, setting),
        ) {
            if !listed.contains(&setting) {
                listed.push(setting);
            }
        }
        listed
    }
}

impl CubeStagedTmaStoredMatmulRoutine {
    /// The settings a float product races in a routine whose planes drain its box whole into
    /// shared memory, this one's and
    /// [`CubeStagedRegionMatmulRoutine`](crate::kernels::CubeStagedRegionMatmulRoutine)'s, each
    /// microkernel handed to `setting` with its filling planes and cube order. From the same race
    /// as [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)'s: the `64 × 128`
    /// box four steps deep beside a filling plane, whose stored box costs no cube a core where the
    /// stages already hold one alone; and the `64 × 64` box beside a filling plane, which a
    /// projection with few columns needs to fill the device at all: a 512-row chunk of
    /// Qwen3-0.6B's output projection is 128 of the `64 × 128` boxes for 188 cores, and on the
    /// `64 × 64` it takes 16.4 µs against 22.5, what cuBLAS takes. Both fit their ring and box in
    /// 99 KB. None without a bulk tensor copy.
    pub(crate) fn whole_box_settings<S>(
        hw: &Hardware,
        setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
    ) -> Vec<S> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        [((2, 8, 4), (2, 2)), ((2, 4, 4), (2, 2))]
            .map(|(grid, planes)| {
                setting(
                    boxed(grid, planes).pipelined(Pipelining::TRIPLE),
                    1,
                    CubeOrder::RowMajor,
                )
            })
            .into()
    }

    /// The settings a block-scaled product read as stored races in a routine whose planes drain
    /// its box whole into shared memory, each microkernel handed to `setting` with its filling
    /// planes and cube order, and kept where `prepare` serves it on a product of its own box
    /// (`block_scaled::block_scaled_settings`): for a prompt's rows, four by four steps on two by
    /// four planes, and two by four on four by two or two by four planes, three stages in flight,
    /// which a contraction of a few thousand finishes sooner with; and the first beside two
    /// filling planes, four stages in flight. None without a bulk tensor copy.
    pub(crate) fn block_scaled_whole_box_settings<S: PartialEq>(
        hw: &Hardware,
        setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
        prepare: impl Fn(
            &MatmulRoutineProblem,
            &S,
        ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
    ) -> Vec<S> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let shape = |steps, planes| StagedShape {
            steps,
            planes,
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        };
        let shapes = [
            shape((4, 4, 1), (2, 4)),
            shape((2, 4, 1), (4, 2)),
            shape((2, 4, 1), (2, 4)),
        ];
        let setting = &setting;
        let filled_by = |fill: CubeStagedFill| {
            move |microkernel| setting(microkernel, fill.filling_planes, CubeOrder::RowMajor)
        };
        let mut listed = block_scaled::block_scaled_settings(
            hw,
            &shapes,
            CubeStagedFill::BY_TMA,
            CubeStagedStore::Tma,
            filled_by(CubeStagedFill::BY_TMA),
            &prepare,
        );
        // The `128 × 128` box beside two filling planes: the activation's scale words, which the
        // units copy, are then theirs alone, so the planes that contract never wait for a slot to
        // empty before filling it. The box takes the ring's bytes once the walk is over, which
        // leaves room for a fourth stage. On an RTX PRO 6000, Devstral Small 2's gate/up at 512
        // rows: 313 µs every plane filling, 297 beside two filling planes over three stages, 281
        // over four.
        let deep = StagedShape {
            pipelining: Pipelining::QUAD,
            ..shapes[0]
        };
        let beside_two_planes = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: 2,
        };
        listed.extend(block_scaled::block_scaled_settings(
            hw,
            &[deep],
            beside_two_planes,
            CubeStagedStore::Tma,
            filled_by(beside_two_planes),
            &prepare,
        ));
        listed
    }

    /// Additional curated `M >= 32` and large-`M` block-scaled whole-box settings raced by plain
    /// block-scaled matmuls and dedicated block-scaled region launches on `hw`: `32×32`, `32×64`,
    /// `32×128`, `64×32`, `64×64`, `64×128`, `128×64`, and alternate-layout `128×128` boxes
    /// across zero and two filling planes, plus [`CUBE_STRIPS`] orders on the wide two-filler
    /// shapes. None without a bulk tensor copy.
    pub(crate) fn block_scaled_extended_whole_box_settings<S: PartialEq>(
        hw: &Hardware,
        setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
        prepare: impl Fn(
            &MatmulRoutineProblem,
            &S,
        ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
    ) -> Vec<S> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let shape = |steps, planes, pipelining| StagedShape {
            steps,
            planes,
            planes_along_k: 1,
            pipelining,
        };
        let (double, triple, quad) = (Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD);
        let no_filler_shapes = [
            // 32×N compact decode boxes.
            shape((2, 1, 1), (1, 4), quad),
            shape((2, 2, 1), (1, 4), quad),
            shape((1, 2, 1), (2, 4), quad),
            shape((2, 4, 1), (1, 4), triple),
            shape((2, 4, 1), (1, 4), quad),
            shape((1, 4, 1), (2, 4), triple),
            shape((1, 4, 1), (2, 4), quad),
            // 64×N decode boxes (32, 64, 128 cols).
            shape((2, 1, 1), (2, 4), quad),
            shape((2, 2, 1), (2, 2), quad),
            shape((2, 2, 1), (2, 4), triple),
            shape((2, 2, 1), (2, 4), quad),
            shape((2, 4, 1), (2, 2), quad),
            shape((2, 8, 1), (2, 2), double),
        ];
        let two_filler_shapes = [
            // 32×N two-filler boxes.
            shape((2, 1, 1), (1, 4), quad),
            shape((2, 2, 1), (1, 4), quad),
            shape((1, 2, 1), (2, 4), quad),
            shape((2, 4, 1), (1, 4), triple),
            shape((2, 4, 1), (1, 4), quad),
            shape((1, 4, 1), (2, 4), triple),
            shape((1, 4, 1), (2, 4), quad),
            // 64×N two-filler boxes.
            shape((2, 1, 1), (2, 4), quad),
            shape((2, 2, 1), (2, 2), quad),
            shape((2, 2, 1), (2, 4), triple),
            shape((2, 2, 1), (2, 4), quad),
            shape((2, 4, 1), (2, 2), quad),
            shape((2, 4, 1), (2, 4), triple),
            shape((2, 4, 1), (2, 4), quad),
            shape((2, 8, 1), (2, 2), triple),
            shape((2, 8, 1), (2, 2), quad),
            // 128×N prefill boxes.
            shape((2, 4, 1), (4, 2), triple),
            shape((2, 4, 1), (4, 2), quad),
            shape((4, 2, 1), (2, 4), triple),
            shape((4, 2, 1), (2, 4), quad),
            shape((2, 8, 1), (4, 2), quad),
        ];
        let strip_shapes = [
            shape((4, 4, 1), (2, 4), quad),
            shape((2, 4, 1), (4, 2), triple),
            shape((2, 4, 1), (4, 2), quad),
            shape((2, 4, 1), (2, 4), quad),
        ];
        let beside_two_planes = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: 2,
        };
        let setting = &setting;
        let ordered = |fill: CubeStagedFill, cube_order: CubeOrder| {
            move |microkernel| setting(microkernel, fill.filling_planes, cube_order)
        };
        let mut listed = Vec::new();
        let mut append_unique = |candidates: Vec<S>| {
            for candidate in candidates {
                if !listed.contains(&candidate) {
                    listed.push(candidate);
                }
            }
        };
        append_unique(block_scaled::block_scaled_settings(
            hw,
            &no_filler_shapes,
            CubeStagedFill::BY_TMA,
            CubeStagedStore::Tma,
            ordered(CubeStagedFill::BY_TMA, CubeOrder::RowMajor),
            &prepare,
        ));
        append_unique(block_scaled::block_scaled_settings(
            hw,
            &two_filler_shapes,
            beside_two_planes,
            CubeStagedStore::Tma,
            ordered(beside_two_planes, CubeOrder::RowMajor),
            &prepare,
        ));
        for cube_order in CUBE_STRIPS {
            append_unique(block_scaled::block_scaled_settings(
                hw,
                &strip_shapes,
                beside_two_planes,
                CubeStagedStore::Tma,
                ordered(beside_two_planes, cube_order),
                &prepare,
            ));
        }
        listed
    }
}

impl CubeStagedTmaStoredMatmulRoutineSettings {
    fn new(
        microkernel: CubeStagedMatmulMicrokernelSettings,
        filling_planes: usize,
        cube_order: CubeOrder,
    ) -> Self {
        Self {
            microkernel,
            filling_planes,
            cube_order,
        }
    }
}

impl core::fmt::Display for CubeStagedTmaStoredMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-tma-stored-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}

impl Routine for CubeStagedTmaStoredMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedTmaStoredMatmulRoutineSettings;
    type Blueprint = CubeStagedTmaStoredMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// The boxes `whole_box_settings` lists: the `64 × 128` box four steps deep and the `64 × 64`
    /// box, each beside a filling plane. None without a bulk tensor copy.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        Self::whole_box_settings(hw, Self::Settings::new)
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = match problem.packings() != MatmulOperands::all(None) {
            true => Self::block_scaled_settings(hw),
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
    /// engine checked against the box it stores too, before the box is sized
    /// (`CubeStagedPlacement::new`).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let fill = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: settings.filling_planes,
        };
        // The problem its microkernel plans on, every packed input read as it reads it.
        let (read, picked) = CubeStagedPlacement::planned(
            hw,
            problem,
            &settings.microkernel,
            fill,
            CubeStagedStore::Tma,
        )?;
        let placement = CubeStagedPlacement::new(
            hw,
            &read,
            &settings.microkernel,
            settings.cube_order,
            fill,
            CubeStagedStore::Tma,
            picked,
        )?;
        placement.check_tma_fill(hw)?;
        placement.prepare(hw)
    }
}

impl MatmulRoutine<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>
    for CubeStagedTmaStoredMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedTmaStoredMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedTmaStoredMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}
