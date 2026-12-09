use super::base::CubeStagedTmaBinding;
use super::base::{
    self, CubeStagedBoxTaker, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement,
};
use super::block_scaled::{self, StagedShape};
use crate::kernels::{
    MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRegionBinding, MatmulRegionOutput,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, cube_order_name,
};
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMicrokernel, CubeStagedMicrokernelSettings, CubeStagedStore,
    MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedTmaStoredMatmulRoutineSettings {
    pub microkernel: CubeStagedMicrokernelSettings,
    /// Planes set aside to fill the stages, beside the ones that contract: none, or as many as
    /// [`CubeStagedFillerMatmulRoutine`](crate::kernels::CubeStagedFillerMatmulRoutine) sets
    /// aside.
    pub filling_planes: usize,
    pub cube_order: CubeOrder,
}

impl CubeStagedTmaStoredMatmulRoutine {
    /// The settings a block-scaled product read as stored races on `hw`
    /// (`block_scaled`): for a prompt's rows, four by four steps on two by
    /// four planes, and two by four on four by two or two by four planes, three stages in flight,
    /// which a contraction of a few thousand finishes sooner with; the first beside two filling
    /// planes, four stages in flight; and the `256 × 128` boxes beside one or two filling planes,
    /// three stages in flight. None without a bulk tensor copy.
    pub fn block_scaled_settings(
        &self,
        hw: &Hardware,
    ) -> Vec<CubeStagedTmaStoredMatmulRoutineSettings> {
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
        let settings = |filling_planes| {
            move |microkernel| CubeStagedTmaStoredMatmulRoutineSettings {
                microkernel,
                filling_planes,
                cube_order: CubeOrder::RowMajor,
            }
        };
        let mut listed = block_scaled::block_scaled_settings::<Self>(hw, &shapes, settings(0));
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
        // The `256 × 128` boxes over three stages beside filling planes: twice the rows per cube
        // cuts the weight reads in half at large batch sizes while keeping the three-stage ring
        // and TMA store box within 99 KiB of shared memory.
        let tall_4x2 = shape((4, 8, 1), (4, 2));
        let tall_2x4 = shape((8, 4, 1), (2, 4));
        listed.extend(block_scaled::block_scaled_settings::<Self>(
            hw,
            &[deep, tall_4x2, tall_2x4],
            settings(2),
        ));
        listed.extend(block_scaled::block_scaled_settings::<Self>(
            hw,
            &[tall_4x2],
            settings(1),
        ));
        listed
    }

    /// As [`prepare`](Routine::prepare), each cube's box taken out of shared memory by the
    /// destination the kernel is launched through rather than stored by the TMA engine: the
    /// placement, the fill and the box are checked, and none of what only a descriptor storing the
    /// box asks.
    ///
    /// # Assumptions
    ///
    /// `problem` states its weight's roles ([`MatmulRoutineProblem::roles`]), its rhs read as
    /// stored.
    ///
    /// # Guarantees
    ///
    /// The blueprint's cube Region holds every role whole and each plane holds one. Its walk drains
    /// the whole box into shared memory, laid over the rows, the roles and a role's columns in
    /// that order, once per cube. Every other decision is the one [`prepare`](Routine::prepare)
    /// makes.
    ///
    /// # Errors
    ///
    /// Unsupported where the fill declines, the TMA engine among it on a device with no bulk
    /// tensor copy, where the box does not drain whole
    /// ([`CubeStagedBoxDecline`](cubek_microkernel::matmul::cube::CubeStagedBoxDecline)), and where
    /// one box does not land every role of the cube's columns
    /// ([`CubeStagedTmaDecline::RolesApart`](cubek_microkernel::matmul::cube::CubeStagedTmaDecline::RolesApart)).
    pub fn prepare_for_region(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &CubeStagedTmaStoredMatmulRoutineSettings,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
        CopyEngine::Tma.runs_on(&hw.properties)?;
        let fill = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: settings.filling_planes,
        };
        let store = CubeStagedStore::Tma;
        let (read, picked) =
            CubeStagedPlacement::planned(hw, problem, &settings.microkernel, fill, store)?;
        let placement = CubeStagedPlacement::taken_by(
            hw,
            &read,
            &settings.microkernel,
            settings.cube_order,
            fill,
            store,
            picked,
            CubeStagedBoxTaker::Destination,
        )?;
        placement.check_tma_fill(hw)?;
        placement.prepare(hw)
    }

    /// The one launch of a product whose cubes hand each Region of it, drained whole into shared
    /// memory, to the destination `O`: its inputs bound through the descriptors the TMA engine
    /// fills the stages from, and the destination built by `sink` from what the launch binds
    /// for it ([`MatmulRegionBinding`]).
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` come from [`prepare_for_region`](Self::prepare_for_region) on
    /// `tensors`' problem.
    ///
    /// # Guarantees
    ///
    /// It launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`], before anything launches, where the blueprint was not prepared for the
    /// tensors' roles or does not fill its stages by the TMA engine, and where a descriptor finds
    /// false what the preparation claimed.
    pub fn dispatch_into_region<O: DestinationLaunch>(
        &self,
        tensors: &MatmulTensors<MatmulRegionOutput>,
        blueprint: CubeStagedMatmulRoutineBlueprint,
        grid: Grid,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        let roles = tensors.out().roles.count();
        if blueprint.partitioning.cube_space().roles() != roles {
            return Err(MATMUL_REGION_PREPARED_FOR_OTHER_ROLES);
        }
        let (launcher, region) = tensors.bind_region(&blueprint, &grid)?;
        let Some((lhs, rhs)) = base::bind_tma_inputs(tensors, &launcher, &blueprint)? else {
            return Err(MATMUL_REGION_FILLED_BY_UNITS);
        };
        let binding = MatmulBinding {
            launcher,
            lhs,
            rhs,
            out: sink(region),
        };
        base::launch_through::<O, _>(tensors, binding, blueprint, grid);
        Ok(())
    }
}

/// What should hold of the blueprint of a launch handing whole Regions to a destination, and it
/// is [`Broken`](Decline::Broken) without: its cubes hold the tensors' roles.
const MATMUL_REGION_PREPARED_FOR_OTHER_ROLES: Decline = Decline::Broken {
    condition: "a launch of whole Regions was prepared for the tensors' roles",
    cause: None,
};

/// What should hold of the blueprint of a launch handing whole Regions to a destination, and it
/// is [`Broken`](Decline::Broken) without: the TMA engine fills its stages.
const MATMUL_REGION_FILLED_BY_UNITS: Decline = Decline::Broken {
    condition: "a launch of whole Regions fills its stages by the TMA engine",
    cause: None,
};

impl core::fmt::Display for CubeStagedTmaStoredMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-tma-stored-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            cube_order_name(self.cube_order)
        )
    }
}

impl Routine for CubeStagedTmaStoredMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMicrokernel;
    type Settings = CubeStagedTmaStoredMatmulRoutineSettings;
    type Blueprint = CubeStagedMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// From the same race as [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)'s:
    /// the `64 × 128` box four steps deep beside a filling plane, whose stored box costs no cube a
    /// core where the stages already hold one alone; and the `64 × 64` box beside a filling plane,
    /// which a projection with few columns needs to fill the device at all: a 512-row chunk of
    /// Qwen3-0.6B's output projection is 128 of the `64 × 128` boxes for 188 cores, and on the
    /// `64 × 64` it takes 16.4 µs against 22.5, what cuBLAS takes. Both fit their ring and box in
    /// 99 KB. None without a bulk tensor copy.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMicrokernelSettings::boxed(
                PlaneFragmentMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        [((2, 8, 4), (2, 2)), ((2, 4, 4), (2, 2))]
            .map(|(grid, planes)| Self::Settings {
                microkernel: boxed(grid, planes).pipelined(Pipelining::TRIPLE),
                filling_planes: 1,
                cube_order: CubeOrder::RowMajor,
            })
            .into()
    }

    fn vectorize(
        microkernel: &CubeStagedMicrokernel,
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

impl MatmulRoutine<CubeStagedMicrokernel, StageStorage> for CubeStagedTmaStoredMatmulRoutine {
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}
