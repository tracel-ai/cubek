use super::kernel::cube_staged_registers_matmul_kernel;
use super::widths::line_widths;
use crate::kernels::{
    MATMUL_GROUPED_ROWS_UNREAD, MatmulBinding, MatmulBlueprint, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
    CubeStagedRegistersMatmulResolved,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// `out = lhs · rhs` with every cube owning a box of the output, staging both operands of a step of
/// `K` in shared memory for its units, which contract them in their registers.
///
/// What [`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine) is to a device with a
/// matrix instruction, for one without: each value is read from global memory once a cube and
/// decoded once, where a unit of
/// [`UnitRegistersMatmulRoutine`](crate::kernels::UnitRegistersMatmulRoutine) reads its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulRoutineSettings {
    pub microkernel: CubeStagedRegistersMatmulMicrokernelSettings,
}

impl CubeStagedRegistersMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedRegistersMatmulMicrokernelSettings::DEFAULT,
    };
}

impl core::fmt::Display for CubeStagedRegistersMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-staged-registers-matmul {}", self.microkernel)
    }
}

/// What a cube of [`CubeStagedRegistersMatmulRoutine`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulRoutineWalk {
    pub walk: CubeStagedRegistersMatmulResolved,
    /// How a stage lays its cells out.
    pub storage: StageStorage,
}

pub type CubeStagedRegistersMatmulRoutineBlueprint =
    MatmulBlueprint<CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulRoutineWalk>;

impl CubeStagedRegistersMatmulRoutine {
    /// The settings worth trying against packed inputs, which it decodes as it fills its stages:
    /// those of a float product, whose stages then hold the same values.
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeStagedRegistersMatmulRoutineSettings> {
        Self::settings(hw)
    }
}

impl CubeStagedRegistersMatmulRoutine {
    /// `microkernel` placed over `problem`, one cube a box.
    ///
    /// # Errors
    ///
    /// What the device or the operands' buffers refuse of it.
    fn placed(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        view: &MatmulView,
        microkernel: CubeStagedRegistersMatmulMicrokernel,
    ) -> Result<(CubeStagedRegistersMatmulRoutineBlueprint, Grid), Decline> {
        let item = view.work_item();
        let partitioning = view.partitioning(
            microkernel.statement().tiling,
            &microkernel.box_dimensions(),
            CubeOrder::RowMajor,
            MatmulView::ONE_CUBE_A_BOX,
        );
        let resolution = microkernel.resolve(hw, &item, &partitioning.stage());
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: resolution.ring.bytes(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let widths = line_widths(hw, problem, &microkernel, &partitioning)?;
        let block_scales = MatmulOperands::all(BlockScales::Fields);
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            block_scales,
            &grid.launch.cube_count,
        )?;
        let blueprint = MatmulBlueprint {
            microkernel,
            partitioning,
            widths,
            block_scales,
            shared_memory: CubeStagedRegistersMatmulRoutineWalk {
                walk: resolution.walk,
                storage: resolution.storage,
            },
        };
        Ok((blueprint, grid))
    }
}

impl Routine for CubeStagedRegistersMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedRegistersMatmulMicrokernel;
    type Settings = CubeStagedRegistersMatmulRoutineSettings;
    type Blueprint = CubeStagedRegistersMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's boxes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedRegistersMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings { microkernel })
            .collect()
    }

    /// Nothing of its own: it only distributes the cubes, and its microkernel walks the whole of
    /// every cube's box.
    fn vectorize(
        microkernel: &CubeStagedRegistersMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedRegistersMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = MatmulView::new(problem, Self::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        blueprint.microkernel.estimate(
            &item,
            &blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
        let operand_bytes = problem.operand_bytes();
        if let Some(staging) = estimate.staging.as_mut() {
            staging
                .reads
                .iter_mut()
                .chain(&mut staging.writes)
                .zip([operand_bytes.lhs, operand_bytes.rhs, operand_bytes.out])
                .for_each(|(stream, bytes)| stream.operand_bytes = Some(bytes));
        }
    }

    /// The first way its microkernel can read the operands that their buffers admit, its packed
    /// inputs at their finest reads.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_single_role()?;
        problem.check_outer_scales()?;
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let stated = MatmulView::new(problem, Self::ROWS_KIND)?;
        let finest = stated.blocks().map(|blocks: MatmulBlocks| blocks.finest());
        let problem = &*problem.read_as(finest);
        let view = MatmulView::new(problem, Self::ROWS_KIND)?;
        let item = view.work_item();
        CubeStagedRegistersMatmulMicrokernel::admits(&item)?;
        let mut unserved = Decline::Unserved {
            why: CubeStagedRegistersMatmulMicrokernel::DECLINE,
        };
        for microkernel in
            CubeStagedRegistersMatmulMicrokernel::candidates(hw, &item, &settings.microkernel)
        {
            match Self::placed(hw, problem, &view, microkernel) {
                Ok(prepared) => return Ok(prepared),
                Err(decline) => unserved = decline,
            }
        }
        Err(unserved)
    }
}

impl MatmulRoutine<CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulRoutineWalk>
    for CubeStagedRegistersMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &CubeStagedRegistersMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: CubeStagedRegistersMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let [sum, _, _, out] = tensors.work_item().kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Its shared memory is the ring of the walk it is handed, laid out in the room
        // the grid's count was taken from.
        unsafe {
            cube_staged_registers_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                binding.launcher.partitioning_arg(),
                blueprint.shared_memory.walk,
                blueprint.shared_memory.storage,
                [sum, out],
            );
        }
    }
}
