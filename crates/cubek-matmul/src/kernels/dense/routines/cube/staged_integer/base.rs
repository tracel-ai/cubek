use super::kernel::cube_staged_integer_matmul_kernel;
use super::widths::line_widths;
use crate::kernels::{
    MATMUL_GROUPED_ROWS_UNREAD, MatmulBinding, MatmulBlueprint, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulMicrokernelSettings,
    CubeStagedIntegerMatmulResolved,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// What the routine declines whose inputs are under scales it cannot take out of the sum.
pub const MATMUL_SLAB_ROW_SCALES_UNFACTORED: Decline = Decline::Unserved {
    why: "a cube staging codes under their block scales takes every coarser scale out of the sum, \
          which a stack whose slabs each scale rows of their own does not leave",
};

/// `out = lhs · rhs` of two inputs packed in 8-bit integers, every cube owning a box of the output,
/// staging the codes of both over a step of `K` in shared memory for its units, which multiply them
/// four at a time with the packed integer dot product.
///
/// What [`CubeStagedRegistersMatmulRoutine`](crate::kernels::CubeStagedRegistersMatmulRoutine) is to
/// a product of floats: beside it, it decodes nothing, so it computes past the rate a device sums
/// products of floats at. It reads both inputs as their caller stored them, and quantizes neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedIntegerMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerMatmulRoutineSettings {
    pub microkernel: CubeStagedIntegerMatmulMicrokernelSettings,
}

impl CubeStagedIntegerMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedIntegerMatmulMicrokernelSettings::DEFAULT,
    };
}

impl core::fmt::Display for CubeStagedIntegerMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-staged-integer-matmul {}", self.microkernel)
    }
}

/// What a cube of [`CubeStagedIntegerMatmulRoutine`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedIntegerMatmulRoutineWalk {
    pub walk: CubeStagedIntegerMatmulResolved,
    /// How a stage lays its codes out.
    pub storage: StageStorage,
}

pub type CubeStagedIntegerMatmulRoutineBlueprint =
    MatmulBlueprint<CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulRoutineWalk>;

impl CubeStagedIntegerMatmulRoutine {
    /// The settings worth trying against packed inputs: every one, since it serves no other.
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeStagedIntegerMatmulRoutineSettings> {
        Self::settings(hw)
    }
}

impl CubeStagedIntegerMatmulRoutine {
    /// `microkernel` placed over `problem`, read as it states, one cube a box.
    ///
    /// # Errors
    ///
    /// What the device refuses of it.
    fn placed(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel: CubeStagedIntegerMatmulMicrokernel,
    ) -> Result<(CubeStagedIntegerMatmulRoutineBlueprint, Grid), Decline> {
        let statement = microkernel.statement();
        let problem = &*problem.read_as(statement.planned_space);
        let view = MatmulView::new(problem, Self::ROWS_KIND)?;
        let partitioning = view.partitioning(
            statement.tiling,
            &microkernel.box_dimensions(),
            CubeOrder::RowMajor,
            MatmulView::ONE_CUBE_A_BOX,
        );
        let resolution = microkernel.resolve(hw, &view.work_item(), &partitioning.stage());
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: resolution.ring.bytes(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let widths = line_widths(hw, problem, &microkernel, &partitioning);
        let blueprint = MatmulBlueprint {
            microkernel,
            partitioning,
            widths,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            shared_memory: CubeStagedIntegerMatmulRoutineWalk {
                walk: resolution.walk,
                storage: resolution.storage,
            },
        };
        Ok((blueprint, grid))
    }
}

impl Routine for CubeStagedIntegerMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedIntegerMatmulMicrokernel;
    type Settings = CubeStagedIntegerMatmulRoutineSettings;
    type Blueprint = CubeStagedIntegerMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's boxes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedIntegerMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings { microkernel })
            .collect()
    }

    /// Nothing of its own: it only distributes the cubes, and its microkernel walks the whole of
    /// every cube's box.
    fn vectorize(
        microkernel: &CubeStagedIntegerMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedIntegerMatmulRoutineBlueprint,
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

    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_single_role()?;
        if problem.has_slab_row_scales() {
            return Err(MATMUL_SLAB_ROW_SCALES_UNFACTORED);
        }
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let item = MatmulView::new(problem, Self::ROWS_KIND)?.work_item();
        let microkernel =
            CubeStagedIntegerMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        Self::placed(hw, problem, microkernel)
    }
}

impl MatmulRoutine<CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulRoutineWalk>
    for CubeStagedIntegerMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &CubeStagedIntegerMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: CubeStagedIntegerMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let [sum, _, _, out] = tensors.work_item().kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Its shared memory is the ring of the walk it is handed, laid out in the room
        // the grid's count was taken from.
        unsafe {
            cube_staged_integer_matmul_kernel::launch_unchecked::<O>(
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
