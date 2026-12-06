use super::base::CubeStagedTmaBinding;
use super::base::{self, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement};
use super::block_scaled::{self, StagedShape};
use crate::kernels::{
    MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem,
    MatmulTensors, cube_order_name,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMicrokernel, CubeStagedMicrokernelSettings, CubeStagedStore,
    MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMicrokernelSettings;
use cubek_microkernel::matmul::{MatmulDestination, MatmulOperand, MatmulOperands, MatmulSink};
use cubek_std::Hardware;
use cubek_std::layout::stored::Packing;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

/// `out = lhs · rhs` with the TMA engine landing each stage
/// ([`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)), or planes set
/// aside issuing it ([`CubeStagedFillerMatmulRoutine`](crate::kernels::CubeStagedFillerMatmulRoutine)),
/// and the box stored by the TMA engine too: the planes drain it into shared memory laid dense,
/// and one bulk copy stores it, clipped at the output's edge, every row of the box leaving whole
/// ([`CubeStagedStore::Tma`]).
///
/// A sink reading whole boxes ([`MatmulSink::WholeBoxes`]) takes each drained box out of shared
/// memory instead of the engine.
///
/// Declined where its fill is, where a cube cannot hand its box whole
/// ([`CubeStagedBoxDecline`](cubek_microkernel::matmul::cube::CubeStagedBoxDecline)), and, into a
/// buffer, where a descriptor cannot store the box
/// ([`CubeStagedTmaStoreDecline`](cubek_microkernel::matmul::cube::CubeStagedTmaStoreDecline)): an
/// output whose rows are one element wide, among others.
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
    /// which a contraction of a few thousand finishes sooner with; and the first beside two
    /// filling planes, four stages in flight. None without a bulk tensor copy.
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
        listed.extend(block_scaled::block_scaled_settings::<Self>(
            hw,
            &[deep],
            settings(2),
        ));
        listed
    }

    /// The columns every box it lists on `hw` for inputs packed as `inputs` holds whole numbers
    /// of: the greatest common divisor of their columns, the settings
    /// [`block_scaled_settings`](Self::block_scaled_settings) lists where both inputs are packed,
    /// its own [`settings`](Routine::settings) otherwise. `None` where it lists none, as on a
    /// device with no bulk tensor copy.
    ///
    /// What a caller laying out a product's columns before any race chooses its column groups
    /// by: whichever listed setting the race elects, its box holds whole groups dividing this.
    ///
    /// # Guarantees
    ///
    /// Read from the Hardware Properties alone. No listed setting's `prepare` declines a sink
    /// reading whole boxes of `column_group` columns for the box's columns
    /// ([`CubeStagedBoxDecline::GroupCut`](cubek_microkernel::matmul::cube::CubeStagedBoxDecline::GroupCut))
    /// where `column_group` divides the answer.
    pub fn whole_box_columns(
        hw: &Hardware,
        inputs: &MatmulOperands<Option<Packing>>,
    ) -> Option<usize> {
        let listed = match inputs.lhs.is_some() && inputs.rhs.is_some() {
            true => Self.block_scaled_settings(hw),
            false => Self::settings(hw),
        };
        // A product every listed box divides, its boxes landing in a buffer, or handed whole.
        let extent = Self::PROBED_EXTENT;
        let buffered = MatmulRoutineProblem::packed(
            extent,
            extent,
            extent,
            ElemType::Float(FloatKind::F16),
            *inputs,
        );
        let whole = MatmulRoutineProblem {
            destination: MatmulDestination::Sink(MatmulSink::WholeBoxes { column_group: 1 }),
            ..buffered.clone()
        };
        listed
            .iter()
            .filter_map(|settings| {
                // The probed product states none of the buffers the engines read, so where its
                // own engine refuses it, its box is placed as the units fill it.
                Self::prepare(hw, &whole, settings)
                    .or_else(|_| {
                        base::prepare_filled(
                            hw,
                            &buffered,
                            &settings.microkernel,
                            settings.cube_order,
                            CubeStagedFill::BY_UNITS,
                        )
                    })
                    .ok()
            })
            .map(|(blueprint, _)| blueprint.partitioning.columns() as usize)
            .reduce(greatest_common_divisor)
    }

    /// The rows, columns and depth of the product [`whole_box_columns`](Self::whole_box_columns)
    /// places the listed boxes on: a power of two every box divides.
    const PROBED_EXTENT: usize = 8192;
}

/// The greatest common divisor of `a` and `b`.
fn greatest_common_divisor(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => greatest_common_divisor(b, a % b),
    }
}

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
