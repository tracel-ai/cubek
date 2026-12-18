use super::kernel::plane_dequantize_matmul_kernel;
use crate::kernels::tensor::{PlainTensor, StoredTensor};
use crate::kernels::{
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_STREAMED_INPUT_FLOAT, MatmulBlueprint,
    MatmulDequantizeBinding, MatmulInputs, MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem,
    MatmulView, PlaneShuffleMatmulRoutine, PlaneShufflePackedPlacement,
};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Why a problem the decode prepared has a packed `[k, n]` input.
const PACKED_INPUT_PLACED: &str = "a problem the decode prepared has a packed [k, n] input";

/// A packed input decoded into a float one, in dense rows of the dimension its words do not run
/// along: the first launch of a product that then runs a float routine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneDequantizeMatmulRoutine;

/// Settings for [`PlaneDequantizeMatmulRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDequantizeMatmulRoutineSettings {
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes one cube holds, side by side along `n`.
    pub planes: NonZeroUsize,
}

impl PlaneDequantizeMatmulRoutineSettings {
    /// Default decode settings: one step a unit, four planes a cube.
    pub const DEFAULT: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
        planes: NonZeroUsize::new(4).unwrap(),
    };
}

impl Default for PlaneDequantizeMatmulRoutineSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl core::fmt::Display for PlaneDequantizeMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-dequantize-matmul {} planes={}",
            self.microkernel, self.planes
        )
    }
}

/// Prepared launch blueprint for [`PlaneDequantizeMatmulRoutine`].
pub type PlaneDequantizeMatmulRoutineBlueprint = MatmulBlueprint<PlaneShuffleMatmulMicrokernel>;

impl PlaneDequantizeMatmulRoutine {
    /// Default settings for decoding a packed matrix.
    pub const SETTINGS: PlaneDequantizeMatmulRoutineSettings =
        PlaneDequantizeMatmulRoutineSettings::DEFAULT;

    /// The settings `hw` decodes a packed matrix at, derived from its committed plane width and
    /// cube limit: at least [`SETTINGS`](Self::SETTINGS)'s plane count and enough planes to reach
    /// 128 units per cube, capped at [`Hardware::full_cube_planes`], or
    /// [`SETTINGS`](Self::SETTINGS) where `hw` commits to no plane width.
    ///
    /// # Guarantees
    ///
    /// - Keeps [`SETTINGS`](Self::SETTINGS)'s microkernel, varying only `planes`.
    /// - On a device with a committed plane width, `planes` never exceeds
    ///   [`Hardware::full_cube_planes`].
    /// - On a device without a committed plane width, returns [`SETTINGS`](Self::SETTINGS).
    pub fn for_hardware(hw: &Hardware) -> PlaneDequantizeMatmulRoutineSettings {
        let Ok(plane_size) = hw.plane_size() else {
            return Self::SETTINGS;
        };
        let planes = Self::TARGET_CUBE_UNIT_COUNT
            .div_ceil(plane_size.max(1) as usize)
            .max(Self::SETTINGS.planes.get())
            .min(hw.full_cube_planes())
            .max(1);
        PlaneDequantizeMatmulRoutineSettings {
            planes: NonZeroUsize::new(planes).expect("clamped plane count is at least 1"),
            ..Self::SETTINGS
        }
    }

    /// `problem`'s packed `[k, n]` input alone: an unbatched product of one row against it.
    fn alone(problem: &MatmulRoutineProblem) -> MatmulRoutineProblem {
        MatmulRoutineProblem {
            batches: Vec::new(),
            batches_held: MatmulOperands::all(1),
            stated_rows: 1,
            ..problem.clone()
        }
    }

    /// `packed`, a packed matrix over `K` and `N` in rows or in tile order, decoded into a float
    /// matrix of `element` on `client`'s device, prepared for `hw`.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED`] for an unverified `element`,
    /// [`MATMUL_STREAMED_INPUT_FLOAT`] when `packed` is not packed, why `hw` cannot place the
    /// decode, and [`Decline::Broken`] on binding/grid refusal.
    pub fn launch_on(
        hw: &Hardware,
        client: &Client,
        packed: StoredTensor,
        element: ElemType,
        settings: &PlaneDequantizeMatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&element) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        let Some(packing) = packed.packing() else {
            return Err(MATMUL_STREAMED_INPUT_FLOAT);
        };
        let problem = &MatmulRoutineProblem::packed(
            1,
            packed.matrix_extent(N),
            packed.matrix_extent(K),
            element,
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        );
        let (blueprint, grid) = Self::prepare(hw, problem, settings)?;
        let lined = packing.operand.lined();
        let rows = match lined == K {
            true => [problem.n, problem.k],
            false => [problem.k, problem.n],
        };
        let launcher = grid.launcher(client, || {
            (
                blueprint.partitioning.kernel(),
                blueprint.partitioning.as_tile().space().clone(),
            )
        })?;
        let (mut into, into_plain) = PlainTensor::empty(client, rows.to_vec().into(), element);
        let MatmulDequantizeBinding {
            launcher,
            packed,
            out,
        } = MatmulDequantizeBinding::new(&packed, &into_plain, launcher, blueprint.widths.rhs)?;
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles; it holds no shared memory.
        unsafe {
            plane_dequantize_matmul_kernel::launch_unchecked::<Buffered>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                out.bound_width(),
                packed,
                Buffered::arg((out, Write::Replace)),
                launcher.partitioning_arg(),
                element,
            );
        }
        if lined == K {
            into.metadata = Box::new(Metadata::new(
                vec![problem.k, problem.n],
                vec![1, into.strides()[0]],
            ));
        }
        Ok(into)
    }
}

impl PlaneDequantizeMatmulRoutine {
    /// Target active units per cube when sizing planes for a committed plane width.
    const TARGET_CUBE_UNIT_COUNT: usize = 128;
}

impl Routine for PlaneDequantizeMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = PlaneShuffleMatmulMicrokernel;
    type Settings = PlaneDequantizeMatmulRoutineSettings;
    type Blueprint = PlaneDequantizeMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// [`for_hardware`](Self::for_hardware) alone.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::for_hardware(hw)]
    }

    fn vectorize(
        microkernel: &PlaneShuffleMatmulMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads the words and scales of its columns once, and writes them decoded in the
    /// output float element (a pure decode copy, with no matmul FMA work).
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &PlaneDequantizeMatmulRoutineBlueprint,
        _grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let packing = &problem.inputs.rhs.packing().expect(PACKED_INPUT_PLACED);
        let columns = blueprint.partitioning.columns();
        let k = problem.k as u64;
        let read = packing.bytes(problem.k * columns as usize) as u64;
        let total_read = packing.bytes(problem.k * problem.n) as u64;
        let out_element = problem.elements.out.size() as u64;
        let total_write = (problem.k * problem.n) as u64 * out_element;
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (columns * k) as f64,
            reads: vec![GlobalStream {
                bytes: read,
                run_bytes: (read / columns.max(1)) as usize,
                operand_bytes: Some(total_read),
            }],
            writes: vec![GlobalStream {
                bytes: columns * k * out_element,
                run_bytes: (k * out_element) as usize,
                operand_bytes: Some(total_write),
            }],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        });
    }

    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_outer_scales()?;
        problem.check_unindexed()?;
        problem.check_single_role()?;
        if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&problem.elements.out) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        let alone = Self::alone(problem);
        let item = MatmulView::new(&alone, PlaneShuffleMatmulRoutine::ROWS_KIND)?.work_item();
        let planning = PlaneShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        let read = alone.read_as(planning.statement().planned_space);
        let problem: &MatmulRoutineProblem = &read;
        let PlaneShufflePackedPlacement {
            microkernel,
            columns,
            planes,
        } = PlaneShufflePackedPlacement::new(hw, problem, &settings.microkernel, settings.planes)?;
        let packing = &problem.inputs.rhs.packing().expect(PACKED_INPUT_PLACED);
        let partitioning = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)?
            .partitioning(
                microkernel.statement().tiling.planes(&[(columns, planes)]),
                &[columns],
                CubeOrder::RowMajor,
                MatmulView::ONE_CUBE_A_BOX,
            );
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let blueprint = MatmulBlueprint::packed(hw, problem, packing, microkernel, partitioning);
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        blueprint.partitioning.check_storage_tiles(
            problem,
            None,
            blueprint.widths,
            blueprint.block_scales,
            &grid.launch.cube_count,
        )?;
        Ok((blueprint, grid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{FloatKind, IntKind};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::nvfp4_scheme;

    #[test]
    fn for_hardware_scales_planes_on_single_unit_planes() {
        let cpu = devices::cpu_12();
        let settings = PlaneDequantizeMatmulRoutine::for_hardware(&cpu);
        assert_eq!(settings.planes.get(), cpu.full_cube_planes());
        assert_eq!(
            settings.microkernel,
            PlaneDequantizeMatmulRoutine::SETTINGS.microkernel
        );
    }

    #[test]
    fn for_hardware_keeps_default_planes_on_wide_planes() {
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
        ] {
            assert_eq!(
                PlaneDequantizeMatmulRoutine::for_hardware(&hw),
                PlaneDequantizeMatmulRoutine::SETTINGS,
                "{hw:?}"
            );
        }
    }

    #[test]
    fn for_hardware_keeps_default_planes_without_committed_plane_size() {
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(
                PlaneDequantizeMatmulRoutine::for_hardware(&hw),
                PlaneDequantizeMatmulRoutine::SETTINGS,
                "{hw:?}"
            );
        }
    }

    #[test]
    fn for_hardware_caps_planes_when_cube_limit_is_below_default() {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).max_units_per_cube = 2;
        assert_eq!(
            PlaneDequantizeMatmulRoutine::for_hardware(&hw).planes.get(),
            2
        );
    }

    fn packed_problem(out_elem: ElemType) -> MatmulRoutineProblem {
        let scheme = nvfp4_scheme();
        let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks K");
        MatmulRoutineProblem::packed(
            4,
            128,
            256,
            out_elem,
            MatmulOperands {
                rhs: Some(Packing { operand, scheme }),
                ..MatmulOperands::all(None)
            },
        )
    }

    #[test]
    fn prepares_on_plane_device_and_declines_without_planes() {
        let problem = packed_problem(ElemType::Float(FloatKind::F16));
        assert!(
            PlaneDequantizeMatmulRoutine::prepare(
                &devices::h100(),
                &problem,
                &PlaneDequantizeMatmulRoutineSettings::DEFAULT
            )
            .is_ok()
        );
        assert!(
            PlaneDequantizeMatmulRoutine::prepare(
                &devices::wgpu_no_subgroups(),
                &problem,
                &PlaneDequantizeMatmulRoutineSettings::DEFAULT
            )
            .is_err()
        );
    }

    #[test]
    fn declines_non_float_output_element() {
        let problem = packed_problem(ElemType::Int(IntKind::I32));
        let err = PlaneDequantizeMatmulRoutine::prepare(
            &devices::h100(),
            &problem,
            &PlaneDequantizeMatmulRoutineSettings::DEFAULT,
        )
        .unwrap_err();
        assert_eq!(err, MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
    }

    #[test]
    fn estimate_uses_output_element_size_and_copy_operations() {
        let problem = packed_problem(ElemType::Float(FloatKind::F16));
        let (bp, grid) = PlaneDequantizeMatmulRoutine::prepare(
            &devices::h100(),
            &problem,
            &PlaneDequantizeMatmulRoutineSettings::DEFAULT,
        )
        .expect("prepares on h100");
        let mut est = KernelEstimate::from(&grid);
        PlaneDequantizeMatmulRoutine::estimate(&problem, &bp, &grid, &mut est);
        let staging = est.staging.expect("staging populated");
        let cols = bp.partitioning.columns();
        assert_eq!(staging.writes[0].bytes, cols * 256 * 2);
        assert_eq!(staging.operations, (cols * 256) as f64);
    }
}
