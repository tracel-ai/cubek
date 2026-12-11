use super::kernel::plane_dequantize_kernel;
use crate::kernels::tensor::{PlainTensor, StoredTensor};
use crate::kernels::{
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MatmulBlueprint, MatmulDequantizeBinding, MatmulInputs,
    MatmulPartitioning, MatmulRoutineProblem, MatmulView, PlaneShuffleMatmulRoutineSettings,
    PlaneShufflePackedPlacement,
};
use crate::kernels::{MatmulRoutine, PlaneShuffleMatmulRoutine};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMicrokernel;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Why a problem the decode prepared has a packed `[k, n]` input: its placement
/// ([`PlaneShufflePackedPlacement::new`]) declines a float one.
const PACKED_INPUT_PLACED: &str = "a problem the decode prepared has a packed [k, n] input";

/// A packed input decoded into a float one, in dense rows of the dimension its words do not run
/// along: the first launch of a product that then runs the float routine. It places the plane
/// shuffle routine's microkernel over the packed input alone, as the `[k, n]` input of a product of
/// one row, so each unit holds whole reads of the words and whole words of the scales, and each
/// unit copies its reads into the float input as it decodes them. Unlike that routine, it walks
/// cubes: a copy is filled by every unit of its cube, so each cube copies its planes' box.
///
/// Which input of a product it decodes does not matter: it names a packed matrix's dimensions `K`
/// and `N`, and a packed `[m, k]` input is bound with its rows as `N`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneDequantizeMatmulRoutine;

pub type PlaneDequantizeMatmulRoutineBlueprint = MatmulBlueprint<PlaneShuffleMicrokernel>;

impl PlaneDequantizeMatmulRoutine {
    /// The settings every decode runs at on wide planes: the plane shuffle routine's lead. The
    /// decode is a copy, so nothing about it is worth racing.
    pub const SETTINGS: PlaneShuffleMatmulRoutineSettings =
        PlaneShuffleMatmulRoutineSettings::PACKED;

    /// The settings `hw` decodes a packed matrix at, derived from its committed plane width and
    /// cube limit: at least [`SETTINGS`](Self::SETTINGS)'s plane count and enough planes to reach
    /// 128 units per cube, capped at [`Hardware::full_cube_planes`], or
    /// [`SETTINGS`](Self::SETTINGS) where `hw` commits to no plane width.
    ///
    /// # Guarantees
    ///
    /// - Keeps [`SETTINGS`](Self::SETTINGS)'s microkernel and `planes_per_worker`, varying only
    ///   `planes`.
    /// - On a device with a committed plane width, `planes` never exceeds
    ///   [`Hardware::full_cube_planes`].
    /// - On a device without a committed plane width, returns [`SETTINGS`](Self::SETTINGS).
    pub fn for_hardware(hw: &Hardware) -> PlaneShuffleMatmulRoutineSettings {
        let Ok(plane_size) = hw.plane_size() else {
            return Self::SETTINGS;
        };
        let planes = Self::TARGET_CUBE_UNIT_COUNT
            .div_ceil(plane_size.max(1) as usize)
            .max(Self::SETTINGS.planes.get())
            .min(hw.full_cube_planes())
            .max(1);
        PlaneShuffleMatmulRoutineSettings {
            planes: NonZeroUsize::new(planes).expect("clamped plane count is at least 1"),
            ..Self::SETTINGS
        }
    }

    /// `packed`, a packed matrix over `K` and `N` in rows or in the tiles it is stored in, decoded
    /// into a float matrix of `element` on `client`'s device, prepared for `hw`: `[k, n]` in dense
    /// rows of the dimension its words do not run along. The first launch of every product that
    /// then runs a float routine on it.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED`] for an `element` the packed routines are not
    /// verified at, and why `hw` cannot place the decode. As [`MatmulDequantizeBinding::new`],
    /// and [`Decline::Broken`] where the device refuses the grid `prepare` admitted.
    pub fn launch_on(
        &self,
        hw: &Hardware,
        client: &Client,
        packed: StoredTensor,
        element: ElemType,
        settings: &PlaneShuffleMatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        if !MatmulInputs::FLOATS.contains(&element) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        let Some(packing) = packed.packing() else {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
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
        let (blueprint, grid) = PlaneDequantizeMatmulRoutine::prepare(hw, problem, settings)?;
        let lined = packing.operand.lined();
        // Rows of the dimension the words do not run along, a line of the dimension they do in
        // each.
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
            plane_dequantize_kernel::launch_unchecked::<Buffered>(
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
        // A `[n, k]` buffer read as the `[k, n]` matrix it holds, `k` its contiguous dimension.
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

    /// `problem`'s packed `[k, n]` input alone: the product of one row against it, which places
    /// it as any of its rows would.
    fn alone(problem: &MatmulRoutineProblem) -> MatmulRoutineProblem {
        MatmulRoutineProblem {
            stated_rows: 1,
            ..problem.clone()
        }
    }
}

impl Routine for PlaneDequantizeMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = PlaneShuffleMicrokernel;
    type Settings = PlaneShuffleMatmulRoutineSettings;
    type Blueprint = PlaneDequantizeMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// [`for_hardware`](Self::for_hardware) alone.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::for_hardware(hw)]
    }

    /// Nothing of its own: it walks cubes and planes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &PlaneShuffleMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads the words and scales of its columns once, and writes them decoded, a
    /// value of the decoded element each. Then its microkernel, for the work.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &PlaneDequantizeMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let packing = &problem.inputs.rhs.packing().expect(PACKED_INPUT_PLACED);
        let alone = Self::alone(problem);
        let item = MatmulView::new(&alone, PlaneShuffleMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        let columns = blueprint.partitioning.columns();
        let k = problem.k as u64;
        let read = packing.bytes(problem.k * columns as usize) as u64;
        let element = item.elements.get(MatmulOperand::Lhs).size() as u64;
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (columns * k) as f64,
            reads: vec![GlobalStream {
                bytes: read,
                run_bytes: (read / columns.max(1)) as usize,
            }],
            writes: vec![GlobalStream {
                bytes: columns * k * element,
                run_bytes: (k * element) as usize,
            }],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        });
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// The plane shuffle routine's placement of the packed `[k, n]` input alone
    /// (`PlaneShufflePackedPlacement`): the same microkernel and planes over the same space, one
    /// row, the planes in cubes.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_outer_scales()?;
        let alone = Self::alone(problem);
        let PlaneShufflePackedPlacement {
            microkernel,
            columns,
            planes,
        } = PlaneShufflePackedPlacement::new(hw, &alone, settings)?;
        let packing = &problem.inputs.rhs.packing().expect(PACKED_INPUT_PLACED);
        let partitioning = MatmulView::new(&alone, PlaneShuffleMatmulRoutine::ROWS_KIND)?
            .partitioning(
                microkernel.tiling().planes(&[(columns, planes)]),
                &[columns],
                CubeOrder::RowMajor,
                MatmulView::ONE_CUBE_A_BOX,
            );
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let blueprint = MatmulBlueprint::packed(packing, microkernel, partitioning);
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        Ok((blueprint, grid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn for_hardware_scales_planes_on_single_unit_planes() {
        let cpu = devices::cpu_12();
        let settings = PlaneDequantizeMatmulRoutine::for_hardware(&cpu);
        assert_eq!(settings.planes.get(), cpu.full_cube_planes());
        assert_eq!(
            settings.microkernel,
            PlaneDequantizeMatmulRoutine::SETTINGS.microkernel
        );
        assert_eq!(
            settings.planes_per_worker,
            PlaneDequantizeMatmulRoutine::SETTINGS.planes_per_worker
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
}
