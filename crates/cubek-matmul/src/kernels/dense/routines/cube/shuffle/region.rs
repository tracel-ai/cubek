use super::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineBlueprint, CubeShuffleMatmulRoutineSettings,
};
use crate::kernels::{
    CubeStagedRegionMatmulRoutine, MatmulBlueprint, MatmulPartitioning, MatmulRegionBinding,
    MatmulRegionOutput, MatmulRegionSpec, MatmulRoutine, MatmulRoutineProblem, MatmulTensors,
    MatmulView,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tune::Work;
use cubek_compose::{KernelOperandsLaunch, cube_composition_kernel};
use cubek_microkernel::matmul::cube::{
    CubeMeet, CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{
    CubeResources, EstimatedProblem, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served,
};
use std::borrow::Cow;

/// Problem accepted by [`CubeShuffleRegionMatmulRoutine`]: the underlying matmul problem together
/// with the region consumer's output alignment and extra shared-memory requirements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeShuffleRegionProblem {
    pub product: MatmulRoutineProblem,
    pub spec: MatmulRegionSpec,
}

impl EstimatedProblem for CubeShuffleRegionProblem {
    fn demand(&self) -> Work {
        self.product.demand()
    }
}

/// `out = lhs · rhs` over a packed rhs whose planes split `K`, handing each cube's drained
/// shared-memory region whole to a caller-supplied [`DestinationLaunch`] (such as fused gated
/// SwiGLU).
///
/// For paired column roles, cubes meeting in slots share one `K`-walk and one LHS pass across both
/// roles before draining each role sequentially through one reused shared-memory slot accumulator;
/// atomic-meet or higher-role launches compute each role in turn, handing the whole shared-memory
/// box to the destination consumer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeShuffleRegionMatmulRoutine;

/// Blueprint of [`CubeShuffleRegionMatmulRoutine`].
pub type CubeShuffleRegionMatmulRoutineBlueprint = CubeShuffleMatmulRoutineBlueprint;

/// Settings of [`CubeShuffleRegionMatmulRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleRegionMatmulRoutineSettings {
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Cubes a compute unit the launch is capped at, each cube walking a run of boxes of columns
    /// ([`MatmulView::persistent_partitioning`]); one cube a box where `None`.
    pub cubes_per_worker: Option<NonZeroUsize>,
}

impl From<CubeShuffleMatmulRoutineSettings> for CubeShuffleRegionMatmulRoutineSettings {
    fn from(settings: CubeShuffleMatmulRoutineSettings) -> Self {
        Self {
            microkernel: settings.microkernel,
            cubes_per_worker: settings.cubes_per_worker,
        }
    }
}

impl core::fmt::Display for CubeShuffleRegionMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-shuffle-region-matmul {}", self.microkernel)?;
        match self.cubes_per_worker {
            Some(per) => write!(f, " cubes_per_worker={per}"),
            None => Ok(()),
        }
    }
}

impl CubeShuffleRegionMatmulRoutine {
    /// Declined when a region-handoff cube shuffle is handed a float rhs.
    pub const PACKED_RHS_ONLY: Decline = Decline::InputUnserved {
        why: "a cube shuffle region launch reads a packed rhs only",
    };

    /// Launches a prepared region-handoff cube-shuffle matmul, passing the bound region to `sink`
    /// to construct the destination operand `O`.
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` come from [`prepare`](Routine::prepare) on `tensors`' problem.
    ///
    /// # Guarantees
    ///
    /// Launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] before launching if `blueprint` was prepared for different column roles
    /// or fails operand binding.
    pub fn dispatch<O: DestinationLaunch>(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        blueprint: CubeShuffleRegionMatmulRoutineBlueprint,
        grid: Grid,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        let roles = tensors.out().roles.count();
        if blueprint.partitioning.cube_space().roles() != roles {
            return Err(MATMUL_REGION_PREPARED_FOR_OTHER_ROLES);
        }
        let (launcher, region) = tensors.bind_region(&blueprint, &grid)?;
        let out = sink(region);
        let binding = tensors
            .bind_packed_inputs(launcher, &blueprint, out)?
            .with_streaming_rhs(true);
        let microkernel = blueprint.microkernel;
        let item = tensors.work_item();
        let elements = item.kernel_elements();
        let composed =
            blueprint.to_composition_blueprint(&item, microkernel.resolved_for_roles(roles));
        let operands = KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs);
        // SAFETY: every operand is bound through the launcher, which masks overhanging reads and
        // writes, and the kernel indexes no buffer outside its tiles; shared memory is sized for
        // the accumulator, the multi-role staging box, and any consumer scratch bytes.
        unsafe {
            cube_composition_kernel::launch_unchecked::<O, cubecl::tile::launch::StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                operands,
                cubecl::prelude::ComptimeOptionArgs::None,
                O::arg(binding.out),
                cubecl::prelude::ComptimeOptionArgs::None,
                cubecl::prelude::ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                elements,
            );
        }
        Ok(())
    }
}

/// What should hold of the blueprint of a launch handing whole Regions to a destination, and it
/// is [`Broken`](Decline::Broken) without: its cubes hold the tensors' roles.
const MATMUL_REGION_PREPARED_FOR_OTHER_ROLES: Decline = Decline::Broken {
    condition: "a launch of whole Regions was prepared for the tensors' roles",
    cause: None,
};

/// Places a cube-shuffle region microkernel over `view`, either uncapped (one cube per box) or
/// capped at `cubes_per_worker` cubes per worker.
fn place_partitioning(
    view: &MatmulView<'_>,
    product: &MatmulRoutineProblem,
    microkernel: &CubeShuffleMatmulMicrokernel,
    roles: usize,
    cubes_per_worker: Option<NonZeroUsize>,
    workers: Option<u32>,
) -> Result<MatmulPartitioning, Decline> {
    let columns = microkernel.column_dimension();
    let (pair, single) = (
        microkernel.row_dimension().map(|rows| [columns, rows]),
        [columns],
    );
    let cube_dimensions = pair.as_ref().map_or(&single[..], |pair| &pair[..]);
    let tiling = microkernel.statement_for_roles(roles).tiling;
    match (
        cubes_per_worker,
        workers.and_then(|w| NonZeroUsize::new(w as usize)),
    ) {
        (Some(_), _) if !view.distributed_batch_dimensions().is_empty() => {
            Err(CubeShuffleMatmulRoutine::CAPPED_BATCHED)
        }
        (Some(_), None) => Err(CubeShuffleMatmulRoutine::PERSISTENT_UNSIZED),
        (Some(per), Some(workers)) => {
            let boxes = product.n.div_ceil(microkernel.box_columns()).max(1);
            let cubes = per.get().saturating_mul(workers.get()).min(boxes);
            Ok(view.persistent_partitioning(
                tiling,
                cube_dimensions,
                NonZeroUsize::new(cubes).expect("at least one box"),
            ))
        }
        (None, _) => Ok(view.partitioning(
            tiling,
            cube_dimensions,
            CubeOrder::RowMajor,
            MatmulView::ONE_CUBE_A_BOX,
        )),
    }
}

impl Routine for CubeShuffleRegionMatmulRoutine {
    type Problem = CubeShuffleRegionProblem;
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Settings = CubeShuffleRegionMatmulRoutineSettings;
    type Blueprint = CubeShuffleRegionMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Packed settings of [`CubeShuffleMatmulRoutine`] on devices that commit to a plane width;
    /// empty otherwise.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if hw.plane_size().is_err() {
            return Vec::new();
        }
        CubeShuffleMatmulRoutine::region_packed_settings(hw)
            .into_iter()
            .map(Self::Settings::from)
            .collect()
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &Self::Problem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = Self::settings(hw);
        first_served(
            settings
                .iter()
                .map(|setting| Self::prepare(hw, problem, setting)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    fn vectorize(
        microkernel: &CubeShuffleMatmulMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Delegates to [`CubeShuffleMatmulRoutine`]'s packed estimate and scales per-role compute,
    /// drains, and RHS reads for multi-role launches, keeping LHS reads and stages single-pass
    /// when two paired roles meet in slots.
    fn estimate(
        problem: &CubeShuffleRegionProblem,
        blueprint: &CubeShuffleRegionMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let Some(packing) = problem.product.inputs.rhs.packing() else {
            return;
        };
        CubeShuffleMatmulRoutine::packed_estimate(
            &problem.product,
            &packing,
            blueprint,
            grid,
            estimate,
        );
        let roles = problem.product.roles.count();
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        if roles <= 1 {
            return;
        }
        let fused_lhs = roles == 2 && blueprint.microkernel.meet() == CubeMeet::InSlots;
        let roles = roles as u64;
        let pass_scale = match fused_lhs {
            true => 1,
            false => roles,
        };
        staging.operations *= roles as f64;
        staging.stages *= pass_scale;
        staging.drain_atomics *= roles;
        if let [lhs, rhs] = staging.reads.as_mut_slice() {
            lhs.bytes *= pass_scale;
            rhs.bytes *= roles;
            rhs.operand_bytes = rhs.operand_bytes.map(|total| total.saturating_mul(roles));
        }
    }

    fn prepare(
        hw: &Hardware,
        problem: &CubeShuffleRegionProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let product = &problem.product;
        product.check_unindexed()?;
        product.check_outer_scales()?;
        let Some(packing) = product.inputs.rhs.packing() else {
            return Err(Self::PACKED_RHS_ONLY);
        };
        CubeStagedRegionMatmulRoutine::check_non_tma_roles(
            product.roles,
            packing.operand.tile_order(),
            product.stored_tiles.rhs,
            product.inputs.rhs.outer_spread,
        )?;
        let stated = MatmulView::new(product, CubeShuffleMatmulRoutine::ROWS_KIND)?.work_item();
        let planning = CubeShuffleMatmulMicrokernel::best(hw, &stated, &settings.microkernel)?;
        let read = product.read_as(planning.statement().planned_space);
        let product: &MatmulRoutineProblem = &read;
        let packing = &product.inputs.rhs.packing().unwrap_or(packing);
        let view = MatmulView::new(product, CubeShuffleMatmulRoutine::ROWS_KIND)?;
        view.check_reads(hw)?;
        let item = view.work_item();
        let microkernel = match read {
            Cow::Borrowed(_) => planning,
            Cow::Owned(_) => CubeShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?,
        };
        let microkernel = match settings.cubes_per_worker {
            Some(_) => microkernel.with_meet(CubeMeet::InSlots),
            None => microkernel,
        };
        let roles = product.roles.count();
        let partitioning = place_partitioning(
            &view,
            product,
            &microkernel,
            roles,
            settings.cubes_per_worker,
            hw.workers(),
        )?;
        let mut blueprint =
            MatmulBlueprint::packed(hw, product, packing, microkernel, partitioning);
        blueprint.widths.out = CubeStagedRegionMatmulRoutine::region_output_width(
            hw,
            product,
            problem.spec,
            blueprint.partitioning.columns() as usize,
        );
        let base_shared = match roles {
            1 => blueprint.microkernel.shared_memory_for_output(
                hw,
                &item,
                blueprint.partitioning.cells(),
                product.elements.out,
                blueprint.widths.out,
            ),
            roles => blueprint.microkernel.shared_memory_for_roles(
                &item,
                blueprint.partitioning.cells(),
                roles,
            ),
        };
        let shared_memory = base_shared + problem.spec.extra_shared_memory_bytes;
        let cube = CubeResources {
            plane_width: blueprint.microkernel.plane_width() as u32,
            shared_memory,
        };
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        blueprint.partitioning.check_storage_tiles(
            product,
            item.blocks.as_ref(),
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
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn rtx_pro_6000_decoding() -> Hardware {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        };
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [shape],
        )
    }

    fn paired_nvfp4_region(
        hw: &Hardware,
        m: usize,
        n_half: usize,
        k: usize,
    ) -> CubeShuffleRegionProblem {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        let operand = Operand::of_scheme(&scheme, K, [K, N])
            .expect("NVFP4 blocks K")
            .in_tile_order(order, N, hw.load_values(ElemType::UInt(UIntKind::U32)))
            .expect("tile order reads");
        let packing = Packing { operand, scheme };
        let product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                m,
                2 * n_half,
                k,
                F16,
                MatmulOperands {
                    rhs: Some(packing),
                    ..MatmulOperands::all(None)
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        CubeShuffleRegionProblem {
            product,
            spec: MatmulRegionSpec {
                output_alignment: ElemAlignment::dense_rows(n_half),
                output_start_bytes: 0,
                extra_shared_memory_bytes: 0,
            },
        }
    }

    #[test]
    fn settings_empty_without_plane_width() {
        let lacking = devices::lacking_every_feature(devices::strix_halo());
        assert!(CubeShuffleRegionMatmulRoutine::settings(&lacking).is_empty());
    }

    #[test]
    fn float_rhs_declines_as_packed_rhs_only() {
        let hw = devices::strix_halo();
        let problem = CubeShuffleRegionProblem {
            product: MatmulRoutineProblem::dense(8, 256, 512, F16).in_roles(ColumnRoles::Pairs),
            spec: MatmulRegionSpec::default(),
        };
        let setting = CubeShuffleRegionMatmulRoutine::settings(&hw)[0];
        assert_eq!(
            CubeShuffleRegionMatmulRoutine::prepare(&hw, &problem, &setting).err(),
            Some(CubeShuffleRegionMatmulRoutine::PACKED_RHS_ONLY)
        );
    }

    #[test]
    fn paired_nvfp4_prepares_and_scales_estimate_by_roles() {
        use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;

        let hw = rtx_pro_6000_decoding();
        let problem = paired_nvfp4_region(&hw, 8, 256, 2048);
        let (blueprint, grid) = CubeShuffleRegionMatmulRoutine::prepare_first_served(&hw, &problem)
            .expect("paired NVFP4 region prepares on RTX PRO 6000");
        assert_eq!(blueprint.partitioning.cube_space().roles(), 2);
        assert_eq!(blueprint.microkernel.meet(), CubeMeet::InSlots);
        assert!(blueprint.widths.out >= 1);

        let mut estimate = KernelEstimate::from(&grid);
        CubeShuffleRegionMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        let staging = estimate.staging.expect("packed estimate populates staging");

        let single_problem = MatmulRoutineProblem {
            roles: ColumnRoles::Single,
            ..problem.product.clone()
        };
        let mut single = KernelEstimate::from(&grid);
        let packing = single_problem.inputs.rhs.packing().expect("packed rhs");
        CubeShuffleMatmulRoutine::packed_estimate(
            &single_problem,
            &packing,
            &blueprint,
            &grid,
            &mut single,
        );
        let single_staging = single.staging.expect("single-role estimate");
        // Paired roles meeting in slots share one K-walk and one LHS pass while doubling RHS.
        assert_eq!(staging.operations, single_staging.operations * 2.0);
        assert_eq!(staging.stages, single_staging.stages);
        assert_eq!(staging.reads[0].bytes, single_staging.reads[0].bytes);
        assert_eq!(staging.reads[1].bytes, single_staging.reads[1].bytes * 2);
        assert_eq!(
            staging.reads[1].operand_bytes,
            single_staging.reads[1].operand_bytes.map(|b| b * 2)
        );

        // Large atomic-meet boxes stay on the rolled two-pass loop, doubling LHS reads and stages.
        let atomic_problem = paired_nvfp4_region(&hw, 32, 256, 2048);
        let atomic_setting = CubeShuffleRegionMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                4,
                8,
                8,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let (atomic_bp, atomic_grid) =
            CubeShuffleRegionMatmulRoutine::prepare(&hw, &atomic_problem, &atomic_setting)
                .expect("atomic-meet paired NVFP4 region prepares on RTX PRO 6000");
        assert_eq!(atomic_bp.microkernel.meet(), CubeMeet::Atomic);
        let mut atomic_est = KernelEstimate::from(&atomic_grid);
        CubeShuffleRegionMatmulRoutine::estimate(
            &atomic_problem,
            &atomic_bp,
            &atomic_grid,
            &mut atomic_est,
        );
        let atomic_staging = atomic_est
            .staging
            .expect("atomic paired estimate populates staging");
        let atomic_single_problem = MatmulRoutineProblem {
            roles: ColumnRoles::Single,
            ..atomic_problem.product.clone()
        };
        let mut atomic_single = KernelEstimate::from(&atomic_grid);
        let atomic_packing = atomic_single_problem
            .inputs
            .rhs
            .packing()
            .expect("packed rhs");
        CubeShuffleMatmulRoutine::packed_estimate(
            &atomic_single_problem,
            &atomic_packing,
            &atomic_bp,
            &atomic_grid,
            &mut atomic_single,
        );
        let atomic_single_staging = atomic_single.staging.expect("atomic single-role estimate");
        assert_eq!(
            atomic_staging.operations,
            atomic_single_staging.operations * 2.0
        );
        assert_eq!(atomic_staging.stages, atomic_single_staging.stages * 2);
        assert_eq!(
            atomic_staging.reads[0].bytes,
            atomic_single_staging.reads[0].bytes * 2
        );
        assert_eq!(
            atomic_staging.reads[1].bytes,
            atomic_single_staging.reads[1].bytes * 2
        );
    }

    /// Expands `cube_shuffle_matmul_kernel` on Blackwell (`sm_120` manual MMA + paired NVFP4
    /// tile-order weights) across `(1, 1, d=8, Rows::N)`, `(2, 2, d=8, Rows::N)`, and
    /// `(1, 2, d=8, Rows::M)` to confirm dual-role single-LHS lowering, `CodeRuns` preservation,
    /// and `Descent::Here` fragment preloading.
    #[test]
    fn blackwell_dual_role_in_slots_expands_cleanly_across_fragment_grids() {
        use crate::kernels::tensor::{PlainTensor, StoredTensor, StoredTiles};
        use cubecl::cmma::MatrixLayout;
        use cubecl::ir::{AddressType, MmaLanes, MmaProperties, TargetProperties, settings};
        use cubecl::prelude::{
            Const, KernelBuilder, KernelLauncher, KernelSettings, LaunchArg, TensorBinding,
        };
        use cubecl::std::tensor::TensorHandle;
        use cubecl::tile::Partitioning;
        use cubecl::tile::kind::Write;
        use cubecl::tile::launch::{Buffered, Destination, DestinationLaunch};
        use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;
        use cubek_test_utils::client;
        use half::f16;

        let c = client();
        let mut hw = rtx_pro_6000_decoding();
        devices::topology(&mut hw).max_vector_size = usize::MAX;
        devices::features(&mut hw).memory_reinterpret = true;
        devices::features(&mut hw).alignment = true;
        let cuda_target = TargetProperties {
            mma: MmaProperties {
                register_size_bits: 32,
                const_plane_lane_count: 32,
                register_layout_a: MatrixLayout::RowMajor,
                register_layout_b: MatrixLayout::ColMajor,
                register_layout_acc: MatrixLayout::RowMajor,
                lanes: MmaLanes::MmaSync,
                ..MmaProperties::default()
            },
        };
        let hw = Hardware::new(hw.properties.clone(), &cuda_target);

        let u32_elem = ElemType::UInt(UIntKind::U32);
        let load_words = hw.load_values(u32_elem);
        let row_scheme = tile_order::nvfp4_row_scheme();
        let col_scheme = tile_order::nvfp4_scheme();
        let (n_half, k) = (64usize, 512usize);
        let n = 2 * n_half;
        let order = TileOrder::laid(&col_scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 tile order")
            .in_roles(ColumnRoles::Pairs);
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&c, shape.to_vec(), elem))
        };
        let words_len = n * k / row_scheme.num_quants();
        let scale_len = n * (k / 16) / 4;
        let rhs = StoredTensor::new(
            zeros(&[words_len], u32_elem),
            zeros(&[scale_len], u32_elem),
            Some(zeros(&[1, 1], u32_elem)),
            row_scheme,
            K,
            Some(StoredTiles {
                order,
                across: N,
                words: load_words,
            }),
            [(N, n), (K, k)],
        );

        for (rows, along_m, along_n, rows_along) in [
            (4usize, 1usize, 1usize, PlaneFragmentRowsAlong::N),
            (16, 2, 2, PlaneFragmentRowsAlong::N),
            (8, 1, 2, PlaneFragmentRowsAlong::M),
        ] {
            let lhs = StoredTensor::plain(zeros(&[rows, k], F16));
            let half = zeros(&[rows, n_half], F16);
            let tensors = MatmulTensors::for_region(&c, lhs, rhs.clone(), ColumnRoles::Pairs, half)
                .expect("paired region tensors");
            let problem = CubeShuffleRegionProblem {
                product: tensors.problem(),
                spec: MatmulRegionSpec {
                    output_alignment: ElemAlignment::dense_rows(n_half),
                    output_start_bytes: 0,
                    extra_shared_memory_bytes: 0,
                },
            };
            let setting = CubeShuffleRegionMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m, along_n, 8, 4, rows_along,
                ),
                cubes_per_worker: None,
            };
            let (bp, grid) = CubeShuffleRegionMatmulRoutine::prepare(&hw, &problem, &setting)
                .unwrap_or_else(|e| panic!("{setting} (m={rows}) declined: {e:?}"));
            assert_eq!(bp.microkernel.meet(), CubeMeet::InSlots);

            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let (launcher_arg, region) = tensors
                .bind_region(&bp, &bind_grid)
                .expect("paired region binds");
            let product = region.product;
            let shape = cubecl::zspace::Shape::from(product.geometry.shape().to_vec());
            let strides = cubecl::zspace::Strides::from(product.geometry.strides().to_vec());
            let elems: usize = shape.iter().product();
            let out_handle = c.empty(elems * F16.size());
            let out_binding = unsafe { TensorBinding::from_raw_parts(out_handle, strides, shape) };
            let out_dims: Vec<_> = product.spec.dimensions().to_vec();
            let out_bound = launcher_arg
                .arg(out_binding, F16)
                .dimensions(&out_dims)
                .vectorize(1)
                .build()
                .expect("paired output binds");
            let binding = tensors
                .bind_packed_inputs(launcher_arg, &bp, (out_bound, Write::Replace))
                .expect("packed inputs bind")
                .with_streaming_rhs(true);

            let ks = KernelSettings::new(
                settings::Dim3::new_3d(
                    grid.launch.cube_dim.x,
                    grid.launch.cube_dim.y,
                    grid.launch.cube_dim.z,
                ),
                settings::ExecutionMode::Checked,
                AddressType::U32,
            );
            let mut launcher = KernelLauncher::new(ks.clone());
            let mut builder = KernelBuilder::new(ks);
            builder.scope.device_properties(hw.properties.clone());
            builder.scope.state_mut().target_properties = (*hw.target).clone();

            let operands_c = cubek_compose::KernelOperands::register(
                KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                &mut launcher,
            );
            let unbound_c = cubecl::prelude::ComptimeOption::<
                <cubecl::tile::launch::StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            >::register(
                cubecl::prelude::ComptimeOptionArgs::None, &mut launcher
            );
            let out_c = <Buffered as Destination>::Arg::<f16>::register(
                Buffered::arg(binding.out),
                &mut launcher,
            );
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);
            let operands_e = cubek_compose::KernelOperands::expand(&operands_c, &mut builder);
            let unbound_e = cubecl::prelude::ComptimeOption::<
                <cubecl::tile::launch::StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            >::expand(&unbound_c, &mut builder);
            let mut out_e = <Buffered as Destination>::Arg::<f16>::expand(&out_c, &mut builder);
            let aux_e = cubecl::prelude::ComptimeOptionExpand::None;
            let mut raw_out_e = cubecl::prelude::ComptimeOptionExpand::None;
            let part_e = Partitioning::expand(&part_c, &mut builder);
            let item = tensors.work_item();
            let elements = item.kernel_elements();
            let composed = bp.to_composition_blueprint(&item, bp.microkernel.resolved_for_roles(2));
            cube_composition_kernel::expand::<
                f32,
                f16,
                f16,
                f16,
                Const<8>,
                Buffered,
                cubecl::tile::launch::StoredTileOperand,
            >(
                &builder.scope,
                bp.widths.out,
                &operands_e,
                &unbound_e,
                &mut out_e,
                aux_e,
                &mut raw_out_e,
                part_e,
                composed,
                elements,
            );
            let ir = builder.build().body.to_string();
            assert!(
                ir.contains("matrix.mma_manual"),
                "{setting}: expected manual MMA in IR"
            );
            assert!(
                ir.matches("tile.mma").count() >= 2,
                "{setting}: expected paired tile.mma ops"
            );
            assert!(
                ir.matches("sync.sync").count() >= 3,
                "{setting}: expected sync_cube barriers for both role drains and reuse handoff"
            );
        }
    }
}
