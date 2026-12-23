use super::kernel::hypercube_shuffle_last_arrival_matmul_kernel;
use crate::kernels::{
    CubeShuffleMatmulRoutine, MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED,
    MatmulBinding, MatmulBlueprint, MatmulLastArrivalBinding, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView, MatmulWorkspaceBytes,
    MatmulWorkspaceCapacity,
};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::{Dimension, Launcher, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeMeet, CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings, MatmulCubeWrite,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{KB, KI, M, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};
use std::borrow::Cow;

/// `out = lhs · rhs` for few-rows packed products with every column box's cube K-steps laid end to
/// end and balanced across a worker-scaled grid of cubes (`Stream-K` via
/// [`LastArrival`](cubecl::tile::launch::LastArrival)).
///
/// Inside each cube, `planes_along_k` tensor-core fragment planes split each cube K-step and
/// reduce their partials in shared-memory slots (`CubeMeet::InSlots`). Across cubes, `boxes ×
/// k_steps` work items are distributed evenly across `min(cubes_per_worker * workers, line)` cubes
/// so narrow or non-worker-multiple `N` projections eliminate tail waves completely without staging
/// weights in shared memory.
///
/// Boxes owned whole by one cube write directly to the output; boxes split across cubes park `f32`
/// partials in the caller-owned [`MatmulWorkspace`](crate::kernels::MatmulWorkspace) and let the
/// last arriving cube merge in run order and reset the counter to zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeShuffleLastArrivalMatmulRoutine;

/// Configuration settings for [`HypercubeShuffleLastArrivalMatmulRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeShuffleLastArrivalMatmulRoutineSettings {
    /// Tensor-core fragment cube-shuffle microkernel run over each cube's portion of a box's `K`.
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Target cubes launched per hardware worker (capped to the flattened `boxes × k_steps` line).
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeShuffleLastArrivalMatmulRoutineSettings {
    /// Default few-rows Stream-K setting: `16 × 16` fragment box (`along_m = 1, along_n = 2`),
    /// two planes per cube along `K`, and two cubes per hardware worker.
    pub const DEFAULT: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
            1,
            2,
            8,
            2,
            PlaneFragmentRowsAlong::M,
        ),
        cubes_per_worker: NonZeroUsize::new(2).unwrap(),
    };
}

impl core::fmt::Display for HypercubeShuffleLastArrivalMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "hypercube-shuffle-last-arrival-matmul {} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}

/// Prepared blueprint for [`HypercubeShuffleLastArrivalMatmulRoutine`].
pub type HypercubeShuffleLastArrivalMatmulRoutineBlueprint =
    MatmulBlueprint<CubeShuffleMatmulMicrokernel>;

/// Word of shared memory each cube's [`LastArrival`](cubecl::tile::launch::LastArrival) uses to
/// broadcast its arrival count across the cube.
const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

impl HypercubeShuffleLastArrivalMatmulRoutine {
    /// Declined when handed a float rhs: this routine only reads packed block-scaled weights.
    pub const PACKED_RHS_ONLY: Decline = Decline::NotItsInput {
        why: "the hypercube shuffle last-arrival routine reads a packed rhs only",
    };

    /// Declined when configured with software planes or block scales along `M`/`N`.
    pub const FRAGMENT_PLANES_ONLY: Decline = Decline::Unserved {
        why: "the hypercube shuffle last-arrival routine runs tensor-core fragment planes over a K-blocked packed rhs",
    };

    /// Declined on a device whose cubes cannot publish writes to each other within one dispatch.
    pub const NO_DEVICE_MEMORY_SCOPE: Decline = Decline::CardLacks {
        why: "the hypercube shuffle last-arrival routine requires device-scope memory visibility between cubes",
    };

    /// Declined on a device that does not report how many hardware workers it has.
    pub const UNSIZED: Decline = Decline::CardLacks {
        why: "the hypercube shuffle last-arrival routine sizes its grid by the device's workers, which this device does not report",
    };

    /// Whether cross-cube last-arrival synchronization is supported on `hw`: device-scope memory
    /// visibility, a positive reported worker count, and `u32` add/load-store atomics.
    pub fn runs_on(hw: &Hardware) -> bool {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        hw.properties.features.device_memory_scope
            && hw.workers().is_some_and(|workers| workers > 0)
            && hw
                .properties
                .atomic_type_usage(u32_atomic)
                .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
    }

    /// Required scratch workspace bytes for `settings` on `hw` for `problem`, or `None` if
    /// `settings` declines `problem` even with an unbounded workspace.
    pub fn workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &HypercubeShuffleLastArrivalMatmulRoutineSettings,
    ) -> Option<MatmulWorkspaceBytes> {
        let probed = problem
            .clone()
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let (_, _, required) = Self::prepare_core(hw, &probed, settings).ok()?;
        Some(required)
    }

    /// Upper bound on workspace bytes across every setting listed by
    /// [`packed_settings`](Self::packed_settings) that admits `problem` on `hw`, or `None` if no
    /// setting admits `problem`.
    pub fn max_workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        problem.inputs.rhs.packing()?;
        let mut max: Option<MatmulWorkspaceBytes> = None;
        for setting in &Self::packed_settings(hw) {
            if let Some(bytes) = Self::workspace_bytes(hw, problem, setting) {
                max = Some(match max {
                    None => bytes,
                    Some(prev) => prev.max(bytes),
                });
            }
        }
        max
    }

    /// Packed few-rows Stream-K settings worth racing on `hw`: tensor-core fragment configurations
    /// covering `M = 1..=32`, `box_n ∈ {8, 16, 32}`, `depth ∈ {4, 8}`,
    /// `planes_along_k ∈ {2, 4, 5, 8}`, `cubes_per_worker ∈ {1, 2, 3}`, and both `Rows::M` and
    /// `Rows::N`. Empty on devices lacking cross-cube last-arrival support or single-decode manual
    /// MMA.
    pub fn packed_settings(hw: &Hardware) -> Vec<HypercubeShuffleLastArrivalMatmulRoutineSettings> {
        if !Self::runs_on(hw)
            || PlaneFragmentMatmulMicrokernel::decoding_on(hw)
                != PlaneFragmentDecoding::EachCodeOnce
        {
            return Vec::new();
        }
        use PlaneFragmentRowsAlong as Rows;
        type Spec = (usize, usize, usize, usize, Rows, &'static [usize]);
        let specs: &[Spec] = &[
            // Rows::M, M = 1..=16 (box_n = 8, 16, 32; full & half K-window; exact-divisor 5-plane).
            (1, 1, 8, 2, Rows::M, &[2, 3]),
            (1, 1, 8, 4, Rows::M, &[2, 3]),
            (1, 1, 8, 5, Rows::M, &[2, 3]),
            (1, 1, 8, 8, Rows::M, &[2, 3]),
            (1, 2, 8, 2, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 4, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 5, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 8, Rows::M, &[1, 2]),
            (1, 2, 4, 4, Rows::M, &[1, 2]),
            (1, 2, 4, 8, Rows::M, &[1, 2]),
            (1, 4, 8, 2, Rows::M, &[1, 2, 3]),
            (1, 4, 8, 4, Rows::M, &[1, 2]),
            (1, 4, 8, 5, Rows::M, &[1, 2]),
            (1, 4, 8, 8, Rows::M, &[1, 2]),
            (1, 4, 4, 4, Rows::M, &[1, 2]),
            (1, 4, 4, 8, Rows::M, &[1, 2]),
            // Rows::M, M = 17..=32 (box_n = 8, 16, 32; full & half K-window; exact-divisor 5-plane).
            (2, 1, 8, 4, Rows::M, &[2, 3]),
            (2, 1, 8, 5, Rows::M, &[2, 3]),
            (2, 1, 8, 8, Rows::M, &[2, 3]),
            (2, 2, 8, 2, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 4, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 5, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 8, Rows::M, &[1, 2]),
            (2, 2, 4, 4, Rows::M, &[1, 2]),
            (2, 2, 4, 8, Rows::M, &[1, 2]),
            (2, 4, 8, 2, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 4, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 5, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 8, Rows::M, &[1, 2, 3]),
            (2, 4, 4, 4, Rows::M, &[1, 2]),
            (2, 4, 4, 8, Rows::M, &[1, 2]),
            // Rows::N, M = 1..=8 / 9..=16 / 17..=32 (box_n = 16 and 32).
            (1, 1, 8, 2, Rows::N, &[1, 2]),
            (2, 1, 8, 2, Rows::N, &[1, 2]),
            (4, 1, 8, 2, Rows::N, &[2]),
            (4, 1, 8, 4, Rows::N, &[1, 2, 3]),
            (4, 2, 8, 2, Rows::N, &[1, 2, 3]),
            (4, 2, 8, 4, Rows::N, &[1, 2]),
        ];
        let mut settings = Vec::new();
        for &(along_m, along_n, depth, planes, rows_along, cpws) in specs {
            let microkernel = CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m, along_n, depth, planes, rows_along,
            );
            for &cpw in cpws {
                settings.push(HypercubeShuffleLastArrivalMatmulRoutineSettings {
                    microkernel,
                    cubes_per_worker: NonZeroUsize::new(cpw).expect("cubes per worker is non-zero"),
                });
            }
        }
        settings
    }
}

impl HypercubeShuffleLastArrivalMatmulRoutine {
    /// Required scratch buffer sizes for `partitioning` over `output` dimensions.
    fn required_workspace_bytes(
        problem: &MatmulRoutineProblem,
        output: &[Dimension],
        partitioning: &MatmulPartitioning,
    ) -> MatmulWorkspaceBytes {
        let tile_part = partitioning.as_tile();
        let slots_elems: u64 = tile_part
            .arrival_slots(output)
            .iter()
            .fold(1u64, |acc, &extent| acc.saturating_mul(extent as u64));
        let partials_bytes = slots_elems.saturating_mul(problem.sum().size() as u64);
        let arrivals_bytes =
            (tile_part.arrival_counters() as u64).saturating_mul(size_of::<u32>() as u64);
        MatmulWorkspaceBytes {
            partials_bytes,
            arrivals_bytes,
        }
    }

    /// Core preparation returning `(blueprint, grid, required_workspace_bytes)`.
    fn prepare_core(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &HypercubeShuffleLastArrivalMatmulRoutineSettings,
    ) -> Result<
        (
            HypercubeShuffleLastArrivalMatmulRoutineBlueprint,
            Grid,
            MatmulWorkspaceBytes,
        ),
        Decline,
    > {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        problem.check_outer_scales()?;
        if problem.stated_rows == 0
            || problem.n == 0
            || problem.k == 0
            || problem.batches.contains(&0)
        {
            return Err(MATMUL_ZERO_EXTENT_UNSUPPORTED);
        }
        let Some(packing) = problem.inputs.rhs.packing() else {
            return Err(Self::PACKED_RHS_ONLY);
        };
        if !hw.properties.features.device_memory_scope {
            return Err(Self::NO_DEVICE_MEMORY_SCOPE);
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(MATMUL_ATOMIC_U32_UNSUPPORTED);
        }
        let workers = hw
            .workers()
            .and_then(|workers| NonZeroUsize::new(workers as usize))
            .ok_or(Self::UNSIZED)?;

        let stated = MatmulView::new(problem, Self::ROWS_KIND)?.work_item();
        let planning = CubeShuffleMatmulMicrokernel::best(hw, &stated, &settings.microkernel)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &MatmulRoutineProblem = &read;
        let packing = &problem.inputs.rhs.packing().unwrap_or(packing);
        let view = MatmulView::new(problem, Self::ROWS_KIND)?;
        view.check_reads(hw)?;
        let item = view.work_item();
        let microkernel = match read {
            Cow::Borrowed(_) => planning,
            Cow::Owned(_) => CubeShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?,
        };
        let microkernel = microkernel.with_meet(CubeMeet::InSlots);

        let Some(statement) = microkernel.statement_for_shared_k() else {
            return Err(Self::FRAGMENT_PLANES_ONLY);
        };
        let Some(step_blocks) = microkernel.cube_k_step_blocks() else {
            return Err(Self::FRAGMENT_PLANES_ONLY);
        };
        let Some(blocks) = item.blocks else {
            return Err(Self::PACKED_RHS_ONLY);
        };
        if !view.distributed_batch_dimensions().is_empty() {
            return Err(CubeShuffleMatmulRoutine::CAPPED_BATCHED);
        }
        let output: Vec<Dimension> = blocks
            .restated_dims(M, N, 1)
            .into_iter()
            .map(|(dimension, _, _)| dimension)
            .collect();
        let dimensions = [item.dimensions.m, item.dimensions.n];
        if output != dimensions {
            return Err(Self::FRAGMENT_PLANES_ONLY);
        }
        if !blocks.k.is_multiple_of(step_blocks) {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }

        let boxes = problem.n.div_ceil(microkernel.box_columns()).max(1);
        let k_steps = (blocks.k / step_blocks).max(1);
        let line = boxes.saturating_mul(k_steps);
        let target = workers.saturating_mul(settings.cubes_per_worker);
        let cubes = NonZeroUsize::new(target.get().min(line)).expect("line is at least one");
        let partitioning = view.shared_partitioning(statement.tiling, &dimensions, cubes);
        if [KB, KI]
            .into_iter()
            .any(|dimension| partitioning.as_tile().overhangs(dimension))
        {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }

        let required = Self::required_workspace_bytes(problem, &output, &partitioning);
        let Some(workspace) = problem.workspace else {
            return Err(MATMUL_WORKSPACE_REQUIRED);
        };
        if !workspace.fits(required) {
            return Err(MATMUL_WORKSPACE_TOO_SMALL);
        }

        let mut blueprint =
            MatmulBlueprint::packed(hw, problem, packing, microkernel, partitioning);
        blueprint.widths.out = CubeShuffleMatmulRoutine::packed_in_slots_output_width(
            hw,
            problem,
            &blueprint.partitioning,
            blueprint.microkernel.box_columns(),
            Some((problem.sum(), workspace.partials_start_bytes)),
        );
        let shared_memory = blueprint.microkernel.shared_memory_for_output(
            hw,
            &item,
            blueprint.partitioning.cells(),
            problem.sum(),
            blueprint.widths.out,
        ) + ARRIVAL_SLOT_BYTES;
        let cube = CubeResources {
            plane_width: blueprint.microkernel.plane_width() as u32,
            shared_memory,
        };
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        blueprint.partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            blueprint.widths,
            blueprint.block_scales,
            &grid.launch.cube_count,
        )?;
        Ok((blueprint, grid, required))
    }
}

impl Routine for HypercubeShuffleLastArrivalMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Settings = HypercubeShuffleLastArrivalMatmulRoutineSettings;
    type Blueprint = HypercubeShuffleLastArrivalMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Empty for float products: this routine serves packed weights only
    /// ([`packed_settings`](Self::packed_settings)).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Vec::new()
    }

    /// Tries [`packed_settings`](Self::packed_settings) in order and returns the first that
    /// prepares `problem` on `hw`.
    fn prepare_first_served(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = Self::packed_settings(hw);
        first_served(
            settings
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// Delegates operand vectorization requirements to the underlying cube-shuffle microkernel.
    fn vectorize(
        microkernel: &CubeShuffleMatmulMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Models balanced Stream-K work per cube: `line = boxes × k_steps` divided evenly across
    /// `cubes`, including `lhs`, `rhs`, `out`, and workspace partial-sum carry traffic.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &HypercubeShuffleLastArrivalMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let packing = problem
            .inputs
            .rhs
            .packing()
            .expect("a prepared hypercube shuffle launch reads a packed rhs");
        let view = MatmulView::new(problem, Self::ROWS_KIND).expect(MatmulView::PREPARED);
        let (item, microkernel) = (view.work_item(), &blueprint.microkernel);
        let [rows, k] = [view.rows() as u64, problem.k as u64];
        let box_columns = blueprint.partitioning.columns().max(1);
        let boxes = (problem.n as u64).div_ceil(box_columns).max(1);
        let leaf = blueprint.partitioning.leaf();
        let planes = microkernel.planes_along_k().get() as u64;
        let step_k = (microkernel.step_depth(&leaf) as u64 * planes).max(1);
        let k_steps = k.div_ceil(step_k).max(1);
        let line = boxes * k_steps;
        let cubes = grid.cubes().expect("a static grid").max(1);
        let run_steps = line.div_ceil(cubes);
        let avg_k = (boxes * k).div_ceil(cubes);
        let totals = problem.operand_bytes();

        let lhs_bytes = rows * problem.inputs.lhs.bytes(avg_k as usize) as u64;
        let lhs_run = problem.inputs.lhs.bytes(k.min(avg_k) as usize);
        // Every `(box, k_step)` of `rhs` is read once across the launch (never re-read across
        // cubes); floor-dividing `totals.rhs` keeps `cubes * rhs_bytes <= totals.rhs` so cache
        // working-set predictors classify `rhs` as streamed-once even when `cubes` does not divide
        // `line`.
        let rhs_bytes = totals.rhs / cubes;
        let rhs_run = packing.bytes(k.min(avg_k) as usize);
        let out_size = item.elements.out.size() as u64;
        let out_bytes = totals.out.div_ceil(cubes);
        let sum_size = item.sum.size() as u64;
        let output: Vec<Dimension> = item
            .blocks
            .expect("prepared packed launch has blocks")
            .restated_dims(M, N, 1)
            .into_iter()
            .map(|(dimension, _, _)| dimension)
            .collect();
        let partials_bytes =
            Self::required_workspace_bytes(problem, &output, &blueprint.partitioning)
                .partials_bytes;
        let carry_bytes =
            (partials_bytes / cubes).min((blueprint.partitioning.cells() as u64) * sum_size);

        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (rows * box_columns * avg_k) as f64,
            reads: vec![
                GlobalStream {
                    bytes: lhs_bytes,
                    run_bytes: lhs_run,
                    operand_bytes: Some(totals.lhs),
                },
                GlobalStream {
                    bytes: rhs_bytes,
                    run_bytes: rhs_run,
                    operand_bytes: Some(totals.rhs),
                },
                GlobalStream {
                    bytes: carry_bytes,
                    run_bytes: (box_columns * sum_size) as usize,
                    operand_bytes: Some(partials_bytes),
                },
            ],
            writes: vec![
                GlobalStream {
                    bytes: out_bytes,
                    run_bytes: (box_columns * out_size) as usize,
                    operand_bytes: Some(totals.out),
                },
                GlobalStream {
                    bytes: carry_bytes,
                    run_bytes: (box_columns * sum_size) as usize,
                    operand_bytes: Some(partials_bytes),
                },
            ],
            stages: run_steps,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        });
        microkernel.estimate(&item, &(), grid.planes(), estimate);
    }

    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let (blueprint, grid, _) = Self::prepare_core(hw, problem, settings)?;
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<CubeShuffleMatmulMicrokernel> for HypercubeShuffleLastArrivalMatmulRoutine {
    /// Its cubes hold every row of a few-rows decode step whole.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Whole;

    const WRITE: MatmulCubeWrite = MatmulCubeWrite::LastArrival;

    /// Every byte of `rhs` is read once per launch; stream weights while keeping `lhs` cached.
    const STREAMING_RHS: bool = true;

    type Extras = MatmulLastArrivalBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &HypercubeShuffleLastArrivalMatmulRoutineBlueprint,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        tensors.bind_last_arrival(blueprint, launcher)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        extras: MatmulLastArrivalBinding,
        blueprint: HypercubeShuffleLastArrivalMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let microkernel = blueprint.microkernel;
        let item = tensors.work_item();
        let [sum, _, _, out_elem] = item.kernel_elements();
        let out_width = blueprint.widths.out;
        let arrivals = extras.arrivals.into_arg();
        // SAFETY: every operand is bound through the launcher checked in `prepare`, which masks
        // overhanging rows and checks all buffer extents; the kernel indexes no buffer outside its
        // tiles and each touched box's arrival counter. Shared memory is sized for the slots
        // accumulator, any vectorized staging box, and the arrival broadcast word. Counters arrive
        // holding zero and are reset to zero by the last arriving cube of every split box.
        unsafe {
            hypercube_shuffle_last_arrival_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                out_width,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                extras.slots.arg(),
                arrivals,
                binding.launcher.partitioning_arg(),
                microkernel.resolved(),
                microkernel.reads(&item),
                [sum, out_elem],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::MatmulWorkspace;
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubek_microkernel::matmul::MatmulOperands;
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::K;

    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn rtx_pro_6000_decoding() -> Hardware {
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [BF16, F16].map(|element| MmaConfig {
                a_type: element,
                b_type: element,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            }),
        )
    }

    fn nvfp4_problem(m: usize, n: usize, k: usize, elem: ElemType) -> MatmulRoutineProblem {
        let scheme = tile_order::nvfp4_scheme();
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 groups K"),
            scheme,
        };
        MatmulRoutineProblem::packed(
            m,
            n,
            k,
            elem,
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED)
    }

    /// Odd `N` projections (`5120`, `6144`) on 188-SM `rtx_pro_6000` launch exact `cpw * 188`
    /// cubes with balanced Stream-K portions and vectorized `widths.out == 4` (matching `f32`
    /// last-arrival slots).
    #[test]
    fn odd_n_on_rtx_pro_6000_launches_exact_worker_multiple_cubes_and_vectorized_slots() {
        let hw = rtx_pro_6000_decoding();
        let workers = hw.workers().expect("rtx_pro_6000 reports workers") as usize;
        assert_eq!(workers, 188);

        for n in [5120usize, 6144] {
            for m in [1usize, 8, 16, 25, 32] {
                let problem = nvfp4_problem(m, n, 5120, BF16);
                let along_m = if m <= 16 { 1 } else { 2 };
                for cpw in [1usize, 2, 3] {
                    let settings = HypercubeShuffleLastArrivalMatmulRoutineSettings {
                        microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                            along_m,
                            2,
                            8,
                            2,
                            PlaneFragmentRowsAlong::M,
                        ),
                        cubes_per_worker: NonZeroUsize::new(cpw).unwrap(),
                    };
                    let (bp, grid) =
                        HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                            .unwrap_or_else(|e| panic!("m={m} n={n} cpw={cpw}: {e:?}"));
                    assert_eq!(grid.cubes(), Some((cpw * workers) as u64));
                    assert_eq!(bp.widths.out, 4);
                    assert_eq!(bp.microkernel.meet(), CubeMeet::InSlots);
                    assert_eq!(bp.partitioning.cubes(), (1, n / 16));
                    assert_eq!(bp.partitioning.as_tile().arrival_counters(), n / 16);

                    let mut est = KernelEstimate::from(&grid);
                    HypercubeShuffleLastArrivalMatmulRoutine::estimate(
                        &problem, &bp, &grid, &mut est,
                    );
                    let staging = est.staging.as_ref().expect("staging set");
                    let boxes = (n / 16) as u64;
                    let k_steps = (5120 / 256) as u64;
                    let expected_stages = (boxes * k_steps).div_ceil((cpw * workers) as u64);
                    assert_eq!(staging.stages, expected_stages);
                    assert_eq!(staging.reads.len(), 3);
                    assert_eq!(staging.writes.len(), 2);
                    assert_eq!(staging.drain_atomics, 0);
                }
            }
        }
    }

    /// When `line = boxes × k_steps < cpw * workers`, cubes are capped to `line` so no empty cubes
    /// launch.
    #[test]
    fn small_line_caps_cubes_to_line_length() {
        let hw = rtx_pro_6000_decoding();
        // N = 128 -> 8 boxes of 16; K = 512 -> 2 steps of 256 -> line = 16 < 188.
        let problem = nvfp4_problem(8, 128, 512, BF16);
        let settings = HypercubeShuffleLastArrivalMatmulRoutineSettings::DEFAULT;
        let (_, grid) = HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
            .expect("small line prepares");
        assert_eq!(grid.cubes(), Some(16));
    }

    /// Declines cleanly when workspace is missing, undersized, misaligned, rhs is float, `K` is
    /// not divisible by the cube step, or required device features are stripped.
    #[test]
    fn declines_cleanly_without_workspace_features_or_divisible_k() {
        let hw = rtx_pro_6000_decoding();
        let settings = HypercubeShuffleLastArrivalMatmulRoutineSettings::DEFAULT;

        // Missing workspace.
        let mut no_ws = nvfp4_problem(8, 5120, 5120, BF16);
        no_ws.workspace = None;
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &no_ws, &settings).unwrap_err(),
            MATMUL_WORKSPACE_REQUIRED
        );

        // Undersized workspace.
        let required =
            HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(&hw, &no_ws, &settings)
                .expect("workspace bytes computed");
        assert!(required.partials_bytes > 0 && required.arrivals_bytes > 0);
        let too_small = no_ws.clone().with_workspace(MatmulWorkspaceCapacity {
            partials_bytes: required.partials_bytes - 1,
            arrivals_bytes: required.arrivals_bytes,
            partials_start_bytes: 0,
            arrivals_start_bytes: 0,
        });
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &too_small, &settings)
                .unwrap_err(),
            MATMUL_WORKSPACE_TOO_SMALL
        );

        // Float rhs declined cleanly.
        let float = MatmulRoutineProblem::dense(8, 5120, 5120, BF16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &float, &settings).unwrap_err(),
            HypercubeShuffleLastArrivalMatmulRoutine::PACKED_RHS_ONLY
        );

        // K not divisible by `planes_along_k * window_k` (384 = 3 * 128, not multiple of 256).
        let odd_k = nvfp4_problem(8, 256, 384, BF16);
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &odd_k, &settings).unwrap_err(),
            MATMUL_PACKED_WALK_PAST_K
        );

        // Stripped device features decline every setting cleanly (never Broken).
        let problem = nvfp4_problem(8, 5120, 5120, BF16);
        let stripped = devices::lacking_every_feature(hw.clone());
        assert!(!HypercubeShuffleLastArrivalMatmulRoutine::runs_on(
            &stripped
        ));
        assert!(HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&stripped).is_empty());
        for setting in HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw) {
            let err =
                HypercubeShuffleLastArrivalMatmulRoutine::prepare(&stripped, &problem, &setting)
                    .expect_err("stripped device must decline");
            assert!(!err.is_broken(), "{setting}: {err:?}");
        }

        // Device without `device_memory_scope` declines cleanly.
        let mut no_scope = hw.clone();
        devices::features(&mut no_scope).device_memory_scope = false;
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&no_scope, &problem, &settings)
                .unwrap_err(),
            HypercubeShuffleLastArrivalMatmulRoutine::NO_DEVICE_MEMORY_SCOPE
        );

        // Device without `u32` atomics declines cleanly.
        let mut no_atomics = hw.clone();
        devices::features(&mut no_atomics).types.atomic.clear();
        assert_eq!(
            HypercubeShuffleLastArrivalMatmulRoutine::prepare(&no_atomics, &problem, &settings)
                .unwrap_err(),
            MATMUL_ATOMIC_U32_UNSUPPORTED
        );
    }

    /// `packed_settings` count is compact and `MatmulWorkspace::allocate_for_setting` sizes a
    /// workspace for `MatmulRoutineSettings::HypercubeShuffleLastArrival`.
    #[test]
    fn packed_settings_count_and_workspace_sizing() {
        let hw = rtx_pro_6000_decoding();
        let settings = HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw);
        assert_eq!(settings.len(), 86);

        // On non-dividing grids (`boxes = 192`, `workers = 188`), streamed-once `rhs` and carry
        // reads never exceed their `operand_bytes` across the launch (preventing false re-read
        // classification in cache working-set predictors).
        let qkv = nvfp4_problem(32, 6144, 5120, BF16);
        let qkv_setting = HypercubeShuffleLastArrivalMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                4,
                4,
                4,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: NonZeroUsize::new(1).unwrap(),
        };
        let (bp, grid) = HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &qkv, &qkv_setting)
            .expect("2x4x4 Stream-K prepares on 32x6144x5120");
        let mut est = KernelEstimate::from(&grid);
        HypercubeShuffleLastArrivalMatmulRoutine::estimate(&qkv, &bp, &grid, &mut est);
        let cubes = grid.cubes().expect("static grid");
        let reads = &est.staging.as_ref().expect("staging").reads;
        assert!(cubes * reads[0].bytes > reads[0].operand_bytes.unwrap());
        assert!(cubes * reads[1].bytes <= reads[1].operand_bytes.unwrap());
        assert!(cubes * reads[2].bytes <= reads[2].operand_bytes.unwrap());

        let problem = nvfp4_problem(16, 5120, 5120, BF16);
        let max_bytes =
            HypercubeShuffleLastArrivalMatmulRoutine::max_workspace_bytes(&hw, &problem)
                .expect("max workspace bytes computed");
        assert!(max_bytes.partials_bytes > 0);
        assert!(max_bytes.arrivals_bytes >= (5120 / 16) as u64 * size_of::<u32>() as u64);

        // `allocate_for_setting` works for `HypercubeShuffleLastArrival`.
        let client = cubek_test_utils::client();
        let ws = MatmulWorkspace::allocate_for_setting(
            &client,
            &hw,
            &problem,
            HypercubeShuffleLastArrivalMatmulRoutineSettings::DEFAULT.into(),
        )
        .expect("workspace allocated for hypercube shuffle setting");
        let req = HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(
            &hw,
            &problem,
            &HypercubeShuffleLastArrivalMatmulRoutineSettings::DEFAULT,
        )
        .expect("required bytes");
        assert!(ws.capacity().fits(req));
    }

    /// Eight-plane Stream-K fragment settings (`planes_along_k = 8`, including `2x4x8` at 32 KiB
    /// slot storage) prepare cleanly on `rtx_pro_6000` within its 99 KiB shared-memory budget.
    #[test]
    fn eight_plane_fragment_settings_prepare_on_rtx_pro_6000() {
        let hw = rtx_pro_6000_decoding();
        let workers = hw.workers().expect("rtx_pro_6000 reports workers") as usize;
        for (along_m, along_n, m) in [
            (1usize, 2usize, 16usize),
            (1, 4, 16),
            (2, 2, 32),
            (2, 4, 32),
        ] {
            let problem = nvfp4_problem(m, 5120, 5120, BF16);
            for cpw in [1usize, 2] {
                let settings = HypercubeShuffleLastArrivalMatmulRoutineSettings {
                    microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                        along_m,
                        along_n,
                        8,
                        8,
                        PlaneFragmentRowsAlong::M,
                    ),
                    cubes_per_worker: NonZeroUsize::new(cpw).unwrap(),
                };
                let (bp, grid, required) = HypercubeShuffleLastArrivalMatmulRoutine::prepare_core(
                    &hw, &problem, &settings,
                )
                .unwrap_or_else(|e| panic!("along_m={along_m} along_n={along_n} cpw={cpw}: {e:?}"));
                assert_eq!(bp.microkernel.planes_along_k().get(), 8);
                assert_eq!(bp.microkernel.meet(), CubeMeet::InSlots);
                assert_eq!(bp.widths.out, 4);
                assert!(
                    grid.shared_memory <= hw.shared_memory_budget(),
                    "smem {} exceeds budget {}",
                    grid.shared_memory,
                    hw.shared_memory_budget()
                );
                assert_eq!(grid.cubes(), Some((cpw * workers) as u64));
                assert!(required.partials_bytes > 0 && required.arrivals_bytes > 0);
            }
        }
    }

    /// Expands both `cube_shuffle_matmul_kernel` (`widths.out == 8` and `4` fallback) and
    /// `hypercube_shuffle_last_arrival_matmul_kernel` (`widths.out == 4` and `2` fallback) under
    /// Blackwell `rtx_pro_6000` device/target properties across `Rows::M` & `Rows::N` and
    /// `along_m ∈ {1, 2}`, proving zero tile-DSL or MMA `store_cells` panics during expansion.
    #[test]
    fn blackwell_kernels_expand_cleanly_at_vectorized_output_widths() {
        use crate::kernels::tensor::{PlainTensor, StoredTensor, StoredTiles};
        use crate::kernels::{CubeShuffleMatmulRoutineSettings, MatmulWorkspace};
        use cubecl::cmma::MatrixLayout;
        use cubecl::ir::{
            AddressType, ElemType, MmaLanes, MmaProperties, TargetProperties, UIntKind, settings,
        };
        use cubecl::prelude::{
            Atomic, Const, KernelBuilder, KernelLauncher, KernelSettings, LaunchArg,
        };
        use cubecl::std::tensor::TensorHandle;
        use cubecl::tile::kind::Write;
        use cubecl::tile::launch::{Buffered, Destination, DestinationLaunch};
        use cubecl::tile::{Partitioning, TileTensor};
        use cubek_compose::{KernelOperands, KernelOperandsLaunch, cube_composition_kernel};
        use cubek_std::layout::tile_order::{TileOrder, TileWords};
        use cubek_std::matmul_dimensions::N;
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
        let (n, k) = (256usize, 512usize);
        let order =
            TileOrder::laid(&col_scheme, TileWords::RowByRow, (128, 8)).expect("NVFP4 tile order");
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

        let make_scope = |cube_dim: cubecl::CubeDim, hw: &Hardware| {
            let ks = KernelSettings::new(
                settings::Dim3::new_3d(cube_dim.x, cube_dim.y, cube_dim.z),
                settings::ExecutionMode::Checked,
                AddressType::U32,
            );
            let launcher = KernelLauncher::new(ks.clone());
            let builder = KernelBuilder::new(ks);
            builder.scope.device_properties(hw.properties.clone());
            builder.scope.state_mut().target_properties = (*hw.target).clone();
            (launcher, builder)
        };

        // 1. Expand `cube_shuffle_matmul_kernel` at `widths.out == 8` (Rows::M & Rows::N,
        //    both `depth = 8` 32-element NVFP4 loads and `depth = 4` `along_n = 2` grids,
        //    zero-copy widened and re-packed fallback via `memory_reinterpret = false`).
        for (rows_along, along_m, along_n, depth, m, reinterpret) in [
            (
                PlaneFragmentRowsAlong::M,
                1usize,
                1usize,
                8usize,
                8usize,
                true,
            ),
            (PlaneFragmentRowsAlong::M, 1, 2, 4, 8, true),
            (PlaneFragmentRowsAlong::M, 2, 2, 4, 25, true),
            (PlaneFragmentRowsAlong::N, 1, 1, 8, 8, true),
            (PlaneFragmentRowsAlong::M, 1, 1, 8, 8, false),
        ] {
            let mut dev = hw.clone();
            devices::features(&mut dev).memory_reinterpret = reinterpret;
            let lhs = StoredTensor::plain(zeros(&[m, k], F16));
            let tensors = MatmulTensors::new(&c, lhs, rhs.clone(), MatmulRowsKind::Whole)
                .expect("whole-row tensors");
            let settings = CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m, along_n, depth, 2, rows_along,
                ),
                cubes_per_worker: Some(NonZeroUsize::new(2).unwrap()),
            };
            let (bp, grid) = CubeShuffleMatmulRoutine::prepare(&dev, &tensors.problem(), &settings)
                .expect("cube shuffle prepares");
            assert_eq!(bp.widths.out, 8);
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let binding = tensors
                .bind(&bp, &bind_grid)
                .expect("cube shuffle binds")
                .map_out(|out| (out, Write::Replace));
            let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim, &dev);
            let operands_c = KernelOperands::register(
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
            let operands_e = KernelOperands::expand(&operands_c, &mut builder);
            let unbound_e = cubecl::prelude::ComptimeOption::<
                <cubecl::tile::launch::StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            >::expand(&unbound_c, &mut builder);
            let mut out_e = <Buffered as Destination>::Arg::<f16>::expand(&out_c, &mut builder);
            let aux_e = cubecl::prelude::ComptimeOptionExpand::None;
            let mut raw_out_e = cubecl::prelude::ComptimeOptionExpand::None;
            let part_e = Partitioning::expand(&part_c, &mut builder);
            let item = tensors.work_item();
            let elements = item.kernel_elements();
            let composed = bp.to_composition_blueprint(&item, bp.microkernel.resolved());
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
        }

        // 2. Expand `hypercube_shuffle_last_arrival_matmul_kernel` at `widths.out == 4`
        //    (Rows::M & Rows::N, `along_m ∈ {1, 2, 4}`, both zero-copy widened and packed fallback).
        for (rows_along, along_m, along_n, depth, m, reinterpret) in [
            (
                PlaneFragmentRowsAlong::M,
                1usize,
                1usize,
                8usize,
                1usize,
                true,
            ),
            (PlaneFragmentRowsAlong::M, 1, 2, 4, 8, true),
            (PlaneFragmentRowsAlong::M, 2, 2, 4, 25, true),
            (PlaneFragmentRowsAlong::N, 1, 1, 8, 8, true),
            (PlaneFragmentRowsAlong::N, 4, 1, 8, 25, true),
            (PlaneFragmentRowsAlong::M, 1, 1, 8, 8, false),
        ] {
            let mut dev = hw.clone();
            devices::features(&mut dev).memory_reinterpret = reinterpret;
            let lhs = StoredTensor::plain(zeros(&[m, k], F16));
            let probe = MatmulTensors::new(&c, lhs.clone(), rhs.clone(), MatmulRowsKind::Whole)
                .expect("whole-row tensors");
            let settings = HypercubeShuffleLastArrivalMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m, along_n, depth, 2, rows_along,
                ),
                cubes_per_worker: NonZeroUsize::new(2).unwrap(),
            };
            let req = HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(
                &dev,
                &probe.problem(),
                &settings,
            )
            .expect("workspace bytes");
            let ws = MatmulWorkspace::allocate(&c, req);
            let tensors = probe.with_workspace(ws);
            let (bp, grid) = HypercubeShuffleLastArrivalMatmulRoutine::prepare(
                &dev,
                &tensors.problem(),
                &settings,
            )
            .expect("hypercube shuffle prepares");
            assert_eq!(bp.widths.out, 4);
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let binding = tensors
                .bind(&bp, &bind_grid)
                .expect("hypercube shuffle binds")
                .map_out(|out| (out, Write::Replace));
            let extras = HypercubeShuffleLastArrivalMatmulRoutine::bind_extras(
                &tensors,
                &binding.launcher,
                &bp,
            )
            .expect("last arrival extras bind");
            let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim, &dev);
            let lhs_c = TileTensor::register(binding.lhs, &mut launcher);
            let rhs_c = TileTensor::register(binding.rhs, &mut launcher);
            let out_c = <Buffered as Destination>::Arg::<f16>::register(
                Buffered::arg(binding.out),
                &mut launcher,
            );
            let slots_c = TileTensor::register(extras.slots.arg(), &mut launcher);
            let arrivals_c = <[Atomic<u32>]>::register(extras.arrivals.into_arg(), &mut launcher);
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);
            let lhs_e = TileTensor::expand(&lhs_c, &mut builder);
            let rhs_e = TileTensor::expand(&rhs_c, &mut builder);
            let mut out_e = <Buffered as Destination>::Arg::<f16>::expand(&out_c, &mut builder);
            let mut slots_e = TileTensor::expand(&slots_c, &mut builder);
            let arrivals_e = <[Atomic<u32>]>::expand(&arrivals_c, &mut builder);
            let part_e = Partitioning::expand(&part_c, &mut builder);
            let item = tensors.work_item();
            let [sum, _, _, out_elem] = item.kernel_elements();
            hypercube_shuffle_last_arrival_matmul_kernel::expand::<f32, f16, Const<4>, Buffered>(
                &builder.scope,
                bp.widths.out,
                &lhs_e,
                &rhs_e,
                &mut out_e,
                &mut slots_e,
                &arrivals_e,
                part_e,
                bp.microkernel.resolved(),
                bp.microkernel.reads(&item),
                [sum, out_elem],
            );
        }
    }
}
