use super::super::blueprint::hypercube_blueprint;
use super::kernel::hypercube_last_arrival_matmul_kernel;
use crate::kernels::dense::routines::cube::{check_decoded_widths, estimate_in_blocks};
use crate::kernels::{
    CubeStagedMatmulRoutine, MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_HYPERCUBE_PACKED_LHS,
    MATMUL_PACKED_WALK_PAST_K, MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL,
    MATMUL_ZERO_EXTENT_UNSUPPORTED, MatmulBinding, MatmulBlueprint, MatmulLastArrivalBinding,
    MatmulOutput, MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem, MatmulTensors,
    MatmulView, MatmulWorkspaceBytes, MatmulWorkspaceCapacity,
};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Launcher, Space, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedNeighbours, CubeStagedWindowPlacement, MatmulCubeWrite,
};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMicrokernel, HypercubeStagedMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{KB, KI, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};
use std::borrow::Cow;

/// `out = lhs · rhs` with every tile's steps of `K` laid end to end and shared between a fixed
/// grid of cubes, one run each: a run may start inside one tile and end inside another,
/// and every run but the last holds the same number of steps, so no cube does more than its share
/// however the tiles divide the grid.
///
/// What a product with more output tiles than the device holds at once but not a whole number of
/// times over wants: one cube a tile leaves the device idle through the last round of tiles, where
/// a grid sized to the device's workers runs no such round. The grid is the device's
/// [`workers`](Hardware::workers) times a setting's count for every product of at least that many
/// tiles, so one kernel serves them all for an element and a layout.
///
/// A cube contracts its part of every tile its run touches with the cube microkernel, then hands
/// it on ([`LastArrival`](cubecl::tile::launch::LastArrival)). A tile it holds whole goes straight
/// into the output. A part of a tile several runs share goes into a slot of the sum's element, and
/// the last of them to arrive adds the parts in run order and hands the total on. No cube waits on
/// another, and the total is the same bits from run to run. Any number of runs may share a tile,
/// so a product of fewer tiles than the grid has cubes splits each tile between several. Declines
/// where one cube's stores do not reach another within a launch, and on a device that does not
/// say how many workers it has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeLastArrivalMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalMatmulRoutineSettings {
    /// What each cube runs over its part of a tile: a tile several runs share is a tile cut along
    /// `K` between them.
    pub microkernel: HypercubeStagedMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeLastArrivalMatmulRoutineSettings {
    /// The staged cube's own box, four cubes a worker. A product that wants this routine has more
    /// tiles than the device holds at once, which is the problem the staged cube's box is for, and
    /// four of its cubes are what a worker holding a thousand units runs at once, so the grid is
    /// one round.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedMicrokernelSettings::CUBE_BOX,
        cubes_per_worker: NonZeroUsize::new(4).unwrap(),
    };
}

impl core::fmt::Display for HypercubeLastArrivalMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "hypercube-last-arrival-matmul {} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}

/// The last-arrival routine's blueprint: how a stage its cubes' microkernel walks holds its cells,
/// as the cube routine's does.
pub type HypercubeLastArrivalMatmulRoutineBlueprint =
    MatmulBlueprint<HypercubeStagedMicrokernel, StageStorage>;

/// The word of shared memory each cube's last arrival learns its count in, beside its
/// microkernel's ([`LastArrival::hand_on`](cubecl::tile::launch::LastArrival::hand_on)).
const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

impl HypercubeLastArrivalMatmulRoutine {
    /// What it declines on a device that does not say how many workers it has, the count its grid
    /// is sized by.
    pub const UNSIZED: Decline = Decline::Unserved {
        why: "the last-arrival routine sizes its grid by the device's workers, which this device does not report",
    };

    /// Workspace bytes required by `settings` on `hw` for `problem`, or `None` if `settings` does
    /// not admit `problem` (even with an unbounded workspace).
    pub fn workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &HypercubeLastArrivalMatmulRoutineSettings,
    ) -> Option<MatmulWorkspaceBytes> {
        let probed = problem
            .clone()
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let (_, _, required) = Self::prepare_core(hw, &probed, settings).ok()?;
        Some(required)
    }

    /// Upper bound on workspace bytes across every setting [`HypercubeLastArrivalMatmulRoutine`]
    /// races on `hw` for `problem`, or `None` if no setting admits `problem`.
    pub fn max_workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        let settings = match problem.packings() != MatmulOperands::all(None) {
            true => Self::packed_settings(hw),
            false => Self::settings(hw),
        };
        let mut max: Option<MatmulWorkspaceBytes> = None;
        for setting in &settings {
            if let Some(bytes) = Self::workspace_bytes(hw, problem, setting) {
                max = Some(match max {
                    None => bytes,
                    Some(prev) => MatmulWorkspaceBytes {
                        partials_bytes: prev.partials_bytes.max(bytes.partials_bytes),
                        arrivals_bytes: prev.arrivals_bytes.max(bytes.arrivals_bytes),
                    },
                });
            }
        }
        max
    }

    /// The settings a product against a packed input races on `hw`: each box the units' cube
    /// staged routine races against one ([`CubeStagedMatmulRoutine::packed_settings`]) whose
    /// planes each drain their own tile, which is what a hypercube's cubes run, at one, two and
    /// four cubes a worker. None where the routine's own list is empty: on a
    /// device whose cubes do not meet within a launch, or that reports no workers.
    pub fn packed_settings(hw: &Hardware) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
        if HypercubeLastArrivalMatmulRoutine::settings(hw).is_empty() {
            return Vec::new();
        }
        CubeStagedMatmulRoutine::packed_settings(hw)
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|cube| cube.planes_along_k == NonZeroUsize::MIN)
            .flat_map(|cube| {
                Self::PACKED_CUBES_PER_WORKER.map(|cubes| {
                    HypercubeLastArrivalMatmulRoutineSettings {
                        microkernel: HypercubeStagedMicrokernelSettings { cube },
                        cubes_per_worker: NonZeroUsize::new(cubes).expect("a count of cubes"),
                    }
                })
            })
            .collect()
    }
}

impl HypercubeLastArrivalMatmulRoutine {
    /// `partitioning` with one cube's box stretched to its run of the line: the tiles' steps of
    /// the walk, end to end, shared between `cubes`, the longest run as one tile's contraction.
    /// The walk steps `K`, or its blocks in a block-split space, whose blocks a cube holds whole.
    pub(crate) fn one_run(partitioning: &MatmulPartitioning, cubes: usize) -> MatmulPartitioning {
        let space = partitioning.as_tile().space();
        let (boxes_m, boxes_n) = partitioning.cubes();
        let batches: usize = partitioning
            .batch_dimensions()
            .iter()
            .map(|&dimension| space.extent(dimension))
            .product();
        let tiles = boxes_m * boxes_n * batches;
        let walked = partitioning.dimensions_kind().walked();
        let cube = partitioning.cube_space().space;
        let depth = partitioning.stage().extent(walked);
        let line = tiles * cube.extent(walked).div_ceil(depth);
        let run = line.div_ceil(cubes) * depth;
        let extents: Vec<(Dimension, usize)> = cube
            .extents()
            .map(|(dimension, extent)| match dimension == walked {
                true => (dimension, run),
                false => (dimension, extent),
            })
            .collect();
        MatmulPartitioning::new(
            partitioning.as_tile().clone(),
            Space::new(&extents),
            partitioning.batch_dimensions().to_vec(),
            partitioning.rows_kind(),
        )
    }
}

impl HypercubeLastArrivalMatmulRoutine {
    /// Cubes a worker the settings against a packed input race.
    const PACKED_CUBES_PER_WORKER: [usize; 3] = [1, 2, 4];

    /// The cubes its grid holds on `hw` at `settings`, or [`UNSIZED`](Self::UNSIZED) on a device
    /// that does not say how many workers it has.
    fn cubes(
        hw: &Hardware,
        settings: &HypercubeLastArrivalMatmulRoutineSettings,
    ) -> Result<NonZeroUsize, Decline> {
        let workers = hw
            .workers()
            .and_then(|workers| NonZeroUsize::new(workers as usize))
            .ok_or(Self::UNSIZED)?;
        Ok(workers.saturating_mul(settings.cubes_per_worker))
    }

    /// Required scratch buffer sizes for `partitioning` over `problem` (and its optional block
    /// split `blocks`).
    fn required_workspace_bytes(
        problem: &MatmulRoutineProblem,
        blocks: Option<&MatmulBlocks>,
        partitioning: &MatmulPartitioning,
    ) -> MatmulWorkspaceBytes {
        let output: Vec<Dimension> = match blocks {
            None => vec![M, N],
            Some(blocks) => blocks
                .restated_dims(M, N, 1)
                .into_iter()
                .map(|(dimension, _, _)| dimension)
                .collect(),
        };
        let dimensions: Vec<Dimension> = partitioning
            .batch_dimensions()
            .iter()
            .copied()
            .chain(output)
            .collect();
        let tile_part = partitioning.as_tile();
        let slots_elems: u64 = tile_part
            .arrival_slots(&dimensions)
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
        settings: &HypercubeLastArrivalMatmulRoutineSettings,
    ) -> Result<
        (
            HypercubeLastArrivalMatmulRoutineBlueprint,
            Grid,
            MatmulWorkspaceBytes,
        ),
        Decline,
    > {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        if problem.stated_rows == 0
            || problem.n == 0
            || problem.k == 0
            || problem.batches.contains(&0)
        {
            return Err(MATMUL_ZERO_EXTENT_UNSUPPORTED);
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(MATMUL_ATOMIC_U32_UNSUPPORTED);
        }
        let item = |problem| {
            let view = MatmulView::new(problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)?;
            let item = view.work_item();
            if item
                .blocks
                .is_some_and(|blocks| blocks.packings.lhs.is_some())
            {
                return Err(MATMUL_HYPERCUBE_PACKED_LHS);
            }
            let microkernel = HypercubeStagedMicrokernel::best(hw, &item, &settings.microkernel)?;
            Ok((view, item, microkernel))
        };
        // The problem its microkernel plans on, every packed input read as it reads it: placed
        // again only where that re-read it.
        let stated = item(problem)?;
        let read = problem.read_as(stated.2.planned_space());
        let problem: &MatmulRoutineProblem = &read;
        let (view, item, mut microkernel) = match read {
            Cow::Borrowed(_) => stated,
            Cow::Owned(_) => item(problem)?,
        };
        microkernel.cube.fill = CubeStagedFill::on(hw);
        problem.check_block_scales(
            microkernel.block_scales(),
            microkernel.cube.fill.engine == cubecl::tile::launch::CopyEngine::Tma,
        )?;
        if microkernel.cube.decoded().is_some() {
            view.check_reads(hw)?;
        }
        let target = Self::cubes(hw, settings)?;
        // Against packed inputs each cube contracts them as its microkernel reads them, over the
        // block-split space, its share of the walk whole blocks of `K`.
        let dimensions = [item.dimensions.m, item.dimensions.n];
        // A cube walks the boxes its run touches in turn, its stages live across them, so the
        // windows its fragments bounce through into its slot open beside the stages, as does the
        // word its last arrival learns its count in: its ring leaves room for both.
        let neighbours = CubeStagedNeighbours {
            windows: CubeStagedWindowPlacement::BesideStages,
            routine_bytes: ARRIVAL_SLOT_BYTES,
        };
        let resolved = microkernel.cube.resolve(
            hw,
            &microkernel.cube.contracted(&item),
            item.packings(),
            &view
                .shared_partitioning(microkernel.cube.tiling(), &dimensions, target)
                .cube_space(),
            neighbours,
        )?;
        let partitioning =
            view.shared_partitioning(resolved.microkernel.launch_tiling(), &dimensions, target);
        let past_k = || {
            [KB, KI]
                .into_iter()
                .any(|dimension| partitioning.as_tile().overhangs(dimension))
        };
        if item.blocks.is_some() && past_k() {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }
        let storage = resolved.storage;
        check_decoded_widths(&resolved.microkernel, problem, &item, &storage)?;
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let microkernel = HypercubeStagedMicrokernel {
            cube: resolved.microkernel,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let required = Self::required_workspace_bytes(problem, item.blocks.as_ref(), &partitioning);
        let Some(workspace) = problem.workspace else {
            return Err(MATMUL_WORKSPACE_REQUIRED);
        };
        if !workspace.fits(required) {
            return Err(MATMUL_WORKSPACE_TOO_SMALL);
        }
        let blueprint = hypercube_blueprint(
            hw,
            problem,
            &item,
            microkernel,
            partitioning,
            storage,
            workspace.partials_start_bytes,
        );
        Ok((blueprint, grid, required))
    }
}

impl Routine for HypercubeLastArrivalMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = HypercubeStagedMicrokernel;
    type Settings = HypercubeLastArrivalMatmulRoutineSettings;
    type Blueprint = HypercubeLastArrivalMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// A star off the default: one and two cubes a worker, a second stage in flight, and the
    /// staged cube's box two instruction steps of `K` a stage, both boxes its microkernel lists
    /// ([`HypercubeStagedMicrokernel::settings`]); then the default's box with a second stage in
    /// flight on two and four cubes a worker. Nothing where one
    /// cube's stores do not reach another within a launch, or where the device does not say how
    /// many workers it has, where every one of them declines.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !hw.properties.features.device_memory_scope || hw.workers().is_none() {
            return Vec::new();
        }
        let lead = Self::Settings::DEFAULT;
        let counts = [1, 2].map(|cubes| Self::Settings {
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
            ..lead
        });
        let boxes = [
            HypercubeStagedMicrokernelSettings::CUBE_BOX.pipelined(Pipelining::DOUBLE),
            HypercubeStagedMicrokernelSettings::CUBE_BOX_DEEP,
        ]
        .map(|microkernel| Self::Settings {
            microkernel,
            ..lead
        });
        let prefetched = [2, 4].map(|cubes| Self::Settings {
            microkernel: lead.microkernel.pipelined(Pipelining::DOUBLE),
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
        });
        [lead]
            .into_iter()
            .chain(counts)
            .chain(boxes)
            .chain(prefetched)
            .collect()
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

    /// Nothing of its own: it only distributes the cubes, and their microkernel makes every
    /// access.
    fn vectorize(
        microkernel: &HypercubeStagedMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        assert_eq!(
            partitioning.as_tile().fillers() as usize,
            microkernel.cube.fill.filling_planes,
            "a cube is launched over its launch tiling, beside the planes its fill sets aside"
        );
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Its cubes' microkernel's, over one cube's run as if it were one tile's contraction: a run
    /// reads as many steps of the operands as that, whichever tiles they lie in, and drains once
    /// for each tile it touches, which is at most one more. The launch zeroing the arrival counters
    /// is the launch's, outside the kernel's estimate. Over a block-split space, the cube staged
    /// routines' staging and planes' work, over the run's blocks of `K`, with the same carry.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &HypercubeLastArrivalMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let cubes = grid.cubes().expect("a static grid");
        let run = Self::one_run(&blueprint.partitioning, cubes as usize);
        let run_space = run.cube_space().space;
        let item = MatmulView::new(problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        match item.blocks {
            None => {
                blueprint
                    .microkernel
                    .estimate(&item, &run.cube_space(), grid.planes(), estimate)
            }
            Some(_) => {
                estimate_in_blocks(
                    problem,
                    &item,
                    &blueprint.microkernel.cube,
                    &run,
                    run_space.along(KB) * run_space.along(KI),
                    grid,
                    estimate,
                );
                blueprint
                    .microkernel
                    .count_carry(&item, run.cells() as u64, estimate);
            }
        }
    }

    /// A plane is as many units as its instruction runs on. The grid is the device's workers times
    /// the setting's count, and each cube resolves its microkernel merging the output by the last
    /// arrival. The slots hold the sum's element and the merge copies one into the output line for
    /// line, so the output is no wider than a line of the sum. Requires a caller-owned workspace
    /// sized to at least [`workspace_bytes`](Self::workspace_bytes).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let (blueprint, grid, _) = Self::prepare_core(hw, problem, settings)?;
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<HypercubeStagedMicrokernel, StageStorage> for HypercubeLastArrivalMatmulRoutine {
    /// Its cubes own a box of the rows together.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    const WRITE: MatmulCubeWrite = MatmulCubeWrite::LastArrival;

    /// The slots the cubes sharing a box park their parts in, and their arrival counters.
    type Extras = MatmulLastArrivalBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &HypercubeLastArrivalMatmulRoutineBlueprint,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        tensors.bind_last_arrival(blueprint, launcher)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        merge: MatmulLastArrivalBinding,
        blueprint: HypercubeLastArrivalMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        // The elements its cubes contract: packed inputs a fill decodes at the element they decode
        // into, ones read as stored at the element their values name.
        let elements = blueprint
            .microkernel
            .cube
            .contracted(&tensors.work_item())
            .kernel_elements();
        let out_width = blueprint.widths.out;
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes of
        // a tile the problem's edge cuts short; the kernel indexes no buffer but through its tiles
        // and the arrival counter of each tile its run touches. Its shared memory is sized by the
        // planes of the grid it launches on: the stage fill counts `grid.launch.cube_dim`'s units,
        // the scratch windows `grid.planes()`. The counters arrive holding zero.
        unsafe {
            hypercube_last_arrival_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                out_width,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                merge.slots.arg(),
                merge.arrivals,
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                blueprint.shared_memory,
                elements,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
    use cubecl::ir::{ElemType, FloatKind, FragmentPositions, MmaLanes};
    use cubecl::tile::space::ComputeScope;
    use cubek_microkernel::matmul::MatmulLayout;
    use cubek_microkernel::matmul::cube::CubeStagedMicrokernelSettings;
    use cubek_microkernel::matmul::plane::PlaneFragmentMicrokernelSettings;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn offering(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            hw,
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// A setting asking for the plane group MMA declines, on a device and product it runs on: the
    /// hypercube's cubes fill their stages by their units, which never land the swizzled rows its
    /// descriptors read.
    #[test]
    fn declines_the_plane_group_mma() {
        use cubecl::features::{WgmmaConfig, WgmmaElems};
        use cubecl::tile::stage::Pipelining;

        let hw = devices::offering_wgmma(
            offering(devices::h100()),
            [WgmmaConfig {
                elems: WgmmaElems {
                    a: F16,
                    b: F16,
                    cd: ElemType::Float(FloatKind::F32),
                },
                m: 64,
                n_granularity: 8,
                n_max: 256,
                k: 16,
            }],
        );
        let problem = MatmulRoutineProblem::dense(128, 256, 512, F16)
            .laid(MatmulOperand::Rhs, MatmulLayout::Col);
        let lead = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        let cube = lead.microkernel.cube;
        let mut settings = lead;
        settings.microkernel.cube = CubeStagedMicrokernelSettings {
            plane: PlaneFragmentMicrokernelSettings {
                along_m: NonZeroUsize::MIN,
                along_n: NonZeroUsize::new(16).unwrap(),
                depth: NonZeroUsize::new(4).unwrap(),
                holder: ComputeScope::MMA_PLANE_GROUP,
                ..cube.plane
            },
            pipelining: Pipelining::DOUBLE,
            ..cube
        };
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings);
        assert!(
            matches!(declined, Err(Decline::Unserved { .. })),
            "{settings}: {declined:?}"
        );
    }

    /// Every setting it lists prepares, on a ragged problem, on an integrated part and on an
    /// `H100`, devices where one cube's stores reach another within a launch; its cubes walk the
    /// stage the placement states.
    #[test]
    fn every_setting_prepares_where_cubes_meet() {
        let problem = MatmulRoutineProblem::dense(37, 29, 300, F16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        for hw in [devices::strix_halo(), devices::h100()].map(offering) {
            for settings in HypercubeLastArrivalMatmulRoutine::settings(&hw) {
                let (blueprint, _) =
                    HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                        .unwrap_or_else(|decline| panic!("{settings}: {decline:?}"));
                let partitioning = &blueprint.partitioning;
                assert_eq!(
                    blueprint.microkernel.cube.stage(&partitioning.cube_space()),
                    partitioning.stage(),
                    "{settings}"
                );
            }
        }
    }

    /// Where one cube's stores do not reach another within a launch, which is how its cubes meet,
    /// it declines with the reason its microkernel names; where the device does not say how many
    /// workers it has, with its own.
    #[test]
    fn declines_where_cubes_cannot_meet_or_the_grid_has_no_size() {
        let problem = MatmulRoutineProblem::dense(64, 64, 512, F16);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        let isolated = {
            let mut hw = offering(devices::strix_halo());
            devices::features(&mut hw).device_memory_scope = false;
            hw
        };
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&isolated, &problem, &settings);
        assert!(
            matches!(
                declined,
                Err(Decline::Unserved {
                    why: HypercubeStagedMicrokernel::DECLINE
                })
            ),
            "{declined:?}"
        );
        let uncounted = {
            let mut hw = offering(devices::strix_halo());
            devices::topology(&mut hw).num_streaming_multiprocessors = None;
            hw
        };
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&uncounted, &problem, &settings);
        assert!(
            matches!(declined, Err(HypercubeLastArrivalMatmulRoutine::UNSIZED)),
            "{declined:?}"
        );
    }

    /// The grid is the device's workers times the setting's count, whatever the product: forty
    /// workers at four a worker spawn a hundred and sixty cubes for a product of fewer tiles, of as
    /// many and of many more, and each cube's box holds the whole of `K`.
    #[test]
    fn the_grid_is_the_devices_whatever_the_product() {
        let hw = offering(devices::strix_halo());
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        for (m, n, k) in [(159 * 128, 256, 512), (2560, 2048, 256), (2048, 4096, 1024)] {
            let problem = MatmulRoutineProblem::dense(m, n, k, F16)
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let (blueprint, grid) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                    .expect("the routine runs here");
            assert_eq!(grid.cubes(), Some(160), "{m}x{n}x{k}");
            assert_eq!(
                blueprint.partitioning.cube_space().extent(K),
                k,
                "{m}x{n}x{k}"
            );
        }
    }

    /// A cube is estimated by its run of the line, whichever tiles it lies in: `4096 × 2048 × 1024`
    /// in the default's `128 × 256` boxes, sixteen of `K` a stage, is two hundred and fifty-six
    /// boxes of sixty-four stages, which a hundred and sixty cubes share in runs of a hundred and
    /// three stages.
    #[test]
    fn a_cube_is_estimated_by_its_run() {
        let hw = offering(devices::strix_halo());
        let problem = MatmulRoutineProblem::dense(4096, 2048, 1024, F16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let (blueprint, grid) = HypercubeLastArrivalMatmulRoutine::prepare(
            &hw,
            &problem,
            &HypercubeLastArrivalMatmulRoutineSettings::DEFAULT,
        )
        .expect("the routine runs here");
        let partitioning = &blueprint.partitioning;
        let cube = partitioning.cube_space().space;
        assert_eq!((cube.extent(M), cube.extent(N)), (128, 256));
        assert_eq!(partitioning.stage().extent(K), 16);
        let run = HypercubeLastArrivalMatmulRoutine::one_run(partitioning, 160)
            .cube_space()
            .space;
        assert_eq!(grid.cubes(), Some(160));
        assert_eq!(
            (run.extent(M), run.extent(N), run.extent(K)),
            (128, 256, 103 * 16)
        );
    }

    /// `hw` with its target's lanes placed as `lanes` places them, its fragments' cells stated or
    /// hidden as `stated` says.
    fn holding(mut hw: Hardware, lanes: MmaLanes, stated: FragmentPositions) -> Hardware {
        let mut target = (*hw.target).clone();
        target.mma.lanes = lanes;
        target.mma.fragment_positions = stated;
        hw.target = std::sync::Arc::new(target);
        hw
    }

    /// The slots the cubes merge in, and the output, are as wide as the lines the tile writes the
    /// `f32` sum in: where the target hides its fragments' cells, which bounce; where a lane holds
    /// eight cells of a row, as on RDNA4; and where each lane holds a column, as on RDNA3, whose
    /// lines the tile regroups across lanes. A target whose lanes are unstated writes one cell a
    /// line.
    #[test]
    fn the_output_is_as_wide_as_the_lines_its_lanes_write() {
        use FragmentPositions::{AsElementPositions, Hidden};
        let rdna3 = MmaLanes::Amd(AmdMatrixCore::Wmma(AmdWmma::Rdna3));
        let rdna4 = MmaLanes::Amd(AmdMatrixCore::Wmma(AmdWmma::Rdna4));
        let problem = MatmulRoutineProblem::dense(256, 4096, 4096, F16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        for (name, lanes, stated, width) in [
            ("hidden", rdna3, Hidden, 4),
            ("rdna4", rdna4, AsElementPositions, 4),
            ("rdna3", rdna3, AsElementPositions, 4),
            ("unstated", MmaLanes::Unstated, AsElementPositions, 1),
        ] {
            let hw = holding(offering(devices::strix_halo()), lanes, stated);
            let (blueprint, _) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                    .expect("the routine runs here");
            assert_eq!(blueprint.widths.out, width, "{name}");
        }
    }

    /// A cube walking the boxes its run touches holds the word its last arrival learns its count
    /// in, and the windows its fragments bounce through, beside its stages: its ring is laid out
    /// in the room left beside them, so the shared memory its prepare counts is every byte of it.
    /// The four by two box on two by two planes, four steps a stage and two in flight, against an
    /// NVFP4 weight it decodes into its stages, counts a stage at 36864 bytes; two do not fit the
    /// 64 KiB device beside the word and the windows, so the stage waiting behind the contracted
    /// one is held in registers behind one slot.
    #[test]
    fn its_ring_is_laid_out_in_the_room_left_beside_its_arrival_word() {
        use cubek_microkernel::matmul::MatmulOperands;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;

        let hw = offering(devices::strix_halo());
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            128,
            128,
            2048,
            F16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let item = MatmulView::new(&problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)
            .expect("the packed view builds")
            .work_item();
        let name = "hypercube-last-arrival-matmul units=4x2x1 planes=2x2 scratch=none \
                    stages_in_flight=2 stage_steps=4 cubes_per_worker=1";
        let settings = HypercubeLastArrivalMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .find(|settings| settings.to_string() == name)
            .expect("the box is listed against a packed weight");
        let (blueprint, grid) =
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the box prepares");
        let room = blueprint
            .microkernel
            .cube
            .room
            .expect("a prepared cube is resolved");
        let beside = hw.shared_memory_budget() - room.budget_bytes;
        assert!(beside >= ARRIVAL_SLOT_BYTES, "{beside}");
        assert_eq!(room.stage_bytes, 36864);
        let ring = blueprint
            .microkernel
            .cube
            .estimated_ring(&item, &blueprint.partitioning.stage());
        assert_eq!((ring.slot_count, ring.held), (1, true));
        assert_eq!(grid.shared_memory, room.stage_bytes + beside);
    }

    /// On a device whose copy engine fills copied stages directly (so waiting stages cannot be
    /// held in registers and every stage in flight takes a shared-memory slot), a multi-stage
    /// setting whose slots exceed the device's shared memory declines in `prepare` rather than
    /// overflowing at launch.
    #[test]
    fn declines_past_shared_memory_under_copy_async() {
        use cubek_microkernel::matmul::MatmulOperands;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;

        let bf16 = ElemType::Float(FloatKind::BF16);
        let mut hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: bf16,
                b_type: bf16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        devices::topology(&mut hw).max_shared_memory_size = 101_376;
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            512,
            5120,
            4096,
            bf16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let name = "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 scratch=none \
                    stages_in_flight=3 stage_steps=4 cubes_per_worker=1";
        let settings = HypercubeLastArrivalMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .find(|settings| settings.to_string() == name)
            .expect("the box is listed against a packed weight");
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings);
        assert!(
            matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
            "expected SharedMemoryPastDevice, got {declined:?}"
        );
    }

    /// Requires caller-owned workspace sized to at least `workspace_bytes`, declines zero extents,
    /// declines missing global `Atomic<u32>`, and declines multi-role weights.
    #[test]
    fn validates_workspace_zero_extents_atomics_and_roles() {
        use cubek_std::layout::ColumnRoles;

        let hw = offering(devices::strix_halo());
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        let base = MatmulRoutineProblem::dense(256, 256, 512, F16);

        assert_eq!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &base, &settings).unwrap_err(),
            MATMUL_WORKSPACE_REQUIRED
        );

        let bytes = HypercubeLastArrivalMatmulRoutine::workspace_bytes(&hw, &base, &settings)
            .expect("workspace_bytes should succeed");
        assert!(bytes.partials_bytes > 0 && bytes.arrivals_bytes > 0);

        let exact = base
            .clone()
            .with_workspace(MatmulWorkspaceCapacity::from_bytes(bytes));
        assert!(HypercubeLastArrivalMatmulRoutine::prepare(&hw, &exact, &settings).is_ok());

        let too_small = base.clone().with_workspace(MatmulWorkspaceCapacity {
            partials_bytes: bytes.partials_bytes - 1,
            arrivals_bytes: bytes.arrivals_bytes,
            partials_start_bytes: 0,
        });
        assert_eq!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &too_small, &settings).unwrap_err(),
            MATMUL_WORKSPACE_TOO_SMALL
        );

        for (m, n, k) in [(0, 64, 64), (64, 0, 64), (64, 64, 0)] {
            let zero = MatmulRoutineProblem::dense(m, n, k, F16)
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            assert_eq!(
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &zero, &settings).unwrap_err(),
                MATMUL_ZERO_EXTENT_UNSUPPORTED
            );
        }

        let mut no_atomics = hw.clone();
        devices::features(&mut no_atomics).types.atomic.clear();
        assert_eq!(
            HypercubeLastArrivalMatmulRoutine::prepare(&no_atomics, &exact, &settings).unwrap_err(),
            MATMUL_ATOMIC_U32_UNSUPPORTED
        );

        let paired = exact.in_roles(ColumnRoles::Pairs);
        assert!(matches!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &paired, &settings),
            Err(Decline::Unserved { .. })
        ));
    }
}
