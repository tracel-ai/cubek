use super::super::blueprint::hypercube_blueprint;
use crate::kernels::dense::routines::cube::{
    StagedShape, bind_tma_inputs_for, block_scaled_hypercube_settings, check_decoded_widths,
    check_tma_fill, first_served_block_scaled_hypercube_settings,
};
use crate::kernels::{
    CubeStagedMatmulRoutine, MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED,
    MatmulBinding, MatmulBlueprint, MatmulLastArrivalBinding, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView, MatmulWorkspaceBytes,
    MatmulWorkspaceCapacity,
};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{CopyEngine, Decline, DestinationLaunch, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Launcher, Space, StageStorage, TileTensorLaunch};
use cubek_compose::{
    CompositionBlueprint, ContractMicrokernel, KernelOperandsLaunch, hypercube_composition_kernel,
};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedNeighbours, CubeStagedWindowPlacement, MatmulCubeWrite,
};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMatmulMicrokernel, HypercubeStagedMatmulMicrokernelSettings,
    HypercubeStagedMatmulResolved,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{KB, KI, M, N};
use cubek_std::microkernel::{CubeStaging, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};
use cubek_std::scope::Scope;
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
    pub microkernel: HypercubeStagedMatmulMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeLastArrivalMatmulRoutineSettings {
    /// The staged cube's own box, four cubes a worker. A product that wants this routine has more
    /// tiles than the device holds at once, which is the problem the staged cube's box is for, and
    /// four of its cubes are what a worker holding a thousand units runs at once, so the grid is
    /// one round.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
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
    MatmulBlueprint<HypercubeStagedMatmulMicrokernel, HypercubeLastArrivalMatmulRoutineWalk>;

/// What a hypercube last-arrival kernel walks, as its microkernel's resolution settled it
/// ([`HypercubeStagedMatmulResolution`](cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolution)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HypercubeLastArrivalMatmulRoutineWalk {
    /// The walk each cube runs over its part of a box.
    pub walk: HypercubeStagedMatmulResolved,
    /// How a stage the walk holds lays its cells out.
    pub storage: StageStorage,
}

/// What a hypercube last-arrival kernel binds beside its operands: optional TMA descriptors when
/// the TMA engine fills its stages, and the slots and arrival counters cubes merge through.
pub struct HypercubeLastArrivalBinding {
    /// The lhs's and rhs's tensor maps the TMA engine fills stages from, where it fills them.
    pub inputs: Option<(TileTensorLaunch, TileTensorLaunch)>,
    /// The slots and arrival counters cubes sharing boxes along `K` merge through.
    pub merge: MatmulLastArrivalBinding,
}

/// The word of shared memory each cube's last arrival learns its count in, beside its
/// microkernel's ([`LastArrival::hand_on`](cubecl::tile::launch::LastArrival::hand_on)).
const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

impl HypercubeLastArrivalMatmulRoutine {
    /// What it declines on a device that does not say how many workers it has, the count its grid
    /// is sized by.
    pub const UNSIZED: Decline = Decline::CardLacks {
        why: "the last-arrival routine sizes its grid by the device's workers, which this device does not report",
    };

    /// Whether its cubes can meet on `hw`: one cube's stores reach another within a launch, and
    /// the device says it has at least one worker, the count its grid is sized by. Where not,
    /// every setting declines, so none is listed.
    pub fn runs_on(hw: &Hardware) -> bool {
        hw.properties.features.device_memory_scope
            && hw.workers().is_some_and(|workers| workers > 0)
    }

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
        let mut settings = match problem.packings() != MatmulOperands::all(None) {
            true => Self::packed_settings(hw),
            false => Self::settings(hw),
        };
        if problem.packings().lhs.is_some() && problem.packings().rhs.is_some() {
            settings.extend(Self::block_scaled_settings(hw));
        }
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
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let mut cubes = Vec::new();
        for cube in CubeStagedMatmulRoutine::packed_settings(hw)
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|cube| cube.planes_along_k == NonZeroUsize::MIN)
        {
            if !cubes.contains(&cube) {
                cubes.push(cube);
            }
        }
        cubes
            .into_iter()
            .flat_map(|cube| {
                Self::PACKED_CUBES_PER_WORKER.map(|cubes| {
                    HypercubeLastArrivalMatmulRoutineSettings {
                        microkernel: HypercubeStagedMatmulMicrokernelSettings { cube },
                        cubes_per_worker: NonZeroUsize::new(cubes).expect("a count of cubes"),
                    }
                })
            })
            .collect()
    }
    /// Few-row split-K settings against a packed input on `hw`: each non-K-split compact box from
    /// [`CubeStagedMatmulRoutine::packed_one_step_settings`] shared across `[2, 4]` cubes per
    /// worker so narrow projections (`N = 2560`, `K = 9216`) at `M = 8` or `M = 16` saturate every
    /// compute unit.
    pub fn packed_one_step_settings(
        hw: &Hardware,
    ) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let supports_multi_stage = CubeStagedMatmulRoutine::supports_multi_stage(hw);
        let mut cubes = Vec::new();
        for cube in CubeStagedMatmulRoutine::packed_one_step_settings()
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|cube| {
                cube.planes_along_k == NonZeroUsize::MIN
                    && (supports_multi_stage || cube.pipelining == Pipelining::SINGLE)
            })
        {
            if !cubes.contains(&cube) {
                cubes.push(cube);
            }
        }
        cubes
            .into_iter()
            .flat_map(|cube| {
                [2usize, 4].map(|cubes| HypercubeLastArrivalMatmulRoutineSettings {
                    microkernel: HypercubeStagedMatmulMicrokernelSettings { cube },
                    cubes_per_worker: NonZeroUsize::new(cubes).expect("a count of cubes"),
                })
            })
            .collect()
    }

    /// Decode and small-batch split-K block-scaled settings for `hw`, spanning `1`, `2`, and `4`
    /// instruction-`M` steps (`16×N`, `32×N`, and `64×N` on 16-row block-scaled instructions) with
    /// one-step-deep `K` stages. Narrow projections at low row counts have fewer output boxes than
    /// hardware workers, so sharing each box's `K` across a worker-sized grid keeps the device
    /// busy, while the 4-step boxes cover up to 64 rows in one box along `M` at one and two cubes
    /// a worker to balance shared-memory occupancy and merge overhead.
    ///
    /// # Guarantees
    ///
    /// - Returns an empty list when `!hw.bulk_tensor_copy()`, when cubes cannot meet within a
    ///   launch or `hw` reports no workers, or when `hw` offers no supported block-scaled MMA
    ///   instruction.
    /// - Returns no duplicate settings.
    /// - Every returned setting prepares on `hw` within its shared-memory (including arrival-slot
    ///   storage) and register budgets.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
        if !hw.bulk_tensor_copy() || !Self::runs_on(hw) {
            return Vec::new();
        }
        let mut listed = block_scaled_hypercube_settings(
            hw,
            &Self::BLOCK_SCALED_LOW_M_SHAPES,
            &Self::BLOCK_SCALED_CUBES_PER_WORKER,
        );
        for setting in block_scaled_hypercube_settings(
            hw,
            &Self::BLOCK_SCALED_COMPACT_TALL_SHAPES,
            &Self::BLOCK_SCALED_COMPACT_TALL_CUBES_PER_WORKER,
        )
        .into_iter()
        .chain(block_scaled_hypercube_settings(
            hw,
            &Self::BLOCK_SCALED_TALL_SHAPES,
            &Self::BLOCK_SCALED_TALL_CUBES_PER_WORKER,
        ))
        .chain(block_scaled_hypercube_settings(
            hw,
            &Self::BLOCK_SCALED_WIDE_SHAPES,
            &Self::BLOCK_SCALED_WIDE_CUBES_PER_WORKER,
        )) {
            if !listed.contains(&setting) {
                listed.push(setting);
            }
        }
        listed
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

    /// Staged shapes for 1- and 2-step-`M` (`16×N` and `32×N` on 16-row instructions)
    /// block-scaled split-K settings, each using one plane along `M`.
    const BLOCK_SCALED_LOW_M_SHAPES: [StagedShape; 7] = [
        StagedShape {
            steps: (1, 2, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (1, 1, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (1, 1, 1),
            planes: (1, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (1, 4, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (2, 2, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 1, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 4, 1),
            planes: (1, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
    ];

    /// Compact 4-plane `64×16` and `64×32` block-scaled split-K shapes raced at higher
    /// cubes-per-worker counts for SM occupancy.
    const BLOCK_SCALED_COMPACT_TALL_SHAPES: [StagedShape; 2] = [
        StagedShape {
            steps: (2, 1, 1),
            planes: (2, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 2, 1),
            planes: (2, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
    ];

    /// Staged shapes for medium and tall (`32×128`, `64×N`, `128×64` on 16-row instructions)
    /// block-scaled split-K settings raced at one and two cubes per worker.
    const BLOCK_SCALED_TALL_SHAPES: [StagedShape; 9] = [
        StagedShape {
            steps: (2, 2, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (2, 1, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 4, 1),
            planes: (2, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 2, 1),
            planes: (2, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (1, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (4, 2, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (2, 4, 1),
            planes: (4, 2),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (2, 8, 1),
            planes: (2, 2),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
    ];

    /// Staged shapes for wide and deep-ring (`32×128`, `64×128`, `128×128` on 16-row
    /// instructions) block-scaled split-K settings raced at one cube per worker.
    const BLOCK_SCALED_WIDE_SHAPES: [StagedShape; 6] = [
        StagedShape {
            steps: (1, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (4, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (4, 4, 1),
            planes: (2, 4),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
        StagedShape {
            steps: (2, 8, 1),
            planes: (4, 2),
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        },
        StagedShape {
            steps: (2, 8, 1),
            planes: (4, 2),
            planes_along_k: 1,
            pipelining: Pipelining::QUAD,
        },
    ];

    /// Cubes a worker the 1- and 2-step-`M` (`16×N` and `32×N` on 16-row instructions)
    /// block-scaled split-K settings race.
    const BLOCK_SCALED_CUBES_PER_WORKER: [usize; 2] = [4, 2];

    /// Cubes a worker the compact 4-plane `64×N` block-scaled split-K settings race.
    const BLOCK_SCALED_COMPACT_TALL_CUBES_PER_WORKER: [usize; 2] = [4, 2];

    /// Cubes a worker the medium and tall block-scaled split-K settings race.
    const BLOCK_SCALED_TALL_CUBES_PER_WORKER: [usize; 2] = [2, 1];

    /// Cubes a worker the wide and deep-ring block-scaled split-K settings race.
    const BLOCK_SCALED_WIDE_CUBES_PER_WORKER: [usize; 1] = [1];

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

    #[inline(never)]
    fn pick_filled(
        hw: &Hardware,
        item: &cubek_microkernel::matmul::MatmulWorkItem,
        settings: &HypercubeStagedMatmulMicrokernelSettings,
        fill: CubeStagedFill,
    ) -> Result<HypercubeStagedMatmulMicrokernel, Decline> {
        HypercubeStagedMatmulMicrokernel::admits(item)?;
        let landed = fill.engine == CopyEngine::Tma;
        HypercubeStagedMatmulMicrokernel::candidates(hw, item, settings)
            .filter(|candidate| {
                !landed || item.blocks.is_some() || candidate.cube().decoded().is_none()
            })
            .find_map(|candidate| candidate.with_fill(fill.engine).summed(hw, item))
            .ok_or_else(|| HypercubeStagedMatmulMicrokernel::refusal(hw, item, settings))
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
        CubeStagedMatmulRoutine::prepare_landed_first(hw, &settings.microkernel.cube, |fill| {
            Self::prepare_filled_core(hw, problem, settings, fill)
        })
    }

    fn prepare_filled_core(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &HypercubeLastArrivalMatmulRoutineSettings,
        fill: CubeStagedFill,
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
        let item = |problem| -> Result<_, Decline> {
            let view = MatmulView::new(problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)?;
            let item = view.work_item();
            let microkernel = Self::pick_filled(hw, &item, &settings.microkernel, fill)?;
            Ok((view, item, microkernel))
        };
        // The problem its microkernel plans on, every packed input read as it reads it: placed
        // again only where that re-read it.
        let stated = item(problem)?;
        let read = problem.read_as(stated.2.statement().planned_space);
        let problem: &MatmulRoutineProblem = &read;
        let (view, item, microkernel) = match read {
            Cow::Borrowed(_) => stated,
            Cow::Owned(_) => item(problem)?,
        };
        let by_tma = fill.engine == CopyEngine::Tma;
        let block_scales =
            problem.block_scales_for(microkernel.statement().block_scales, by_tma)?;
        if microkernel.cube().decoded().is_some() {
            view.check_reads(hw)?;
        }
        if microkernel.cube().plane().instruction().block_scaled() {
            CubeStagedMatmulRoutine::check_block_scaled_step(
                hw,
                &item.packings(),
                microkernel.cube().plane(),
                by_tma,
            )?;
        }
        let target = Self::cubes(hw, settings)?;
        let dimensions = [item.dimensions.m, item.dimensions.n];
        let cube_space = view
            .shared_partitioning(microkernel.cube().statement().tiling, &dimensions, target)
            .cube_space();
        let contracted = microkernel.cube().contracted(&item);
        let neighbours = CubeStagedNeighbours {
            windows: CubeStagedWindowPlacement::BesideStages,
            routine_bytes: ARRIVAL_SLOT_BYTES,
        };
        let resolved =
            microkernel.resolve(hw, &contracted, item.packings(), &cube_space, neighbours)?;
        if by_tma {
            check_tma_fill(
                hw,
                problem,
                &contracted,
                &cube_space,
                resolved.microkernel.cube(),
            )?;
        }
        let partitioning = view.shared_partitioning(
            resolved.microkernel.cube().launch_tiling(),
            &dimensions,
            target,
        );
        let past_k = || {
            [KB, KI]
                .into_iter()
                .any(|dimension| partitioning.as_tile().overhangs(dimension))
        };
        if item.blocks.is_some() && past_k() {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }
        check_decoded_widths(
            resolved.microkernel.cube(),
            problem,
            &item,
            &resolved.storage,
        )?;
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let microkernel = resolved.microkernel;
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
            block_scales,
            HypercubeLastArrivalMatmulRoutineWalk {
                walk: resolved.walk,
                storage: resolved.storage,
            },
            workspace.partials_start_bytes,
        );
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

impl Routine for HypercubeLastArrivalMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = HypercubeStagedMatmulMicrokernel;
    type Settings = HypercubeLastArrivalMatmulRoutineSettings;
    type Blueprint = HypercubeLastArrivalMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// A star off the default: one and two cubes a worker, a second stage in flight, and the
    /// staged cube's box two instruction steps of `K` a stage, both boxes its microkernel lists
    /// ([`HypercubeStagedMatmulMicrokernel::settings`]); then the default's box with a second stage in
    /// flight on two and four cubes a worker. Nothing where one
    /// cube's stores do not reach another within a launch, or where the device does not say how
    /// many workers it has, where every one of them declines.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let lead = Self::Settings::DEFAULT;
        let counts = [1, 2].map(|cubes| Self::Settings {
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
            ..lead
        });
        let boxes = [
            HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX.pipelined(Pipelining::DOUBLE),
            HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX_DEEP,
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
        let packings = problem.packings();
        if packings.lhs.is_some() && packings.rhs.is_some() {
            if hw.bulk_tensor_copy() && Self::runs_on(hw) {
                for (shapes, cubes_per_worker) in [
                    (
                        Self::BLOCK_SCALED_LOW_M_SHAPES.as_slice(),
                        Self::BLOCK_SCALED_CUBES_PER_WORKER.as_slice(),
                    ),
                    (
                        Self::BLOCK_SCALED_COMPACT_TALL_SHAPES.as_slice(),
                        Self::BLOCK_SCALED_COMPACT_TALL_CUBES_PER_WORKER.as_slice(),
                    ),
                    (
                        Self::BLOCK_SCALED_TALL_SHAPES.as_slice(),
                        Self::BLOCK_SCALED_TALL_CUBES_PER_WORKER.as_slice(),
                    ),
                    (
                        Self::BLOCK_SCALED_WIDE_SHAPES.as_slice(),
                        Self::BLOCK_SCALED_WIDE_CUBES_PER_WORKER.as_slice(),
                    ),
                ] {
                    if let Some(found) = first_served_block_scaled_hypercube_settings(
                        hw,
                        shapes,
                        cubes_per_worker,
                        |settings| Self::prepare(hw, problem, settings),
                    )? {
                        return Ok(found);
                    }
                }
            }
            let packed = Self::packed_settings(hw);
            return first_served(
                packed
                    .iter()
                    .map(|settings| Self::prepare(hw, problem, settings)),
                ROUTINE_LISTS_NO_SETTING,
            );
        }
        let settings = match packings != MatmulOperands::all(None) {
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
        microkernel: &HypercubeStagedMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        assert_eq!(
            partitioning.as_tile().fillers() as usize,
            microkernel.cube().fill().filling_planes,
            "a cube is launched over its launch tiling, beside the planes its fill sets aside"
        );
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Its cubes' microkernel's, over one cube's run as if it were one tile's contraction: a run
    /// reads as many steps of the operands as that, whichever tiles they lie in, and drains once
    /// for each tile it touches, which is at most one more.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &HypercubeLastArrivalMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let cubes = grid.cubes().expect("a static grid");
        let run = Self::one_run(&blueprint.partitioning, cubes as usize);
        let item = MatmulView::new(problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        blueprint
            .microkernel
            .estimate(&item, &run.cube_space(), grid.planes(), estimate);
        let partials_bytes =
            Self::required_workspace_bytes(problem, item.blocks.as_ref(), &blueprint.partitioning)
                .partials_bytes;
        if let Some(staging) = estimate.staging.as_mut() {
            apply_operand_bytes(staging, problem.operand_bytes(), partials_bytes);
        }
    }

    /// A plane is as many units as its instruction runs on. The grid is the device's workers times
    /// the setting's count, and each cube resolves its microkernel merging the output by the last
    /// arrival, filling stages by TMA where the engine lands them and falling back to the device's
    /// default fill otherwise. The slots hold the sum's element and the merge copies one into the
    /// output line for line, so the output is no wider than a line of the sum. Requires a
    /// caller-owned workspace sized to at least [`workspace_bytes`](Self::workspace_bytes).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let (blueprint, grid, _) = Self::prepare_core(hw, problem, settings)?;
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<HypercubeStagedMatmulMicrokernel, HypercubeLastArrivalMatmulRoutineWalk>
    for HypercubeLastArrivalMatmulRoutine
{
    /// Its cubes own a box of the rows together.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    const WRITE: MatmulCubeWrite = MatmulCubeWrite::LastArrival;

    /// Optional TMA descriptors for the inputs, plus the slots and arrival counters cubes meet in.
    type Extras = HypercubeLastArrivalBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &HypercubeLastArrivalMatmulRoutineBlueprint,
    ) -> Result<HypercubeLastArrivalBinding, Decline> {
        let inputs = bind_tma_inputs_for(
            tensors,
            launcher,
            blueprint.microkernel.cube(),
            &blueprint.partitioning,
            &blueprint.shared_memory.storage,
            blueprint.widths,
        )?;
        let merge = tensors.bind_last_arrival(blueprint, launcher)?;
        Ok(HypercubeLastArrivalBinding { inputs, merge })
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        extras: HypercubeLastArrivalBinding,
        blueprint: HypercubeLastArrivalMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let (lhs, rhs) = extras.inputs.unwrap_or((binding.lhs, binding.rhs));
        let merge = extras.merge;
        let arrivals = merge.arrivals.into_arg();
        let item = tensors.work_item();
        // The elements its cubes contract: packed inputs a fill decodes at the element they decode
        // into, ones read as stored at the element their values name.
        let elements = blueprint
            .microkernel
            .cube()
            .contracted(&item)
            .kernel_elements();
        let composed = CompositionBlueprint::for_contract_with(
            Scope::Hypercube,
            ContractMicrokernel::HypercubeStaged(Box::new(blueprint.shared_memory.walk)),
            blueprint.shared_memory.storage,
            blueprint.microkernel.cube().pipelining().stage_count() as u16,
            1,
        );
        let operands = KernelOperandsLaunch::two_inputs(lhs, rhs);
        let out_width = blueprint.widths.out;
        // SAFETY: every operand is bound through the launcher or TMA descriptors checked in
        // `prepare`, which mask or zero reads and writes past the problem's edge; the kernel
        // indexes no buffer but through its tiles and the arrival counter of each tile its run
        // touches. Its shared memory is sized by the planes of the grid it launches on: the stage
        // fill counts `grid.launch.cube_dim`'s units, the scratch windows `grid.planes()`. The
        // counters arrive holding zero.
        unsafe {
            hypercube_composition_kernel::launch_unchecked::<
                O,
                cubecl::tile::launch::StoredTileOperand,
            >(
                tensors.client(),
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                out_width,
                operands,
                cubecl::prelude::ComptimeOptionArgs::None,
                O::arg(binding.out),
                cubecl::prelude::ComptimeOptionArgs::None,
                cubecl::prelude::ComptimeOptionArgs::None,
                cubecl::prelude::ComptimeOptionArgs::None,
                cubecl::prelude::ComptimeOptionArgs::Some(merge.slots.arg()),
                cubecl::prelude::ComptimeOptionArgs::Some(arrivals),
                binding.launcher.partitioning_arg(),
                composed,
                elements,
            );
        }
    }
}

/// Stamps the launch-wide distinct operand byte sizes onto `[lhs, rhs, carry]` reads and
/// `[out, carry]` writes of `staging`.
fn apply_operand_bytes(
    staging: &mut CubeStaging,
    totals: MatmulOperands<u64>,
    partials_bytes: u64,
) {
    for (stream, total) in staging
        .reads
        .iter_mut()
        .zip([totals.lhs, totals.rhs, partials_bytes])
    {
        stream.operand_bytes = Some(total);
    }
    for (stream, total) in staging.writes.iter_mut().zip([totals.out, partials_bytes]) {
        stream.operand_bytes = Some(total);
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
    use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
    use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn offering(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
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
        settings.microkernel.cube = CubeStagedMatmulMicrokernelSettings {
            plane: PlaneFragmentMatmulMicrokernelSettings {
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
            matches!(
                declined,
                Err(Decline::Unserved { .. }
                    | Decline::CardLacks { .. }
                    | Decline::FormatUnserved { .. }
                    | Decline::ShapeUnserved { .. }
                    | Decline::NotItsInput { .. })
            ),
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
        for hw in [devices::bare_strix_halo(), devices::h100()].map(offering) {
            for settings in HypercubeLastArrivalMatmulRoutine::settings(&hw) {
                let (blueprint, _) =
                    HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                        .unwrap_or_else(|decline| panic!("{settings}: {decline:?}"));
                let partitioning = &blueprint.partitioning;
                assert_eq!(
                    blueprint
                        .microkernel
                        .cube()
                        .stage(&partitioning.cube_space()),
                    partitioning.stage(),
                    "{settings}"
                );
            }
        }
    }

    /// On a device lacking every feature it reads (planes, stores reaching other cubes, atomics), it
    /// declines for want of the atomic counters its cubes arrive by, the first it checks.
    #[test]
    fn declines_lacking_every_feature() {
        let problem = MatmulRoutineProblem::dense(64, 64, 512, F16);
        let lacking = devices::lacking_every_feature(offering(devices::bare_strix_halo()));
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(
            &lacking,
            &problem,
            &HypercubeLastArrivalMatmulRoutineSettings::DEFAULT,
        );
        assert_eq!(declined.err(), Some(MATMUL_ATOMIC_U32_UNSUPPORTED));
    }

    /// Where one cube's stores do not reach another within a launch, which is how its cubes meet,
    /// it declines with the reason its microkernel names; where the device does not say how many
    /// workers it has, with its own.
    #[test]
    fn declines_where_cubes_cannot_meet_or_the_grid_has_no_size() {
        let problem = MatmulRoutineProblem::dense(64, 64, 512, F16);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        let isolated = {
            let mut hw = offering(devices::bare_strix_halo());
            devices::features(&mut hw).device_memory_scope = false;
            hw
        };
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&isolated, &problem, &settings);
        assert!(
            declined.as_ref().err() == Some(&HypercubeStagedMatmulMicrokernel::CUBES_UNMET),
            "{declined:?}"
        );
        let uncounted = {
            let mut hw = offering(devices::bare_strix_halo());
            devices::topology(&mut hw).num_streaming_multiprocessors = None;
            hw
        };
        let declined = HypercubeLastArrivalMatmulRoutine::prepare(&uncounted, &problem, &settings);
        assert!(
            matches!(declined, Err(HypercubeLastArrivalMatmulRoutine::UNSIZED)),
            "{declined:?}"
        );
    }

    /// The grid is the device's workers times the setting's count, whatever the product: twenty
    /// workers at four a worker spawn eighty cubes for a product of fewer tiles, of as
    /// many and of many more, and each cube's box holds the whole of `K`.
    #[test]
    fn the_grid_is_the_devices_whatever_the_product() {
        let hw = offering(devices::bare_strix_halo());
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        for (m, n, k) in [(79 * 128, 256, 512), (2560, 1024, 256), (2048, 4096, 1024)] {
            let problem = MatmulRoutineProblem::dense(m, n, k, F16)
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let (blueprint, grid) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                    .expect("the routine runs here");
            assert_eq!(grid.cubes(), Some(80), "{m}x{n}x{k}");
            assert_eq!(
                blueprint.partitioning.cube_space().extent(K),
                k,
                "{m}x{n}x{k}"
            );
        }
    }

    /// A cube is estimated by its run of the line, whichever tiles it lies in: `4096 × 2048 × 1024`
    /// in the default's `128 × 256` boxes, sixteen of `K` a stage, is two hundred and fifty-six
    /// boxes of sixty-four stages, which eighty cubes share in runs of two hundred and five stages.
    #[test]
    fn a_cube_is_estimated_by_its_run() {
        let hw = offering(devices::bare_strix_halo());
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
        let run = HypercubeLastArrivalMatmulRoutine::one_run(partitioning, 80)
            .cube_space()
            .space;
        assert_eq!(grid.cubes(), Some(80));
        assert_eq!(
            (run.extent(M), run.extent(N), run.extent(K)),
            (128, 256, 205 * 16)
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
            let hw = holding(offering(devices::bare_strix_halo()), lanes, stated);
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

        let hw = offering(devices::bare_strix_halo());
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
            .cube()
            .room()
            .expect("a prepared cube is resolved");
        let beside = hw.shared_memory_budget() - room.budget_bytes;
        assert!(beside >= ARRIVAL_SLOT_BYTES, "{beside}");
        assert_eq!(room.stage_bytes, 36864);
        let ring = blueprint
            .microkernel
            .cube()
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
            devices::bare_h100(),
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

    fn nvfp4_tiled_rhs_problem(
        hw: &Hardware,
        m: usize,
        n: usize,
        k: usize,
    ) -> MatmulRoutineProblem {
        use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

        let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        let words = hw.load_values(cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U32));
        let lhs_packing = Packing {
            operand: Operand::of_scheme(&tile_order::nvfp4_row_scheme(), K, [M, K])
                .expect("NVFP4 is one block along k"),
            scheme: tile_order::nvfp4_row_scheme(),
        };
        let rhs_packing = Packing {
            operand: Operand::of_scheme(&tile_order::nvfp4_scheme(), K, [K, N])
                .and_then(|operand| operand.in_tile_order(order, N, words))
                .expect("NVFP4 reads in tile order"),
            scheme: tile_order::nvfp4_scheme(),
        };
        MatmulRoutineProblem {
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
                n,
                k,
                ElemType::Float(FloatKind::BF16),
                MatmulOperands {
                    lhs: Some(lhs_packing),
                    rhs: Some(rhs_packing),
                    out: None,
                },
            )
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED)
        }
    }

    #[test]
    fn block_scaled_settings_prepare_low_m_nvfp4_by_tma() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let split_settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw);
        assert!(!split_settings.is_empty());
        let workers = hw.workers().expect("RTX PRO 6000 reports workers") as u64;
        for (m, n, k) in [
            (2, 5120, 4096),
            (7, 5120, 32768),
            (16, 5120, 32768),
            (29, 5120, 4096),
            (32, 5120, 4096),
        ] {
            let problem = nvfp4_tiled_rhs_problem(&hw, m, n, k);
            let mut box_shapes = Vec::new();
            for settings in &split_settings {
                let (blueprint, grid) =
                    HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, settings)
                        .unwrap_or_else(|decline| panic!("{settings} at {m}x{n}x{k}: {decline:?}"));
                assert_eq!(blueprint.microkernel.cube().fill().engine, CopyEngine::Tma);
                assert!(blueprint.partitioning.shares_boxes());
                assert_eq!(
                    grid.cubes(),
                    Some(workers * settings.cubes_per_worker.get() as u64)
                );
                let cube = blueprint.partitioning.cube_space().space;
                box_shapes.push((
                    cube.extent(cubek_std::matmul_dimensions::MI),
                    cube.extent(cubek_std::matmul_dimensions::NI),
                ));
                let mut estimate = KernelEstimate::from(&grid);
                HypercubeLastArrivalMatmulRoutine::estimate(
                    &problem,
                    &blueprint,
                    &grid,
                    &mut estimate,
                );
                let staging = estimate.staging.expect("staged estimate");
                assert_eq!(staging.reads.len(), 3);
                assert_eq!(staging.writes.len(), 2);
            }
            for expected in [
                (16, 16),
                (16, 32),
                (16, 64),
                (16, 128),
                (32, 32),
                (32, 64),
                (32, 128),
            ] {
                assert!(
                    box_shapes.contains(&expected),
                    "expected {expected:?} box among last-arrival block-scaled settings at {m}x{n}x{k}: {box_shapes:?}"
                );
            }
        }
    }

    #[test]
    fn empty_dimensions_decline_as_unserved() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw)[0];
        let mut zero_batch = nvfp4_tiled_rhs_problem(&hw, 8, 5120, 4096);
        zero_batch.batches = vec![0];
        for empty in [
            nvfp4_tiled_rhs_problem(&hw, 0, 5120, 4096),
            nvfp4_tiled_rhs_problem(&hw, 8, 0, 4096),
            nvfp4_tiled_rhs_problem(&hw, 8, 5120, 0),
            zero_batch,
        ] {
            assert_eq!(
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &empty, &settings).err(),
                Some(MATMUL_ZERO_EXTENT_UNSUPPORTED)
            );
        }
    }

    #[test]
    fn multi_role_problem_declines_as_unserved() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw)[0];
        let multi_role = nvfp4_tiled_rhs_problem(&hw, 8, 5120, 4096)
            .in_roles(cubek_std::layout::ColumnRoles::Pairs);
        assert!(matches!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &multi_role, &settings),
            Err(Decline::Unserved { .. }
                | Decline::CardLacks { .. }
                | Decline::FormatUnserved { .. }
                | Decline::ShapeUnserved { .. }
                | Decline::NotItsInput { .. })
        ));
    }

    /// Each listed float setting is one Tunable of a race's set, in the order listed and the
    /// repeat included, so the list's members, order and names are the set's. The fourth and the
    /// seventh are alike, the staged cube's box with a second stage in flight at four cubes a
    /// worker: a round never measures the seventh, since an earlier candidate compiles its
    /// launch, but dropping either changes the set.
    #[test]
    fn lists_every_float_candidate_a_race_takes_in_order() {
        let hw = offering(devices::bare_strix_halo());
        let names: Vec<String> = HypercubeLastArrivalMatmulRoutine::settings(&hw)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            names,
            [
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 cubes_per_worker=4",
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 cubes_per_worker=1",
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 cubes_per_worker=2",
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 stages_in_flight=2 cubes_per_worker=4",
                "hypercube-last-arrival-matmul units=4x4x2 planes=2x4 cubes_per_worker=4",
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 stages_in_flight=2 cubes_per_worker=2",
                "hypercube-last-arrival-matmul units=4x4x1 planes=2x4 stages_in_flight=2 cubes_per_worker=4",
            ]
        );
    }

    /// Where one cube's stores do not reach another within a launch, or the device reports no
    /// worker or none at all, it lists no setting for a float or a packed product; where its
    /// cubes meet, it lists some for each.
    #[test]
    fn lists_nothing_where_cubes_cannot_meet_or_the_grid_has_no_size() {
        let hw = offering(devices::bare_strix_halo());
        assert!(!HypercubeLastArrivalMatmulRoutine::settings(&hw).is_empty());
        assert!(!HypercubeLastArrivalMatmulRoutine::packed_settings(&hw).is_empty());
        let mut no_scope = hw.clone();
        devices::features(&mut no_scope).device_memory_scope = false;
        let mut zero_workers = hw.clone();
        devices::topology(&mut zero_workers).num_streaming_multiprocessors = Some(0);
        let mut uncounted = hw.clone();
        devices::topology(&mut uncounted).num_streaming_multiprocessors = None;
        for disabled in [no_scope, zero_workers, uncounted] {
            assert!(HypercubeLastArrivalMatmulRoutine::settings(&disabled).is_empty());
            assert!(HypercubeLastArrivalMatmulRoutine::packed_settings(&disabled).is_empty());
        }
    }

    #[test]
    fn block_scaled_settings_empty_without_zero_worker_or_scope_or_tma() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let mut no_scope = hw.clone();
        devices::features(&mut no_scope).device_memory_scope = false;
        let mut zero_workers = hw.clone();
        devices::topology(&mut zero_workers).num_streaming_multiprocessors = Some(0);
        let mut no_tma = hw.clone();
        std::sync::Arc::make_mut(&mut no_tma.properties)
            .features
            .tma
            .clear();
        for disabled in [no_scope, zero_workers, no_tma] {
            assert!(HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&disabled).is_empty());
        }
    }

    #[test]
    fn prepare_falls_back_off_tma_when_bulk_tensor_copy_absent() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw)[0];
        let mut no_tma = hw.clone();
        std::sync::Arc::make_mut(&mut no_tma.properties)
            .features
            .tma
            .clear();
        let problem = nvfp4_tiled_rhs_problem(&hw, 8, 5120, 4096);
        let (blueprint, _) =
            HypercubeLastArrivalMatmulRoutine::prepare(&no_tma, &problem, &settings)
                .expect("RowByRow tiled scales still prepare off TMA via Fields");
        assert_ne!(blueprint.microkernel.cube().fill().engine, CopyEngine::Tma);
    }

    /// Requires caller-owned workspace sized to at least `workspace_bytes`, declines zero extents,
    /// declines missing global `Atomic<u32>`, and declines multi-role weights.
    #[test]
    fn validates_workspace_zero_extents_atomics_and_roles() {
        use cubek_std::layout::ColumnRoles;

        let hw = offering(devices::bare_strix_halo());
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
            arrivals_start_bytes: 0,
        });
        assert_eq!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &too_small, &settings).unwrap_err(),
            MATMUL_WORKSPACE_TOO_SMALL
        );

        let misaligned = base.clone().with_workspace(MatmulWorkspaceCapacity {
            partials_bytes: bytes.partials_bytes,
            arrivals_bytes: bytes.arrivals_bytes,
            partials_start_bytes: 0,
            arrivals_start_bytes: 2,
        });
        assert_eq!(
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &misaligned, &settings).unwrap_err(),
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
            Err(Decline::Unserved { .. }
                | Decline::CardLacks { .. }
                | Decline::FormatUnserved { .. }
                | Decline::ShapeUnserved { .. }
                | Decline::NotItsInput { .. })
        ));
    }

    #[test]
    fn block_scaled_settings_lists_no_duplicates() {
        let hw = devices::offering_block_scaled(devices::without_matrix_instructions(
            devices::rtx_pro_6000(),
        ));
        let settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw);
        for (index, setting) in settings.iter().enumerate() {
            assert!(
                !settings[..index].contains(setting),
                "duplicate block-scaled hypercube setting: {setting}"
            );
        }
    }

    #[test]
    fn block_scaled_settings_cover_64_rows_in_one_box_along_m() {
        use cubek_std::matmul_dimensions::{MI, NI};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let settings = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw);
        for (m, n, k) in [
            (48, 5120, 32768),
            (64, 5120, 32768),
            (64, 5120, 4096),
            (64, 6144, 5120),
            (64, 65536, 5120),
        ] {
            let problem = nvfp4_tiled_rhs_problem(&hw, m, n, k);
            let mut m64_boxes = Vec::new();
            let mut m64_cpw = Vec::new();
            for setting in &settings {
                let (blueprint, _) =
                    HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, setting)
                        .unwrap_or_else(|decline| panic!("{setting} at {m}x{n}x{k}: {decline:?}"));
                let cube = blueprint.partitioning.cube_space().space;
                let (box_m, box_n) = (cube.extent(MI), cube.extent(NI));
                if box_m != 64 {
                    continue;
                }
                let (boxes_m, _) = blueprint.partitioning.cubes();
                assert_eq!(boxes_m, 1, "{setting} at {m}x{n}x{k}");
                m64_boxes.push((box_m, box_n));
                m64_cpw.push(setting.cubes_per_worker.get());
            }
            for expected in [(64, 32), (64, 64), (64, 128)] {
                assert!(
                    m64_boxes.contains(&expected),
                    "expected {expected:?} among block-scaled last-arrival settings at {m}x{n}x{k}: {m64_boxes:?}"
                );
            }
            assert!(m64_cpw.contains(&1) && m64_cpw.contains(&2));
        }
    }

    #[test]
    fn block_scaled_settings_empty_without_block_scaled_instruction() {
        let hw = devices::without_matrix_instructions(devices::rtx_pro_6000());
        assert!(HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw).is_empty());
    }
}
