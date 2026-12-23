use crate::kernels::{
    MATMUL_STREAMED_INPUT_FLOAT, MatmulBinding, MatmulBlueprint, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, TileTensorLaunch};
use cubek_compose::{
    CompositionBlueprint, ContractMicrokernel, KernelOperandsLaunch, plane_composition_kernel,
};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{K, M, N, blocked};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;

/// `out = lhs · rhs` with every plane of the launch owning every row of a run of the output's
/// columns, the launch grouping its planes in cubes side by side along `n`. Each column is read
/// once, by the one plane that owns it.
///
/// It runs where the device commits to a plane width, since its units add their sums across the
/// plane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneShuffleMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleMatmulRoutineSettings {
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes one cube holds, side by side along `n`.
    pub planes: NonZeroUsize,
    /// Against a packed rhs, the most planes the launch holds a compute unit of the device: its
    /// planes then walk the runs of columns, a whole launch apart, rather than each taking one.
    /// A plane for every run where `None`. A device that does not say how many compute units it
    /// has declines it, as does a float rhs, whose planes are laid along `M` and `N` both.
    pub planes_per_worker: Option<NonZeroUsize>,
}

impl PlaneShuffleMatmulRoutineSettings {
    /// A step of 16 read by the whole plane, four planes a cube: between the small steps and few
    /// planes measured best at decode on NVIDIA and the long steps and many planes measured best
    /// on ROCm.
    pub const DEFAULT: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// One step a unit, four planes a cube: the lead against a packed rhs, whose decode the
    /// rhs dequantized first (its caller's dequantize routine) places its planes at.
    pub const PACKED: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// [`PACKED`](Self::PACKED) reading the rhs a scale block at a time, which closes a `K` that
    /// is no whole number of words of scales.
    pub const PACKED_BY_BLOCK: Self = Self {
        microkernel: Self::PACKED.microkernel.by_block(),
        ..Self::PACKED
    };

    /// Two columns a unit on four planes, reading the rhs a scale block at a time: on an RTX 2060
    /// the fastest routed NVFP4 decode at a `k` of 160, ten experts of one token.
    pub const BY_BLOCK_TWO_COLUMNS: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(2, None).by_block(),
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// [`PACKED`](Self::PACKED) on a launch of 32 planes a compute unit, its planes walking the
    /// runs of columns: on a Radeon 8060S, an NVFP4 decode against Qwen3-8B's projections read
    /// 3% (gate/up) to 20% (o) faster than a plane a run, flat from 24 to 32 planes a unit and
    /// slower past 40, where a launch of a plane a run spends a short kernel starting planes.
    pub const PACKED_PERSISTENT: Self = Self {
        planes_per_worker: Some(NonZeroUsize::new(32).unwrap()),
        ..Self::PACKED
    };
}

impl core::fmt::Display for PlaneShuffleMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-shuffle-matmul {} planes={}",
            self.microkernel, self.planes
        )?;
        match self.planes_per_worker {
            Some(per) => write!(f, " planes_per_worker={per}"),
            None => Ok(()),
        }
    }
}

pub type PlaneShuffleMatmulRoutineBlueprint = MatmulBlueprint<PlaneShuffleMatmulMicrokernel>;

impl PlaneShuffleMatmulRoutine {
    /// What a float rhs declines a capped launch with.
    pub const PERSISTENT_FLOAT: Decline = Decline::NotItsInput {
        why: "a plane shuffle's launch is capped only against a packed rhs, whose planes walk one \
              dimension of columns",
    };

    /// What a batched product, whose planes are handed batches beside columns, declines a capped
    /// launch with.
    pub const PERSISTENT_BATCHED: Decline = Decline::ShapeUnserved {
        why: "a plane shuffle's capped launch walks one dimension of columns, not batches beside them",
    };

    /// What a rhs packed along `N` declines where the output is not written in vectors as wide as
    /// a stored word holds values: the plane sums the decoded words in place, which nothing
    /// narrows before the write.
    pub const PACKED_ROWS_WIDER_THAN_OUTPUT: Decline = Decline::CardLacks {
        why: "the plane shuffle writes the values one word of a rhs packed along `N` holds in one \
              vector, wider than the device or the output's buffer takes",
    };

    /// What a device that does not say how many compute units it has declines a capped launch
    /// with: uncapped, it would be [`PACKED`](PlaneShuffleMatmulRoutineSettings::PACKED) again,
    /// raced twice under two names.
    pub const PERSISTENT_UNSIZED: Decline = Decline::CardLacks {
        why: "a plane shuffle's launch is capped at planes a compute unit, and the device does \
              not say how many compute units it has",
    };

    /// The settings worth racing against a packed rhs: on wide-plane devices, the lead
    /// ([`PACKED`](PlaneShuffleMatmulRoutineSettings::PACKED)), then the settings measured best, or
    /// within five percent of it, on the Qwen3-4B projections at one, four and eight rows on an
    /// RTX PRO 6000, the rhs in rows and in tile order: each a count of steps and of rows a unit
    /// ([`PlaneShuffleMatmulMicrokernelSettings::stepping`]) on a count of planes a cube. On
    /// single-unit-plane hardware, replaces that list with full-cube-planes variants
    /// ([`Hardware::full_cube_planes`]), including
    /// [`by_block`](PlaneShuffleMatmulMicrokernelSettings::by_block) steps that shrink the per-step
    /// working set, so every unit in a cube participates. What the packed few-rows table races,
    /// and what a caller naming the routine and no setting runs against a packed rhs, in this
    /// order.
    ///
    /// # Guarantees
    ///
    /// - Returns a non-empty list with no duplicate settings.
    /// - On devices whose [`Hardware::plane_size`] is `Ok(1)`, every setting uses
    ///   [`Hardware::full_cube_planes`] planes, led by one step a unit, and includes
    ///   [`by_block`](PlaneShuffleMatmulMicrokernelSettings::by_block) variants.
    /// - On all other devices, leads with [`PACKED`](PlaneShuffleMatmulRoutineSettings::PACKED).
    pub fn packed_settings(hw: &Hardware) -> Vec<PlaneShuffleMatmulRoutineSettings> {
        if hw.plane_size() == Ok(1) {
            Self::single_unit_plane_packed_settings(hw)
        } else {
            Self::wide_plane_packed_settings()
        }
    }

    /// The settings worth racing against an indexed packed rhs, as in routed and m-grouped
    /// products, including [`by_block`](PlaneShuffleMatmulMicrokernelSettings::by_block) variants that
    /// close a `K` that is no whole number of words of scales (such as a tensor-parallel slice of
    /// an expert). On single-unit-plane hardware, [`packed_settings`](Self::packed_settings)
    /// already includes `by_block` variants at [`Hardware::full_cube_planes`], so this returns the
    /// same list; on other devices, appends
    /// [`PACKED_BY_BLOCK`](PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK) and
    /// [`BY_BLOCK_TWO_COLUMNS`](PlaneShuffleMatmulRoutineSettings::BY_BLOCK_TWO_COLUMNS).
    ///
    /// # Guarantees
    ///
    /// - Returns a non-empty list with no duplicate settings.
    /// - On devices whose [`Hardware::plane_size`] is `Ok(1)`, equals
    ///   [`packed_settings`](Self::packed_settings).
    /// - On all other devices, starts with [`packed_settings`](Self::packed_settings) followed by
    ///   [`PACKED_BY_BLOCK`](PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK) and
    ///   [`BY_BLOCK_TWO_COLUMNS`](PlaneShuffleMatmulRoutineSettings::BY_BLOCK_TWO_COLUMNS).
    pub fn indexed_packed_settings(hw: &Hardware) -> Vec<PlaneShuffleMatmulRoutineSettings> {
        if hw.plane_size() == Ok(1) {
            Self::packed_settings(hw)
        } else {
            [
                Self::packed_settings(hw),
                vec![
                    PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK,
                    PlaneShuffleMatmulRoutineSettings::BY_BLOCK_TWO_COLUMNS,
                ],
            ]
            .concat()
        }
    }

    /// `microkernel` placed by `partitioning`, its widths settled.
    ///
    /// # Errors
    ///
    /// Why the microkernel cannot read the widths the problem admits.
    pub fn blueprint(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel: PlaneShuffleMatmulMicrokernel,
        partitioning: MatmulPartitioning,
    ) -> Result<PlaneShuffleMatmulRoutineBlueprint, Decline> {
        let mut vectorization = Vectorization::new();
        PlaneShuffleMatmulRoutine::vectorize(&microkernel, &partitioning, &mut vectorization);
        Ok(MatmulBlueprint::new(
            hw,
            problem,
            microkernel,
            partitioning,
            vectorization,
            (),
        ))
    }
}

impl PlaneShuffleMatmulRoutine {
    /// Whether `settings` sizes a plane against `problem`'s packed rhs on a device committing to
    /// a plane width: every packed setting does, but one stored tile
    /// ([`Run::StoredTile`](cubecl::tile::layout::Run::StoredTile)) only where the rhs is stored
    /// in tiles holding more than one read down `K`, and a setting reading by block only where the
    /// rhs reads so. In rows one stored tile declines, rather than size the
    /// one-read kernel a second time.
    #[cfg(test)]
    pub(crate) fn sizes_packed(
        settings: &PlaneShuffleMatmulRoutineSettings,
        problem: &MatmulRoutineProblem,
    ) -> bool {
        use cubecl::tile::layout::Run;
        use cubek_microkernel::matmul::plane::PlaneShuffleKSplit;
        let rhs = problem.inputs.rhs.packing();
        let one_tile = PlaneShuffleKSplit::Run(Run::StoredTile);
        (settings.microkernel.k_split != one_tile
            || rhs.is_some_and(|packing| {
                let matrix = (problem.k, problem.n);
                let reads = packing.operand.reads_down_k(
                    Run::StoredTile,
                    N,
                    matrix,
                    packing.value_bits(),
                    cubek_std::GPU_TRANSACTION_BYTES,
                );
                reads.is_some_and(|reads| reads > 1)
            }))
            && (!settings.microkernel.by_block
                || MatmulOperand::INPUTS
                    .into_iter()
                    .filter_map(|input| problem.inputs.get(input).packing())
                    .all(|packing| packing.by_block().is_some()))
    }

    /// Packed settings for single-unit-plane hardware: full-cube planes across one, two and four
    /// steps a unit, both full-word and `by_block`.
    fn single_unit_plane_packed_settings(hw: &Hardware) -> Vec<PlaneShuffleMatmulRoutineSettings> {
        use PlaneShuffleMatmulMicrokernelSettings as Block;
        let planes =
            NonZeroUsize::new(hw.full_cube_planes()).expect("full_cube_planes is at least 1");
        let on = |microkernel| PlaneShuffleMatmulRoutineSettings {
            microkernel,
            planes,
            planes_per_worker: None,
        };
        vec![
            on(Block::stepping(1, None)),
            on(Block::stepping(2, None)),
            on(Block::stepping(4, None)),
            on(Block::stepping(1, None).by_block()),
            on(Block::stepping(2, None).by_block()),
            on(Block::stepping(4, None).by_block()),
        ]
    }

    /// Packed settings for wide-plane hardware.
    fn wide_plane_packed_settings() -> Vec<PlaneShuffleMatmulRoutineSettings> {
        use PlaneShuffleMatmulMicrokernelSettings as Block;
        let on = |microkernel, planes| PlaneShuffleMatmulRoutineSettings {
            microkernel,
            planes: NonZeroUsize::new(planes).expect("plane count is non-zero"),
            planes_per_worker: None,
        };
        let persistent = |microkernel, planes, per_worker| PlaneShuffleMatmulRoutineSettings {
            planes_per_worker: Some(
                NonZeroUsize::new(per_worker).expect("planes per worker is non-zero"),
            ),
            ..on(microkernel, planes)
        };
        let one_tile_by_block = Block::stepping(1, None).by_block().one_tile();
        vec![
            PlaneShuffleMatmulRoutineSettings::PACKED,
            PlaneShuffleMatmulRoutineSettings::PACKED_PERSISTENT,
            on(Block::stepping(1, None), 1),
            on(Block::stepping(2, None), 4),
            on(Block::stepping(2, Some(2)), 1),
            on(Block::stepping(4, Some(2)), 8),
            on(Block::ONE_READ_ONE_TRANSACTION, 4),
            on(Block::stepping(1, None).one_tile(), 4),
            on(one_tile_by_block, 4),
            on(one_tile_by_block, 8),
            persistent(one_tile_by_block, 4, 32),
            persistent(one_tile_by_block, 4, 48),
        ]
    }

    /// [`Routine::estimate`] against a float rhs.
    fn float_estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &PlaneShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let view = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED);
        let (item, partitioning) = (view.work_item(), &blueprint.partitioning);
        let microkernel = &blueprint.microkernel;
        let (cube, leaf) = (partitioning.cube_space().space, partitioning.leaf());
        let [rows, columns, k] = [M, N, K].map(|dimension| cube.extent(dimension) as u64);
        // Each run of columns a plane's units own reads every row of the lhs.
        let groups = columns / leaf.extent(N) as u64;
        let k_per_stage = leaf.extent(K) * microkernel.units_along_k();
        let totals = problem.operand_bytes();
        let stream = |operand: MatmulOperand, elements: u64, run: u64| {
            let size = item.elements.get(operand).size() as u64;
            GlobalStream {
                bytes: elements * size,
                run_bytes: (run * size) as usize,
                operand_bytes: Some(totals.get(operand)),
            }
        };
        // A col rhs's run is a column down all of `K`; a row rhs's, one plane's columns.
        let rhs_run = match microkernel.statement().orders.rhs {
            BindingOrder::InBufferOrder => k,
            BindingOrder::Stated => columns / grid.planes().count as u64,
        };
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (rows * columns * k) as f64,
            reads: vec![
                stream(MatmulOperand::Lhs, groups * rows * k, k),
                stream(MatmulOperand::Rhs, k * columns, rhs_run),
            ],
            writes: vec![stream(MatmulOperand::Out, rows * columns, columns)],
            stages: k.div_ceil(k_per_stage as u64),
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        });
        microkernel.estimate(&item, &(), grid.planes(), estimate);
    }

    /// [`Routine::estimate`] against `packing`, a packed rhs.
    fn packed_estimate(
        problem: &MatmulRoutineProblem,
        packing: &Packing,
        blueprint: &PlaneShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let view = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED);
        let (item, microkernel) = (view.work_item(), &blueprint.microkernel);
        let [rows, k] = [view.rows(), problem.k].map(|extent| extent as u64);
        // A step of the plane: one unit's block of `K`, over both dimensions it is split into, by
        // the units sharing it.
        let leaf = blueprint.partitioning.leaf();
        let (blocks, inside) = blocked(K);
        let step_k =
            (leaf.extent(blocks) * leaf.extent(inside) * microkernel.units_along_k()) as u64;
        // The columns of a cube's box, over both dimensions `N` is split into: the planes its order
        // groups. A capped launch's cube walks several boxes, a launch apart.
        let box_columns = blueprint.partitioning.columns();
        let boxes = (problem.n as u64).div_ceil(box_columns.max(1));
        let walks = grid.cubes().map_or(1, |cubes| boxes.div_ceil(cubes.max(1)));
        let columns = box_columns * walks;
        let plane_columns = (microkernel.columns() * microkernel.groups_along_n()) as u64;
        let groups = columns / plane_columns;
        let size = |operand: MatmulOperand| item.elements.get(operand).size() as u64;
        let lhs_row_bytes = problem.inputs.lhs.bytes(k as usize) as u64;
        let rhs = packing.bytes(k as usize * columns as usize) as u64;
        let totals = problem.operand_bytes();
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (rows * columns * k) as f64,
            reads: vec![
                GlobalStream {
                    bytes: groups * rows * lhs_row_bytes,
                    run_bytes: lhs_row_bytes as usize,
                    operand_bytes: Some(totals.lhs),
                },
                GlobalStream {
                    bytes: rhs,
                    run_bytes: (rhs / columns.max(1)) as usize,
                    operand_bytes: Some(totals.rhs),
                },
            ],
            writes: vec![GlobalStream {
                bytes: rows * columns * size(MatmulOperand::Out),
                run_bytes: (box_columns * size(MatmulOperand::Out)) as usize,
                operand_bytes: Some(totals.out),
            }],
            stages: k.div_ceil(step_k) * walks,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        });
        microkernel.estimate(&item, &(), grid.planes(), estimate);
    }

    /// The planes one cube holds side by side along `n` against a float rhs: the settings' count,
    /// snapped to what the runs of columns `n` holds divide, as against a packed rhs
    /// ([`PlaneShufflePackedPlacement`]). A cube of more planes than the runs left would hand its
    /// last planes runs past the rhs's end, and an rhs stored in tiles is read inside one of its
    /// tiles as one unmasked run, which no plane may start past its end.
    fn float_planes(
        problem: &MatmulRoutineProblem,
        microkernel: &PlaneShuffleMatmulMicrokernel,
        settings: &PlaneShuffleMatmulRoutineSettings,
    ) -> usize {
        let runs = problem
            .n
            .div_ceil(microkernel.columns() * microkernel.groups_along_n());
        divisor_at_most(runs, settings.planes.get())
    }

    /// [`Routine::prepare`] against a float rhs.
    fn prepare_float(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &PlaneShuffleMatmulRoutineSettings,
    ) -> Result<(PlaneShuffleMatmulRoutineBlueprint, Grid), Decline> {
        problem.check_plain()?;
        if settings.planes_per_worker.is_some() {
            return Err(Self::PERSISTENT_FLOAT);
        }
        let view = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)?;
        let microkernel =
            PlaneShuffleMatmulMicrokernel::best(hw, &view.work_item(), &settings.microkernel)?;
        let partitioning = view.plane_partitioning(
            microkernel.statement().tiling,
            &[M, N],
            PlaneOrder::new(
                &[(N, Self::float_planes(problem, &microkernel, settings))],
                CubeOrder::RowMajor,
            ),
        );
        let blueprint = Self::blueprint(hw, problem, microkernel, partitioning)?;
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        Ok((blueprint, grid))
    }

    /// [`Routine::prepare`] against `packing`, a packed rhs.
    fn prepare_packed(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        packing: &Packing,
        settings: &PlaneShuffleMatmulRoutineSettings,
    ) -> Result<(PlaneShuffleMatmulRoutineBlueprint, Grid), Decline> {
        problem.check_outer_scales()?;
        // The problem its microkernel plans on, every packed input read as it reads it: planned
        // before any step is checked, which is the planned reads'.
        let item = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)?.work_item();
        let planning = PlaneShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &MatmulRoutineProblem = &read;
        let packing = &problem.inputs.rhs.packing().unwrap_or(*packing);
        let PlaneShufflePackedPlacement {
            microkernel,
            columns,
            planes,
        } = PlaneShufflePackedPlacement::new(hw, problem, &settings.microkernel, settings.planes)?;
        let view = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)?;
        if settings.planes_per_worker.is_some() && !view.distributed_batch_dimensions().is_empty() {
            return Err(Self::PERSISTENT_BATCHED);
        }
        let order = PlaneOrder::new(&[(columns, planes)], CubeOrder::RowMajor);
        let order = match (settings.planes_per_worker, hw.workers()) {
            (Some(per), Some(workers)) => {
                order.capped((per.get() * workers as usize).div_ceil(planes))
            }
            (Some(_), None) => return Err(Self::PERSISTENT_UNSIZED),
            (None, _) => order,
        };
        let partitioning =
            view.plane_partitioning(microkernel.statement().tiling, &[columns], order);
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let blueprint = MatmulBlueprint::packed(hw, problem, packing, microkernel, partitioning);
        if packing.operand.lined() == N && blueprint.widths.out != packing.operand.read(N) {
            return Err(Self::PACKED_ROWS_WIDER_THAN_OUTPUT);
        }
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        let blocks = view.blocks();
        blueprint.partitioning.check_storage_tiles(
            problem,
            blocks.as_ref(),
            blueprint.widths,
            blueprint.block_scales,
            &grid.launch.cube_count,
        )?;
        Ok((blueprint, grid))
    }
}

/// Where the plane shuffle places a packed product: its microkernel, the dimension its columns land
/// on, and the planes one cube holds side by side along it, a target snapped to what the runs of
/// columns divide, so no cube overhangs. The plane shuffle deals the planes the launch's columns;
/// the decode into a float rhs places the same planes in cubes, each cube copying its box.
pub struct PlaneShufflePackedPlacement {
    pub microkernel: PlaneShuffleMatmulMicrokernel,
    pub columns: Dimension,
    pub planes: usize,
}

impl PlaneShufflePackedPlacement {
    /// The placement of `problem` at `settings` on `hw`.
    ///
    /// # Errors
    ///
    /// [`MATMUL_STREAMED_INPUT_FLOAT`], for a float `[k, n]` input; why `hw` cannot walk
    /// `problem`'s steps, or run its microkernel at `settings`.
    pub fn new(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel_settings: &PlaneShuffleMatmulMicrokernelSettings,
        planes_target: NonZeroUsize,
    ) -> Result<Self, Decline> {
        if problem.inputs.rhs.packing().is_none() {
            return Err(MATMUL_STREAMED_INPUT_FLOAT);
        }
        let view = MatmulView::new(problem, PlaneShuffleMatmulRoutine::ROWS_KIND)?;
        view.check_reads(hw)?;
        let microkernel =
            PlaneShuffleMatmulMicrokernel::best(hw, &view.work_item(), microkernel_settings)?;
        let (columns, _) = microkernel.column_cut();
        let runs = problem.n / (microkernel.columns() * microkernel.groups_along_n());
        let planes = divisor_at_most(
            runs,
            planes_target
                .get()
                .min(hw.strip_budget(microkernel.plane_width())),
        );
        Ok(Self {
            microkernel,
            columns,
            planes,
        })
    }
}

impl Routine for PlaneShuffleMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = PlaneShuffleMatmulMicrokernel;
    type Settings = PlaneShuffleMatmulRoutineSettings;
    type Blueprint = PlaneShuffleMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's blocks ([`PlaneShuffleMatmulMicrokernel::settings`]) at four planes a cube, and
    /// its own knob, planes a cube, at the default block: one and eight, since they trade cubes
    /// for the device's compute units against a cube's size, and last a cube as full as the device
    /// holds ([`Hardware::full_cube_planes`]). The default sits on the deepest step
    /// whose step of `K` still divides a decode projection's (2048, 6144) on a wave64 plane. The
    /// blocks a row rhs wins with run on one to eight planes, and the deep block on one; a col
    /// rhs declines every one of those. The default at two rows a unit runs on four planes.
    /// Against a packed rhs it races
    /// [`packed_settings`](PlaneShuffleMatmulRoutine::packed_settings).
    ///
    /// The order is also what a caller naming the routine and no setting runs: the `PlaneShuffle`
    /// pin and the `Tile` policy launch the first setting that serves the product
    /// ([`launch_first_served_on`](MatmulRoutine::launch_first_served_on)), so a reorder changes
    /// what they run, not only the order a table measures in.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        use PlaneShuffleMatmulMicrokernelSettings as Block;
        let on = |microkernel, planes| Self::Settings {
            microkernel,
            planes: NonZeroUsize::new(planes).unwrap(),
            planes_per_worker: None,
        };
        vec![
            on(Block::DEFAULT, 4),
            on(Block::ONE_READ, 4),
            on(Block::TWO_COLUMNS, 4),
            on(Block::ONE_TRANSACTION, 4),
            on(Block::DEFAULT, 1),
            on(Block::DEFAULT, 8),
            on(Block::EIGHT_READS_ONE_TRANSACTION, 1),
            on(Block::ONE_READ_ONE_TRANSACTION, 4),
            on(Block::TWO_ROW_VECTORS, 1),
            on(Block::TWO_ROW_VECTORS, 4),
            on(Block::FOUR_ROW_VECTORS, 1),
            on(Block::FOUR_ROW_VECTORS, 4),
            on(Block::FOUR_ROW_VECTORS, 8),
            on(Block::TWO_ROWS_A_UNIT, 4),
            on(Block::DEFAULT, hw.full_cube_planes()),
        ]
    }

    /// The first of the settings for the rhs `problem` states that prepares a launch on this
    /// device: [`settings`](Routine::settings) against a float rhs,
    /// [`packed_settings`](PlaneShuffleMatmulRoutine::packed_settings) against a packed one.
    ///
    /// # Errors
    ///
    /// The last setting's decline, where none serves.
    fn prepare_first_served(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = match problem.inputs.rhs.packing() {
            Some(_) => Self::packed_settings(hw),
            None => Self::settings(hw),
        };
        first_served(
            settings
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// Nothing of its own: it walks the launch's planes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &PlaneShuffleMatmulMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Its units' steps: each group of units reads the lhs's rows along the whole of `K`, and the
    /// rhs's columns it owns, straight from global memory, once: its values, or its words and
    /// scales where it is packed. Then its microkernel, for the work.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &PlaneShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        match &problem.inputs.rhs.packing() {
            Some(packing) => Self::packed_estimate(problem, packing, blueprint, grid, estimate),
            None => Self::float_estimate(problem, blueprint, grid, estimate),
        }
    }

    /// Against a float rhs, the launch's planes in cubes side by side along `n`; against a
    /// packed one, over its block-split space, as many planes a cube as divide the runs of columns
    /// its microkernel reads (`PlaneShufflePackedPlacement`).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_single_role()?;
        match &problem.inputs.rhs.packing() {
            Some(packing) => Self::prepare_packed(hw, problem, packing, settings),
            None => Self::prepare_float(hw, problem, settings),
        }
    }
}

impl MatmulRoutine<PlaneShuffleMatmulMicrokernel> for PlaneShuffleMatmulRoutine {
    /// It holds every row, compiled in, against each step of the rhs.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Whole;

    /// Every byte of `rhs` is read strictly once per launch.
    const STREAMING_RHS: bool = true;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &PlaneShuffleMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: PlaneShuffleMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let elements = tensors.work_item().kernel_elements();
        let composed = CompositionBlueprint::for_contract(
            Scope::Plane,
            ContractMicrokernel::PlaneShuffle(Box::new(blueprint.microkernel)),
        );
        let operands = KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs);
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles; it holds no shared memory.
        unsafe {
            plane_composition_kernel::launch_unchecked::<O, cubecl::tile::launch::StoredTileOperand>(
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::MATMUL_SLAB_ROW_SCALES_IN_8_BITS;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::layout::Run;
    use cubek_microkernel::matmul::plane::PlaneShuffleKSplit;
    use cubek_microkernel::matmul::{MatmulLayout, MatmulOperands};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, OuterScaleSpread};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// Devices committing to a plane width, of 32 and of 64 units.
    fn committed() -> [Hardware; 5] {
        [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
            devices::cpu_12(),
        ]
    }

    /// A decode projection, `m` rows against a `2048 × 2048` rhs laid as `rhs_layout`.
    fn projection(m: usize, rhs_layout: MatmulLayout) -> MatmulRoutineProblem {
        MatmulRoutineProblem::dense(m, 2048, 2048, F16).laid(MatmulOperand::Rhs, rhs_layout)
    }

    /// A stack scaled by slab row prepares whether a unit decodes one row a step or two.
    #[test]
    fn a_stack_scaled_by_slab_row_prepares_at_every_step() {
        let hw = devices::strix_halo();
        let problem =
            MatmulRoutineProblem::routed_over_row_scaled_stack(OuterScaleSpread::PerSlabRow);
        let two_columns = PlaneShuffleMatmulRoutineSettings {
            microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(2, None),
            ..PlaneShuffleMatmulRoutineSettings::PACKED
        };
        let columns = |settings| {
            PlaneShuffleMatmulRoutine::prepare(&hw, &problem, settings)
                .map(|(blueprint, _)| blueprint.microkernel.columns())
        };
        assert_eq!(columns(&two_columns), Ok(2));
        assert_eq!(columns(&PlaneShuffleMatmulRoutineSettings::PACKED), Ok(1));
    }

    #[test]
    fn a_stack_scaled_by_slab_row_decoded_in_8_bits_declines() {
        let problem =
            MatmulRoutineProblem::routed_over_row_scaled_stack(OuterScaleSpread::PerSlabRow)
                .with_lhs_in(ElemType::Float(FloatKind::E4M3));
        let prepared = PlaneShuffleMatmulRoutine::prepare(
            &devices::strix_halo(),
            &problem,
            &PlaneShuffleMatmulRoutineSettings::PACKED,
        );
        assert_eq!(prepared.err(), Some(MATMUL_SLAB_ROW_SCALES_IN_8_BITS));
    }

    /// The default leads the list and no setting is listed twice.
    #[test]
    fn the_default_leads_and_no_setting_repeats() {
        let settings = PlaneShuffleMatmulRoutine::settings(&devices::strix_halo());
        assert_eq!(settings[0], PlaneShuffleMatmulRoutineSettings::DEFAULT);
        let names: std::collections::HashSet<_> =
            settings.iter().map(ToString::to_string).collect();
        assert_eq!(names.len(), settings.len());
    }

    /// Every setting prepares wherever the device commits to a plane width, and declines with its
    /// reason wherever it does not; a block of more than one column writes a col rhs's output
    /// one element at a time.
    #[test]
    fn a_setting_runs_where_the_device_commits_to_a_width() {
        let problem = projection(1, MatmulLayout::Col);
        for hw in committed()
            .into_iter()
            .chain([devices::wgpu_no_subgroups(), devices::rdna_range()])
        {
            for settings in PlaneShuffleMatmulRoutine::settings(&hw) {
                match (
                    PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings),
                    hw.plane_size().is_ok(),
                ) {
                    (Ok((blueprint, _)), true) => {
                        if settings.microkernel.columns.get() > 1 {
                            assert_eq!(blueprint.widths.out, 1, "{settings} on {hw:?}");
                        }
                    }
                    (
                        Err(
                            Decline::Unserved { why: details }
                            | Decline::CardLacks { why: details }
                            | Decline::FormatUnserved { why: details }
                            | Decline::ShapeUnserved { why: details }
                            | Decline::NotItsInput { why: details },
                        ),
                        false,
                    ) => {
                        assert_eq!(
                            details,
                            PlaneShuffleMatmulMicrokernel::decline(&settings.microkernel),
                            "{settings}"
                        )
                    }
                    (prepared, _) => panic!("{settings} on {hw:?}: {prepared:?}"),
                }
            }
        }
    }

    /// A col rhs is read down `K` beside the lhs, a line of each at a time, and written a
    /// column at a time; a row rhs is read along `N` and written a line at a time, the lhs a
    /// line of the block's depth at a time.
    #[test]
    fn the_rhs_is_read_along_the_dimension_its_buffer_runs() {
        let hw = devices::strix_halo();
        let widths = |rhs_layout| {
            let (blueprint, _) = PlaneShuffleMatmulRoutine::prepare(
                &hw,
                &projection(1, rhs_layout),
                &PlaneShuffleMatmulRoutineSettings::DEFAULT,
            )
            .expect("the default prepares on a committed wave32");
            let widths = blueprint.widths;
            (widths.lhs, widths.rhs, widths.out)
        };
        assert_eq!(widths(MatmulLayout::Col), (8, 8, 1));
        assert_eq!(widths(MatmulLayout::Row), (4, 8, 8));
    }

    /// A col rhs whose `K` no line wider than one divides binds one element at a time and runs,
    /// as a row rhs of the same shape does; a col rhs whose overhanging `K` a wide line divides
    /// is read in whole lines, its mask testing them.
    #[test]
    fn a_col_rhs_reads_whatever_width_k_allows() {
        let hw = devices::strix_halo();
        let problem = |k, rhs_layout| {
            MatmulRoutineProblem::dense(1, 2048, k, F16).laid(MatmulOperand::Rhs, rhs_layout)
        };
        let ragged = |rhs_layout| problem(2041, rhs_layout);
        let settings = PlaneShuffleMatmulRoutineSettings::DEFAULT;
        let (ragged_col, _) =
            PlaneShuffleMatmulRoutine::prepare(&hw, &ragged(MatmulLayout::Col), &settings)
                .expect("a col rhs one element wide runs");
        assert_eq!(ragged_col.widths.rhs, 1);
        assert!(
            PlaneShuffleMatmulRoutine::prepare(&hw, &ragged(MatmulLayout::Row), &settings).is_ok()
        );
        assert!(
            PlaneShuffleMatmulRoutine::prepare(&hw, &problem(2040, MatmulLayout::Col), &settings)
                .is_ok()
        );
    }

    /// A cube holds every row of the product, so the rhs is read once whatever the rows: the power
    /// of two at or above them, so every count it rounds to alike runs one kernel.
    #[test]
    fn a_cube_holds_every_row() {
        let hw = devices::strix_halo();
        let rows = |m| {
            let (blueprint, _) = PlaneShuffleMatmulRoutine::prepare(
                &hw,
                &projection(m, MatmulLayout::Col),
                &PlaneShuffleMatmulRoutineSettings::DEFAULT,
            )
            .expect("the default prepares on a committed wave32");
            (
                blueprint.microkernel.rows(),
                blueprint.partitioning.cube_space().extent(M),
            )
        };
        for m in 1..=PlaneShuffleMatmulMicrokernel::MAX_ROWS {
            let held = m.next_power_of_two();
            assert_eq!(rows(m), (held, held));
        }
    }

    /// Against a float rhs a cube holds as many planes as divide the runs of columns `n` holds, so
    /// no plane of the last cube starts past the rhs's end: a projection to fewer columns than a
    /// cube of the settings' planes reads, a gated delta net's per-head gates, laid either way.
    #[test]
    fn no_plane_starts_past_the_last_run_of_columns() {
        let hw = devices::strix_halo();
        for rhs_layout in [MatmulLayout::Col, MatmulLayout::Row] {
            let problem =
                MatmulRoutineProblem::dense(1, 48, 5120, F16).laid(MatmulOperand::Rhs, rhs_layout);
            for settings in PlaneShuffleMatmulRoutine::settings(&hw) {
                let Ok((blueprint, _)) =
                    PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
                else {
                    continue;
                };
                let microkernel = &blueprint.microkernel;
                let run = (microkernel.columns() * microkernel.groups_along_n()) as u64;
                let runs = 48u64.div_ceil(run);
                let planes = blueprint.partitioning.columns() / run;
                assert!(
                    runs.is_multiple_of(planes),
                    "{settings} on a {rhs_layout:?} rhs: {planes} planes over {runs} runs"
                );
            }
        }
    }

    /// A product of no rows, or of more than a work item holds, is declined before anything is
    /// sized to it.
    #[test]
    fn the_rows_a_work_item_holds_bound_the_product() {
        let settings = PlaneShuffleMatmulRoutineSettings::DEFAULT;
        for m in [0, PlaneShuffleMatmulMicrokernel::MAX_ROWS + 1] {
            assert!(matches!(
                PlaneShuffleMatmulRoutine::prepare(&devices::strix_halo(), &projection(m, MatmulLayout::Col), &settings),
                Err(error) if error == PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE
            ));
        }
    }

    /// The whole plane reads `K` at whatever width the device runs, and launches that wide.
    #[test]
    fn the_whole_plane_is_the_devices_width() {
        let problem = projection(1, MatmulLayout::Col);
        let settings = PlaneShuffleMatmulRoutineSettings::DEFAULT;
        let prepare = |hw: Hardware| {
            PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the default prepares on a committed width")
        };
        let (wave32, wave32_grid) = prepare(devices::strix_halo());
        let (wave64, wave64_grid) = prepare(devices::cdna_wave64());
        assert_eq!(wave32.microkernel.units_along_k(), 32);
        assert_eq!(wave64.microkernel.units_along_k(), 64);
        assert_eq!(wave32_grid.planes().width, 32);
        assert_eq!(wave64_grid.planes().width, 64);
    }

    /// A transaction's worth of units along `K` is as many col steps as one transaction holds:
    /// fewer for a deeper block, the same at every element, since a block counts reads; and one
    /// for a row rhs, whose units beside each other fill it.
    #[test]
    fn a_transactions_worth_of_units_moves_with_the_depth() {
        let hw = devices::strix_halo();
        let units = |element, depth, rhs_layout| {
            let item = MatmulView::new(
                &MatmulRoutineProblem::dense(1, 2048, 2048, element)
                    .laid(MatmulOperand::Rhs, rhs_layout),
                PlaneShuffleMatmulRoutine::ROWS_KIND,
            )
            .expect("an rhs lined along a dimension")
            .work_item();
            let plane_width = 32;
            PlaneShuffleKSplit::Run(Run::Transaction).units(&hw, &item, depth, plane_width)
        };
        let reads = |count| NonZeroUsize::new(count).unwrap();
        let f32 = ElemType::Float(FloatKind::F32);
        assert_eq!(units(F16, reads(1), MatmulLayout::Col), 8);
        assert_eq!(units(f32, reads(1), MatmulLayout::Col), 8);
        assert_eq!(units(F16, reads(2), MatmulLayout::Col), 4);
        assert_eq!(units(F16, reads(1), MatmulLayout::Row), 1);
    }

    /// `m` rows against a `k × n` rhs of `value` whose words run `along`, under `f16` block
    /// scales of 32 along the same dimension.
    fn packed(
        m: usize,
        n: usize,
        k: usize,
        along: Dimension,
        value: QuantValue,
    ) -> MatmulRoutineProblem {
        let (block, store) = match along == K {
            true => (vec![32, 1], QuantStore::PackedU32(1)),
            false => (vec![32], QuantStore::PackedU32(0)),
        };
        let scheme = QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block(block, ScaleDtype::F16)])
            .with_store(store);
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, along, [K, N]).expect("a packed rhs"),
            scheme,
        };
        MatmulRoutineProblem::packed(
            m,
            n,
            k,
            F16,
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        )
    }

    /// A q4 decode projection, `m` rows against a packed `4096 × 4096` rhs read along `k`.
    fn packed_projection(m: usize) -> MatmulRoutineProblem {
        packed(m, 4096, 4096, K, QuantValue::Q4S)
    }

    /// A single-unit-plane device whose cubes hold at most `max_units` units.
    fn single_unit_plane_with_max_units(max_units: u32) -> Hardware {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).max_units_per_cube = max_units;
        hw
    }

    /// Wide-plane devices lead with `PACKED` and list no packed setting twice.
    #[test]
    fn wide_plane_packed_settings_lead_with_packed_and_do_not_repeat() {
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
        ] {
            let settings = PlaneShuffleMatmulRoutine::packed_settings(&hw);
            assert_eq!(
                settings[0],
                PlaneShuffleMatmulRoutineSettings::PACKED,
                "{hw:?}"
            );
            let unique: std::collections::HashSet<_> = settings.iter().copied().collect();
            assert_eq!(unique.len(), settings.len(), "{hw:?}");
        }
    }

    /// Single-unit-plane devices lead with full-cube planes, include `by_block` variants, and list
    /// no packed setting twice.
    #[test]
    fn single_unit_plane_packed_settings_use_full_cube_planes_and_do_not_repeat() {
        for hw in [
            devices::cpu_12(),
            single_unit_plane_with_max_units(2),
            single_unit_plane_with_max_units(4),
        ] {
            let settings = PlaneShuffleMatmulRoutine::packed_settings(&hw);
            assert_eq!(settings[0].planes.get(), hw.full_cube_planes(), "{hw:?}");
            assert_eq!(
                settings[0].microkernel,
                PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
                "{hw:?}"
            );
            assert!(
                settings
                    .iter()
                    .all(|s| s.planes.get() == hw.full_cube_planes()),
                "{hw:?}"
            );
            assert!(settings.iter().any(|s| s.microkernel.by_block), "{hw:?}");
            let unique: std::collections::HashSet<_> = settings.iter().copied().collect();
            assert_eq!(unique.len(), settings.len(), "{hw:?}");
        }
    }

    /// On single-unit-plane devices, indexed packed settings match packed settings with no
    /// duplicates and no fixed-plane-count leftovers.
    #[test]
    fn indexed_packed_settings_match_packed_settings_on_single_unit_planes() {
        for hw in [
            devices::cpu_12(),
            single_unit_plane_with_max_units(2),
            single_unit_plane_with_max_units(4),
        ] {
            assert_eq!(
                PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw),
                PlaneShuffleMatmulRoutine::packed_settings(&hw),
                "{hw:?}"
            );
        }
    }

    /// On wide-plane devices, indexed packed settings append the `by_block` variants with no
    /// duplicates.
    #[test]
    fn indexed_packed_settings_append_by_block_on_wide_planes() {
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
        ] {
            let indexed = PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw);
            let expected = [
                PlaneShuffleMatmulRoutine::packed_settings(&hw),
                vec![
                    PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK,
                    PlaneShuffleMatmulRoutineSettings::BY_BLOCK_TWO_COLUMNS,
                ],
            ]
            .concat();
            assert_eq!(indexed, expected, "{hw:?}");
            let unique: std::collections::HashSet<_> = indexed.iter().copied().collect();
            assert_eq!(unique.len(), indexed.len(), "{hw:?}");
        }
    }

    /// A q4 word of eight values along `N` is declined where a vector holds four, and a q8 word of
    /// four is not.
    #[test]
    fn a_word_along_n_wider_than_the_output_is_declined() {
        let mut hw = devices::strix_halo();
        let prepare = |hw: &Hardware, value| {
            PlaneShuffleMatmulRoutine::prepare(
                hw,
                &packed(1, 4096, 4096, N, value),
                &PlaneShuffleMatmulRoutineSettings::PACKED,
            )
            .map(|(blueprint, _)| blueprint.widths.out)
        };
        assert_eq!(prepare(&hw, QuantValue::Q4S), Ok(8));
        devices::topology(&mut hw).max_vector_size = 4;
        assert_eq!(
            prepare(&hw, QuantValue::Q4S),
            Err(PlaneShuffleMatmulRoutine::PACKED_ROWS_WIDER_THAN_OUTPUT)
        );
        assert_eq!(prepare(&hw, QuantValue::Q8S), Ok(4));
    }

    /// Every setting prepares wherever the device commits to a plane width, one tile only where
    /// the rhs is stored in tiles, and declines with its reason wherever it does not.
    #[test]
    fn a_setting_runs_on_a_packed_rhs_where_the_device_commits_to_a_width() {
        let problem = packed_projection(1);
        for hw in committed()
            .into_iter()
            .chain([devices::wgpu_no_subgroups(), devices::rdna_range()])
        {
            for settings in PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw) {
                match (
                    PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings),
                    hw.plane_size().is_ok()
                        && PlaneShuffleMatmulRoutine::sizes_packed(&settings, &problem),
                ) {
                    (Ok(_), true) => {}
                    (
                        Err(
                            Decline::Unserved { why: details }
                            | Decline::CardLacks { why: details }
                            | Decline::FormatUnserved { why: details }
                            | Decline::ShapeUnserved { why: details }
                            | Decline::NotItsInput { why: details },
                        ),
                        false,
                    ) => {
                        assert_eq!(
                            details,
                            PlaneShuffleMatmulMicrokernel::decline(&settings.microkernel),
                            "{settings}"
                        )
                    }
                    (prepared, _) => panic!("{settings} on {hw:?}: {prepared:?}"),
                }
            }
        }
    }

    /// A `K` of one scale block, which no scale groups, gives the plane's units runs of it, and
    /// a by-block read takes the whole block: the plane walks it with one unit and lays the rest
    /// along `N`, rather than cutting it finer than a read, on both 32- and 64-wide planes.
    #[test]
    fn by_block_prepares_a_k_of_one_scale_block() {
        let problem = packed(1, 64, 32, K, QuantValue::E2M1);
        let settings = PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK;
        for hw in [devices::rtx_pro_6000(), devices::cdna_wave64()] {
            let (blueprint, _) = PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("one scale block prepares by block");
            assert_eq!(blueprint.microkernel.units_along_k(), 1, "{hw:?}");
            assert_eq!(
                blueprint.microkernel.groups_along_n(),
                hw.plane_size().expect("committed width") as usize,
                "{hw:?}"
            );
        }
    }

    /// A cube's box, the planes its order groups, holds `n` over the cubes in columns: what the
    /// estimate charges a cube, counted from the planes and not from the grid. The vocabulary-wide
    /// head spills past one grid dimension; a spare cube there would run past the last column,
    /// an edge a vectorized output cannot mask.
    #[test]
    fn a_cubes_columns_are_its_share_of_a_packed_launch() {
        let problems = [
            packed_projection(1),
            packed(1, 151_936, 1024, K, QuantValue::Q4S),
            packed(1, 4096, 4096, N, QuantValue::Q8S),
            packed(3, 1024, 2048, K, QuantValue::Q8S),
            packed(3, 96, 1024, K, QuantValue::Q4S),
        ];
        for hw in committed() {
            for problem in &problems {
                for settings in PlaneShuffleMatmulRoutine::packed_settings(&hw)
                    .into_iter()
                    .filter(|settings| PlaneShuffleMatmulRoutine::sizes_packed(settings, problem))
                {
                    let (blueprint, grid) =
                        PlaneShuffleMatmulRoutine::prepare(&hw, problem, &settings)
                            .expect("a committed width places the projection");
                    let cubes = grid.cubes().expect("a static grid");
                    let boxes = problem.n as u64 / blueprint.partitioning.columns();
                    assert_eq!(
                        blueprint.partitioning.columns() * boxes,
                        problem.n as u64,
                        "{settings} on {hw:?}"
                    );
                    // A capped launch holds at most its cap, never more cubes than boxes; an
                    // uncapped one a cube a box.
                    let cap = settings
                        .planes_per_worker
                        .zip(hw.workers())
                        .map(|(per, workers)| {
                            (per.get() * workers as usize).div_ceil(settings.planes.get()) as u64
                        });
                    match cap {
                        Some(cap) => assert_eq!(cubes, cap.min(boxes), "{settings} on {hw:?}"),
                        None => assert_eq!(cubes, boxes, "{settings} on {hw:?}"),
                    }
                }
            }
        }
    }

    /// A capped launch on a device that does not say how many compute units it has, as no wgpu
    /// adapter does, declines rather than run as the uncapped lead under a second name.
    #[test]
    fn a_device_of_no_compute_unit_count_declines_a_capped_launch() {
        let mut hw = devices::strix_halo();
        devices::topology(&mut hw).num_streaming_multiprocessors = None;
        assert_eq!(hw.workers(), None);
        assert_eq!(
            PlaneShuffleMatmulRoutine::prepare(
                &hw,
                &packed_projection(1),
                &PlaneShuffleMatmulRoutineSettings::PACKED_PERSISTENT
            )
            .err(),
            Some(PlaneShuffleMatmulRoutine::PERSISTENT_UNSIZED)
        );
    }

    /// A capped launch walks a packed rhs's one dimension of columns: a float rhs, whose planes are
    /// laid along `M` and `N` both, declines it.
    #[test]
    fn a_float_rhs_declines_a_capped_launch() {
        let settings = PlaneShuffleMatmulRoutineSettings {
            planes_per_worker: NonZeroUsize::new(32),
            ..PlaneShuffleMatmulRoutineSettings::DEFAULT
        };
        assert_eq!(
            PlaneShuffleMatmulRoutine::prepare(
                &devices::strix_halo(),
                &projection(1, MatmulLayout::Col),
                &settings
            )
            .err(),
            Some(PlaneShuffleMatmulRoutine::PERSISTENT_FLOAT)
        );
    }

    /// Every packed product whose rows round to one count held runs one kernel: the microkernel
    /// its launch compiles holds the rows it holds, not the product's.
    #[test]
    fn packed_products_holding_the_same_rows_compile_one_microkernel() {
        let hw = devices::strix_halo();
        let settings = PlaneShuffleMatmulRoutineSettings::PACKED;
        let microkernel = |m| {
            let (blueprint, _) =
                PlaneShuffleMatmulRoutine::prepare(&hw, &packed_projection(m), &settings)
                    .expect("PACKED prepares on a committed wave32");
            blueprint.microkernel
        };
        let held = microkernel(8);
        for m in 5..8 {
            assert_eq!(microkernel(m), held, "{m} rows");
        }
    }

    /// A product of no rows, or of more than a work item holds, is declined before anything is
    /// sized to it; a two-level rhs prepares as a one-level one does.
    #[test]
    fn the_rows_a_work_item_holds_bound_a_packed_product() {
        let hw = devices::strix_halo();
        let settings = PlaneShuffleMatmulRoutineSettings::PACKED;
        for m in [0, PlaneShuffleMatmulMicrokernel::MAX_ROWS + 1] {
            assert_eq!(
                PlaneShuffleMatmulRoutine::prepare(&hw, &packed_projection(m), &settings).err(),
                Some(PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE)
            );
        }
        assert!(
            PlaneShuffleMatmulRoutine::prepare(
                &hw,
                &packed_projection(PlaneShuffleMatmulMicrokernel::MAX_ROWS),
                &settings
            )
            .is_ok()
        );
    }

    /// `by_block + one_tile` settings (uncapped and persistent) prepare cleanly against NVFP4
    /// tile-order weights on wide-plane devices and decline cleanly on feature-stripped or
    /// subgroup-less adapters.
    #[test]
    fn by_block_one_tile_prepares_on_tiled_nvfp4_and_declines_without_features() {
        use cubecl::ir::UIntKind;
        use cubek_std::layout::tile_order;

        let nvfp4_tiled = |hw: &Hardware, m: usize, n: usize, k: usize| {
            let scheme = tile_order::nvfp4_scheme();
            let words = hw.load_values(ElemType::UInt(UIntKind::U32));
            let operand = Operand::of_scheme(&scheme, K, [K, N])
                .expect("one dimension a block")
                .in_tile_order(
                    tile_order::TileOrder::laid(&scheme, tile_order::TileWords::RowByRow, (128, 8))
                        .expect("NVFP4 is tile order"),
                    N,
                    words,
                )
                .expect("tile order is read");
            MatmulRoutineProblem::packed(
                m,
                n,
                k,
                F16,
                MatmulOperands {
                    rhs: Some(Packing { operand, scheme }),
                    ..MatmulOperands::all(None)
                },
            )
        };

        let one_tile_by_block = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
            .by_block()
            .one_tile();
        let settings_list = [
            PlaneShuffleMatmulRoutineSettings {
                microkernel: one_tile_by_block,
                planes: NonZeroUsize::new(4).unwrap(),
                planes_per_worker: None,
            },
            PlaneShuffleMatmulRoutineSettings {
                microkernel: one_tile_by_block,
                planes: NonZeroUsize::new(8).unwrap(),
                planes_per_worker: None,
            },
            PlaneShuffleMatmulRoutineSettings {
                microkernel: one_tile_by_block,
                planes: NonZeroUsize::new(4).unwrap(),
                planes_per_worker: NonZeroUsize::new(32),
            },
            PlaneShuffleMatmulRoutineSettings {
                microkernel: one_tile_by_block,
                planes: NonZeroUsize::new(4).unwrap(),
                planes_per_worker: NonZeroUsize::new(48),
            },
        ];

        for hw in [
            devices::rtx_pro_6000(),
            devices::strix_halo(),
            devices::m2_pro(),
        ] {
            let problem = nvfp4_tiled(&hw, 4, 256, 512);
            for settings in settings_list {
                let (blueprint, _) = PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
                    .unwrap_or_else(|e| panic!("{settings} on {hw:?}: {e:?}"));
                assert_eq!(blueprint.microkernel.units_along_k(), 8);
                assert_eq!(blueprint.microkernel.groups_along_n(), 4);
            }
        }

        let lacking = devices::lacking_every_feature(devices::rtx_pro_6000());
        for hw in [lacking, devices::wgpu_no_subgroups()] {
            let problem = nvfp4_tiled(&hw, 4, 256, 512);
            for settings in settings_list {
                let declined = PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings);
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
        }

        // Single-unit-plane CPU prepares its own packed settings cleanly without Broken.
        let cpu = devices::cpu_12();
        let cpu_problem = nvfp4_tiled(&cpu, 4, 256, 512);
        for settings in PlaneShuffleMatmulRoutine::packed_settings(&cpu) {
            let result = PlaneShuffleMatmulRoutine::prepare(&cpu, &cpu_problem, &settings);
            assert!(
                result.is_ok()
                    || matches!(
                        result,
                        Err(Decline::Unserved { .. }
                            | Decline::CardLacks { .. }
                            | Decline::FormatUnserved { .. }
                            | Decline::ShapeUnserved { .. }
                            | Decline::NotItsInput { .. })
                    ),
                "cpu {settings}: {result:?}"
            );
        }
    }
}
