use super::LoadingSchedule;
use crate::kernels::{
    MatmulBinding, MatmulBlueprint, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, DestinationLaunch, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_compose::{KernelOperandsLaunch, cube_composition_kernel};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::{
    CubeMeet, CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings,
    CubeShuffleRhsLoad,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{K, M, N, NI};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};
use std::borrow::Cow;

/// `out = lhs · rhs` with every cube owning every row of a run of the output's columns, and its
/// planes splitting the contraction between them: in software sums
/// ([`PlaneShuffleMatmulMicrokernel`](cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel)), or,
/// against a packed rhs, on the tensor cores, where an NVFP4 rhs against a 16-bit lhs holds up to
/// [`PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT`](cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT)
/// rows across its fragments at the cost of reading the rhs
/// ([`PlaneFragmentMatmulMicrokernel`](cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel)).
///
/// What a product whose runs of columns are too few to fill the device with planes wants: a
/// narrow `N` on a device of many compute units. Declines a col rhs whose
/// `K` a step of its planes does not tile, and a device that commits to no plane width; against a
/// packed rhs, what its microkernel declines
/// ([`CubeShuffleMatmulMicrokernel::decline`](cubek_std::microkernel::Microkernel::decline)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeShuffleMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulRoutineSettings {
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Cubes a compute unit the launch is capped at against a packed rhs, each cube walking a
    /// run of the boxes of columns ([`MatmulView::persistent_partitioning`]) rather than taking
    /// one: its lhs, the same from box to box, is read once a cube. A cube a box where `None`, and
    /// where the device does not say how many compute units it has: the microkernel then runs
    /// uncapped, which unlike the plane shuffle's capped launch is no other setting's kernel.
    pub cubes_per_worker: Option<NonZeroUsize>,
}

impl CubeShuffleMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
        cubes_per_worker: None,
    };

    /// The lead against a packed rhs: the software planes one read a step, four planes a cube.
    pub const PACKED: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED,
        cubes_per_worker: None,
    };
}

impl core::fmt::Display for CubeShuffleMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-shuffle-matmul {}", self.microkernel)?;
        match self.cubes_per_worker {
            Some(per) => write!(f, " cubes_per_worker={per}"),
            None => Ok(()),
        }
    }
}

pub type CubeShuffleMatmulRoutineBlueprint = MatmulBlueprint<CubeShuffleMatmulMicrokernel>;

impl CubeShuffleMatmulRoutine {
    /// The settings worth racing against a packed rhs in region-handoff routines (such as gated
    /// SwiGLU), keeping the low-M float gated-product race unchanged.
    pub(crate) fn region_packed_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
        CubeShuffleMatmulMicrokernelSettings::packed(hw)
            .into_iter()
            .map(|microkernel| CubeShuffleMatmulRoutineSettings {
                microkernel,
                cubes_per_worker: None,
            })
            .chain(Self::persistent_fragment_settings(hw))
            .chain(LoadingSchedule::MEASURED.map(LoadingSchedule::settings))
            .collect()
    }

    /// The settings worth racing against a packed rhs
    /// ([`CubeShuffleMatmulMicrokernelSettings::packed`]), persistent tensor-core fragment
    /// schedules on devices that decode each code once, the loading schedules measured fastest
    /// ([`LoadingSchedule::MEASURED`]), and additional multi-row wave-quantized schedules: what
    /// the packed few-rows table races, and what a caller naming the routine and no setting runs
    /// against a packed rhs, in this order.
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
        let mut listed = Self::region_packed_settings(hw);
        for setting in Self::extended_wave_quantized_settings(hw) {
            if !listed.contains(&setting) {
                listed.push(setting);
            }
        }
        listed
    }

    /// What a float rhs declines a setting reading by block or capping its launch with: both
    /// read a packed rhs's columns only.
    pub const PACKED_ONLY: Decline = Decline::NotItsInput {
        why: "a cube shuffle reads by block, and caps its launch, against a packed rhs only",
    };

    /// What a batched product, whose cubes are handed batches beside boxes, declines a capped
    /// launch with.
    pub const CAPPED_BATCHED: Decline = Decline::ShapeUnserved {
        why: "a cube shuffle's capped launch walks one dimension of boxes, not batches beside them",
    };

    /// What a device that does not report compute units declines a capped launch with.
    pub const PERSISTENT_UNSIZED: Decline = Decline::CardLacks {
        why: "a cube shuffle's launch is capped at cubes a compute unit, and the device does \
              not say how many compute units it has",
    };
}

impl CubeShuffleMatmulRoutine {
    /// Persistent tensor-core fragment settings on devices that decode each code once.
    fn persistent_fragment_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
        if PlaneFragmentMatmulMicrokernel::decoding_on(hw) != PlaneFragmentDecoding::EachCodeOnce {
            return Vec::new();
        }
        use PlaneFragmentRowsAlong as Rows;
        let mut settings = Vec::new();
        for rows_along in [Rows::M, Rows::N] {
            for along_n in [1, 2] {
                for planes in [8, 16] {
                    for per_worker in [2, 4] {
                        settings.push(CubeShuffleMatmulRoutineSettings {
                            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                                along_n, planes, rows_along,
                            ),
                            cubes_per_worker: Some(
                                NonZeroUsize::new(per_worker)
                                    .expect("cubes per worker is non-zero"),
                            ),
                        });
                    }
                }
            }
        }
        let multi_row_grids = [
            // Rows::M, along_m = 2, depth = 8, along_n ∈ {1, 2}, planes ∈ {8, 16}.
            (2, 1, 8, 8, Rows::M),
            (2, 1, 8, 16, Rows::M),
            (2, 2, 8, 8, Rows::M),
            (2, 2, 8, 16, Rows::M),
            // Rows::M, along_m = 2, depth = 4, along_n ∈ {1, 2}, planes = 8.
            (2, 1, 4, 8, Rows::M),
            (2, 2, 4, 8, Rows::M),
            // Rows::N, along_m = 2, depth = 8, along_n = 1, planes = 8.
            (2, 1, 8, 8, Rows::N),
            // Rows::N, along_m = 4, depth ∈ {8, 4}, along_n = 1, planes = 8.
            (4, 1, 8, 8, Rows::N),
            (4, 1, 4, 8, Rows::N),
        ];
        for (along_m, along_n, depth, planes, rows_along) in multi_row_grids {
            for per_worker in [2, 4] {
                settings.push(CubeShuffleMatmulRoutineSettings {
                    microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                        along_m, along_n, depth, planes, rows_along,
                    ),
                    cubes_per_worker: Some(
                        NonZeroUsize::new(per_worker).expect("cubes per worker is non-zero"),
                    ),
                });
            }
        }
        // Wave-quantized persistent schedules (`cpw` in {1, 3} plus `planes = 5` for 40-window K)
        // reducing tail waves on wide-SM GPUs without inflating single-box shared memory.
        let wave_quantized = [
            (1, 1, 8, 5, 1),
            (1, 1, 8, 5, 2),
            (1, 1, 8, 5, 3),
            (1, 2, 8, 5, 1),
            (1, 2, 8, 5, 3),
            (1, 1, 8, 8, 1),
            (1, 1, 8, 8, 3),
            (1, 2, 8, 8, 1),
            (1, 2, 8, 8, 3),
            (1, 1, 8, 16, 1),
            (1, 1, 8, 16, 3),
            (2, 1, 8, 5, 1),
            (2, 1, 8, 5, 3),
            (2, 1, 8, 8, 1),
            (2, 1, 8, 8, 3),
            (2, 2, 8, 8, 1),
            (2, 2, 8, 8, 3),
        ];
        for (along_m, along_n, depth, planes, per_worker) in wave_quantized {
            settings.push(CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m,
                    along_n,
                    depth,
                    planes,
                    Rows::M,
                ),
                cubes_per_worker: Some(
                    NonZeroUsize::new(per_worker).expect("cubes per worker is non-zero"),
                ),
            });
        }
        settings
    }

    /// Additional plain-matmul packed schedules targeting `M = 17..=32` wide-`N` (`along_n = 4`)
    /// persistent `InSlots` launches and exact-divisor `planes_along_k ∈ {5, 10}` splits without
    /// altering region-handoff (`gated-swiglu`) candidate sets.
    fn extended_wave_quantized_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
        if PlaneFragmentMatmulMicrokernel::decoding_on(hw) != PlaneFragmentDecoding::EachCodeOnce {
            return Vec::new();
        }
        use PlaneFragmentRowsAlong as Rows;
        let specs: &[(usize, usize, usize, usize, Option<usize>)] = &[
            // Exact-divisor 5- and 10-plane non-persistent schedules.
            (1, 1, 8, 10, None),
            (1, 2, 8, 10, None),
            (1, 4, 8, 5, None),
            (2, 2, 8, 5, None),
            (2, 4, 8, 5, None),
            // M = 17..=32 persistent InSlots schedules (eliminates tail waves and keeps
            // vectorized output width on 32×32 boxes at planes_along_k = 4, 5, 8).
            (2, 2, 8, 5, Some(1)),
            (2, 2, 8, 5, Some(2)),
            (2, 2, 8, 5, Some(3)),
            (2, 2, 4, 5, Some(1)),
            (2, 2, 4, 5, Some(2)),
            (2, 4, 8, 4, Some(1)),
            (2, 4, 8, 4, Some(2)),
            (2, 4, 8, 5, Some(1)),
            (2, 4, 8, 5, Some(2)),
            (2, 4, 8, 5, Some(3)),
            (2, 4, 8, 8, Some(1)),
            (2, 4, 8, 8, Some(2)),
            (2, 4, 8, 8, Some(3)),
        ];
        specs
            .iter()
            .map(|&(along_m, along_n, depth, planes, per_worker)| {
                CubeShuffleMatmulRoutineSettings {
                    microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                        along_m,
                        along_n,
                        depth,
                        planes,
                        Rows::M,
                    ),
                    cubes_per_worker: per_worker
                        .map(|n| NonZeroUsize::new(n).expect("cubes per worker is non-zero")),
                }
            })
            .collect()
    }

    /// [`Routine::estimate`] against a float rhs: each group of units, across the cube's
    /// planes, reads the lhs's rows along the whole of `K` and the rhs's columns it owns,
    /// straight from global memory, once; a step's planes read neighbouring slices, so a column is
    /// still read down all of `K`. Its drain, every plane adding its partial run into the
    /// accumulator atomically before the cube copies it out. Then its microkernel, for the work.
    fn float_estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let view = MatmulView::new(problem, CubeShuffleMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED);
        let (item, microkernel) = (view.work_item(), &blueprint.microkernel);
        let partitioning = &blueprint.partitioning;
        let (cube, leaf) = (&partitioning.cube_space().space, partitioning.leaf());
        let [rows, columns, k] = [M, N, K].map(|dimension| cube.extent(dimension) as u64);
        let groups = columns / leaf.extent(N) as u64;
        let planes_along_k = microkernel.planes_along_k().get() as u64;
        let k_per_stage = microkernel.step_depth(&leaf) as u64 * planes_along_k;
        let totals = problem.operand_bytes();
        let stream = |operand: MatmulOperand, elements: u64, run: u64| {
            let size = item.elements.get(operand).size() as u64;
            GlobalStream {
                bytes: elements * size,
                run_bytes: (run * size) as usize,
                operand_bytes: Some(totals.get(operand)),
            }
        };
        let (rhs_run, out_run) = match item.layouts.rhs {
            cubek_microkernel::matmul::MatmulLayout::Row => (columns, columns),
            _ => (k, 1),
        };
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (rows * columns * k) as f64,
            reads: vec![
                stream(MatmulOperand::Lhs, groups * rows * k, k),
                stream(MatmulOperand::Rhs, k * columns, rhs_run),
            ],
            writes: vec![stream(MatmulOperand::Out, rows * columns, out_run)],
            stages: k.div_ceil(k_per_stage),
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: match microkernel.meet() {
                CubeMeet::Atomic => planes_along_k * rows * columns,
                CubeMeet::InSlots => 0,
            },
        });
        microkernel.estimate(&item, &(), grid.planes(), estimate);
    }

    /// [`Routine::estimate`] against `packing`, a packed rhs: each group of units, across the
    /// cube's planes, reads the lhs's rows along the whole of `K` and the words and scales of the
    /// columns it owns, straight from global memory, once; a turn's planes read neighbouring scale
    /// blocks. Its drain, every plane adding its partial run into the accumulator. Then its
    /// microkernel, for the work.
    pub(crate) fn packed_estimate(
        problem: &MatmulRoutineProblem,
        packing: &Packing,
        blueprint: &CubeShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let view = MatmulView::new(problem, CubeShuffleMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED);
        let (item, microkernel) = (view.work_item(), &blueprint.microkernel);
        let [rows, k] = [view.rows(), problem.k].map(|extent| extent as u64);
        let leaf = blueprint.partitioning.leaf();
        let planes = microkernel.planes_along_k().get() as u64;
        let step_k = (microkernel.step_depth(&leaf) as u64 * planes).max(1);
        let cubes = grid.cubes().expect("a static grid").max(1);
        // A cube's columns, averaged over the launch: a capped launch's cube walks a run of boxes,
        // `walks` of them, one after the other, each down the whole of `K`.
        let columns = (problem.n as u64).div_ceil(cubes);
        let box_columns = blueprint.partitioning.columns().max(1);
        let walks = (problem.n as u64).div_ceil(box_columns).div_ceil(cubes);
        let groups = columns.div_ceil(microkernel.columns() as u64);
        let size = |operand: MatmulOperand| item.elements.get(operand).size() as u64;
        let lhs_row_bytes = problem.inputs.lhs.bytes(k as usize) as u64;
        let totals = problem.operand_bytes();
        // Every column of `rhs` and `out` is owned by one cube across the launch; floor-dividing
        // `totals` keeps `cubes * bytes <= distinct` on capped worker grids where `cubes` does not
        // divide `N`, preventing false re-read classification in cache working-set predictors.
        let rhs = totals.rhs / cubes;
        let rhs_run = packing.bytes(k as usize);
        let out = totals.out.div_ceil(cubes);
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
                    run_bytes: rhs_run,
                    operand_bytes: Some(totals.rhs),
                },
            ],
            writes: vec![GlobalStream {
                bytes: out,
                run_bytes: (box_columns * size(MatmulOperand::Out)) as usize,
                operand_bytes: Some(totals.out),
            }],
            stages: k.div_ceil(step_k) * walks,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: match microkernel.meet() {
                CubeMeet::Atomic => planes * rows * columns,
                CubeMeet::InSlots => 0,
            },
        });
        microkernel.estimate(&item, &(), grid.planes(), estimate);
    }

    /// [`Routine::prepare`] against a float rhs.
    fn prepare_float(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &CubeShuffleMatmulRoutineSettings,
    ) -> Result<(CubeShuffleMatmulRoutineBlueprint, Grid), Decline> {
        problem.check_plain()?;
        if settings.cubes_per_worker.is_some()
            || settings.microkernel.rhs_load() != CubeShuffleRhsLoad::AsStored
        {
            return Err(Self::PACKED_ONLY);
        }
        let view = MatmulView::new(problem, CubeShuffleMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        let microkernel = CubeShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        let partitioning = view.partitioning(
            microkernel.statement().tiling,
            &[M, N],
            CubeOrder::RowMajor,
            MatmulView::ONE_CUBE_A_BOX,
        );
        let mut vectorization = Vectorization::new();
        CubeShuffleMatmulRoutine::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint =
            MatmulBlueprint::new(hw, problem, microkernel, partitioning, vectorization, ());
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: microkernel.shared_memory(&item, blueprint.partitioning.cells()),
        };
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        Ok((blueprint, grid))
    }

    /// [`Routine::prepare`] against `packing`, a packed rhs: every row in each cube, the cubes
    /// side by side along the dimension its planes' columns land on.
    fn prepare_packed(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        packing: &Packing,
        settings: &CubeShuffleMatmulRoutineSettings,
    ) -> Result<(CubeShuffleMatmulRoutineBlueprint, Grid), Decline> {
        problem.check_outer_scales()?;
        // The problem its microkernel plans on, every packed input read as it reads it.
        let stated = MatmulView::new(problem, CubeShuffleMatmulRoutine::ROWS_KIND)?.work_item();
        let planning = CubeShuffleMatmulMicrokernel::best(hw, &stated, &settings.microkernel)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &MatmulRoutineProblem = &read;
        let packing = &problem.inputs.rhs.packing().unwrap_or(*packing);
        let view = MatmulView::new(problem, CubeShuffleMatmulRoutine::ROWS_KIND)?;
        view.check_reads(hw)?;
        let item = view.work_item();
        let microkernel = match read {
            Cow::Borrowed(_) => planning,
            Cow::Owned(_) => CubeShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?,
        };
        // A persistent cube reuses its accumulator box after box, which only the slots, opened
        // and synchronized afresh each box, do.
        let microkernel = match settings.cubes_per_worker {
            Some(_) => microkernel.with_meet(CubeMeet::InSlots),
            None => microkernel,
        };
        let columns = microkernel.column_dimension();
        let (pair, single) = (
            microkernel.row_dimension().map(|rows| [columns, rows]),
            [columns],
        );
        let cube_dimensions = pair.as_ref().map_or(&single[..], |pair| &pair[..]);
        let partitioning = match (
            settings.cubes_per_worker,
            hw.workers().and_then(|w| NonZeroUsize::new(w as usize)),
        ) {
            (Some(_), _) if !view.distributed_batch_dimensions().is_empty() => {
                return Err(Self::CAPPED_BATCHED);
            }
            (Some(_), None) => return Err(Self::PERSISTENT_UNSIZED),
            (Some(per), Some(workers)) => {
                let boxes = problem.n.div_ceil(microkernel.box_columns()).max(1);
                let cubes = per.get().saturating_mul(workers.get()).min(boxes);
                view.persistent_partitioning(
                    microkernel.statement().tiling,
                    cube_dimensions,
                    NonZeroUsize::new(cubes).expect("at least one box"),
                )
            }
            (None, _) => view.partitioning(
                microkernel.statement().tiling,
                cube_dimensions,
                CubeOrder::RowMajor,
                MatmulView::ONE_CUBE_A_BOX,
            ),
        };
        let mut blueprint =
            MatmulBlueprint::packed(hw, problem, packing, microkernel, partitioning);
        if blueprint.microkernel.meet() == CubeMeet::InSlots {
            blueprint.widths.out = Self::packed_in_slots_output_width(
                hw,
                problem,
                &blueprint.partitioning,
                blueprint.microkernel.box_columns(),
                None,
            );
        }
        let cube = CubeResources {
            plane_width: blueprint.microkernel.plane_width() as u32,
            shared_memory: blueprint.microkernel.shared_memory_for_output(
                hw,
                &item,
                blueprint.partitioning.cells(),
                problem.elements.out,
                blueprint.widths.out,
            ),
        };
        let grid = Grid::new(hw, blueprint.partitioning.as_tile(), cube)?;
        blueprint.partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            blueprint.widths,
            blueprint.block_scales,
            &grid.launch.cube_count,
        )?;
        Ok((blueprint, grid))
    }
}

impl Routine for CubeShuffleMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Settings = CubeShuffleMatmulRoutineSettings;
    type Blueprint = CubeShuffleMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's settings ([`CubeShuffleMatmulMicrokernel::settings`]): it has no knob of its
    /// own.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeShuffleMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                cubes_per_worker: None,
            })
            .collect()
    }

    /// The first of the settings for the rhs `problem` states that prepares a launch on this
    /// device: [`settings`](Routine::settings) against a float rhs,
    /// [`packed_settings`](CubeShuffleMatmulRoutine::packed_settings) against a packed one.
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

    /// Nothing of its own: it only walks the cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeShuffleMatmulMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Its walk's reads and its drain, against a float rhs or a packed one; then its
    /// microkernel, for the work.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeShuffleMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        match &problem.inputs.rhs.packing() {
            Some(packing) => Self::packed_estimate(problem, packing, blueprint, grid, estimate),
            None => Self::float_estimate(problem, blueprint, grid, estimate),
        }
    }

    /// Against a float rhs, the cubes over `M` and `N`; against a packed one, over its
    /// block-split space, every row in each cube.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        match &problem.inputs.rhs.packing() {
            Some(packing) => Self::prepare_packed(hw, problem, packing, settings),
            None => Self::prepare_float(hw, problem, settings),
        }
    }
}

impl MatmulRoutine<CubeShuffleMatmulMicrokernel> for CubeShuffleMatmulRoutine {
    /// Its planes each hold every row.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Whole;

    /// Every byte of `rhs` is read strictly once per launch.
    const STREAMING_RHS: bool = true;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &CubeShuffleMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: CubeShuffleMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let microkernel = blueprint.microkernel;
        let item = tensors.work_item();
        let elements = item.kernel_elements();
        let composed = blueprint.to_composition_blueprint(&item, microkernel.resolved());
        let operands = KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs);
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles; its shared memory is the accumulator the tile DSL sizes to the cube's run.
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
    }
}

impl CubeShuffleMatmulRoutine {
    /// Output vector width for a packed cube-shuffle launch whose planes meet in slots: up to the
    /// device's output vector ceiling (capped by `box_columns`), respecting the output buffer's row
    /// alignment, slice start alignment, `problem.n` divisibility, and any masked overhang along
    /// `NI`.
    ///
    /// When `last_arrival` is `Some((sum, partials_start_bytes))`, the width is additionally
    /// bounded by the sum element's vector ceiling and the partials workspace's start alignment so
    /// the last-arrival slots and the output share one width line for line.
    pub(crate) fn packed_in_slots_output_width(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        partitioning: &MatmulPartitioning,
        box_columns: usize,
        last_arrival: Option<(ElemType, u64)>,
    ) -> usize {
        let out = MatmulOperand::Out;
        let mut vec = Vectorization::new();
        vec.require(VectorRequirement::Aligned {
            operand: out,
            alignment: problem.alignment(out, BindingOrder::Stated),
        });
        vec.require(VectorRequirement::Aligned {
            operand: out,
            alignment: ElemAlignment::at_start(
                problem.start_bytes.out,
                problem.elements.out.size(),
            ),
        });
        vec.require(VectorRequirement::Access {
            operand: out,
            elements: box_columns,
        });
        vec.require(VectorRequirement::Access {
            operand: out,
            elements: problem.n,
        });
        if partitioning.overhangs(NI) {
            vec.require(VectorRequirement::masked(out, partitioning.space(), NI));
        }
        let ceiling = Self::constrain_last_arrival_width(
            hw,
            &mut vec,
            hw.vector_ceiling(problem.elements.out).min(box_columns),
            last_arrival,
        );
        vec.width(out, |_| ceiling)
    }

    /// Applies any last-arrival partials-workspace alignment and sum-element ceiling constraints
    /// to `vec`, returning the resulting vector width ceiling.
    fn constrain_last_arrival_width(
        hw: &Hardware,
        vec: &mut Vectorization<MatmulOperand>,
        ceiling: usize,
        last_arrival: Option<(ElemType, u64)>,
    ) -> usize {
        let Some((sum, partials_start_bytes)) = last_arrival else {
            return ceiling;
        };
        let out = MatmulOperand::Out;
        let sum_ceiling = hw.vector_ceiling(sum);
        vec.require(VectorRequirement::Access {
            operand: out,
            elements: sum_ceiling,
        });
        vec.require(VectorRequirement::Aligned {
            operand: out,
            alignment: ElemAlignment::at_start(partials_start_bytes, sum.size()),
        });
        ceiling.min(sum_ceiling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::tile::launch::CopyEngine;
    use cubek_microkernel::matmul::cube::CubeShufflePlaneSettings;
    use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
    use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
    use cubek_microkernel::matmul::{MatmulLayout, MatmulOperands};
    use cubek_std::devices;
    use cubek_std::layout::stored::Operand;
    use cubek_std::layout::tile_order;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// The `K` of qwen3-1.7b's decode projections: 2048 for `qkv`, `o`, `gate` and `up`, 6144
    /// for `down`.
    const PROJECTION_KS: [usize; 2] = [2048, 6144];

    /// `m` rows against a `k × 2048` rhs laid as `rhs_layout`.
    fn projection(m: usize, k: usize, rhs_layout: MatmulLayout) -> MatmulRoutineProblem {
        MatmulRoutineProblem::dense(m, 2048, k, F16).laid(MatmulOperand::Rhs, rhs_layout)
    }

    /// On a device lacking every feature it reads (planes, stores reaching other cubes, atomics),
    /// every setting it lists on the device that has them declines as unsupported: its planes
    /// meet in shared memory, which needs a plane width the device commits to.
    #[test]
    fn every_setting_declines_lacking_every_feature() {
        let full = devices::strix_halo();
        let lacking = devices::lacking_every_feature(full.clone());
        let problem = projection(1, PROJECTION_KS[0], MatmulLayout::Col);
        for settings in CubeShuffleMatmulRoutine::settings(&full) {
            let declined = CubeShuffleMatmulRoutine::prepare(&lacking, &problem, &settings);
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

    /// A float rhs declines a setting only a packed rhs runs: software planes loading the rhs a
    /// scale block at a time.
    #[test]
    fn a_float_rhs_declines_a_setting_loading_by_block() {
        let settings = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED.by_block(),
            cubes_per_worker: None,
        };
        let declined = CubeShuffleMatmulRoutine::prepare(
            &devices::strix_halo(),
            &projection(1, PROJECTION_KS[0], MatmulLayout::Col),
            &settings,
        );
        assert_eq!(declined.err(), Some(CubeShuffleMatmulRoutine::PACKED_ONLY));
    }

    /// The default leads the list and no setting is listed twice.
    #[test]
    fn the_default_leads_and_no_setting_repeats() {
        let settings = CubeShuffleMatmulRoutine::settings(&devices::strix_halo());
        assert_eq!(settings[0], CubeShuffleMatmulRoutineSettings::DEFAULT);
        let names: std::collections::HashSet<_> =
            settings.iter().map(ToString::to_string).collect();
        assert_eq!(names.len(), settings.len());
    }

    /// Every setting prepares every decode projection's col rhs where the device commits to a
    /// plane width, on a wave32 plane and on a wave64 one, its planes meeting atomically or in
    /// turns, and declines with its reason everywhere else.
    #[test]
    fn a_setting_runs_where_the_device_commits_to_a_plane_width() {
        for (hw, k) in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
            devices::cpu_12(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
        ]
        .into_iter()
        .flat_map(|hw| PROJECTION_KS.map(|k| (hw.clone(), k)))
        {
            let problem = projection(1, k, MatmulLayout::Col);
            let adds = hw.plane_size().is_ok();
            for settings in CubeShuffleMatmulRoutine::settings(&hw) {
                match (
                    CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings),
                    adds,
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
                        assert_eq!(details, CubeShuffleMatmulMicrokernel::DECLINE, "{settings}")
                    }
                    (prepared, _) => panic!("{settings} at k={k} on {hw:?}: {prepared:?}"),
                }
            }
        }
    }

    /// The cube's planes split `K`: a cube launches all of them, holds the accumulator over its
    /// run, and each walk step covers every plane's slice.
    #[test]
    fn the_planes_split_the_contraction_and_add_in_shared_memory() {
        let hw = devices::strix_halo();
        let (blueprint, grid) = CubeShuffleMatmulRoutine::prepare(
            &hw,
            &projection(8, 6144, MatmulLayout::Col),
            &CubeShuffleMatmulRoutineSettings::DEFAULT,
        )
        .expect("the default prepares on a committed wave32 with shared atomics");
        let (microkernel, partitioning) = (blueprint.microkernel, &blueprint.partitioning);
        let planes_along_k = microkernel.planes_along_k().get();
        assert_eq!(grid.planes().count, planes_along_k);
        assert_eq!(grid.planes().width, 32);
        let cube = partitioning.cube_space().space;
        assert_eq!(cube.extent(K), 6144);
        assert_eq!(microkernel.meet(), CubeMeet::InSlots);
        assert_eq!(
            grid.shared_memory,
            planes_along_k * 8 * cube.extent(N) * core::mem::size_of::<f32>()
        );
    }

    /// A col rhs is read down `K` beside the lhs in vectors and writes the output an element at a
    /// time; a row rhs is read along `N` in vectors while the lhs reads scalar steps along `K`,
    /// and writes the output in vectors along `N`.
    #[test]
    fn a_col_and_row_rhs_are_read_in_vectors() {
        let hw = devices::strix_halo();
        let settings = CubeShuffleMatmulRoutineSettings::DEFAULT;
        let (blueprint, _) = CubeShuffleMatmulRoutine::prepare(
            &hw,
            &projection(1, 2048, MatmulLayout::Col),
            &settings,
        )
        .expect("the default prepares on a committed wave32 with shared atomics");
        let widths = blueprint.widths;
        assert_eq!((widths.lhs, widths.rhs, widths.out), (8, 8, 1));
        let row = projection(1, 2048, MatmulLayout::Row);
        let (row_bp, _) = CubeShuffleMatmulRoutine::prepare(&hw, &row, &settings)
            .expect("row rhs prepares with planes splitting K");
        let row_widths = row_bp.widths;
        assert_eq!((row_widths.lhs, row_widths.rhs, row_widths.out), (1, 8, 8));
    }

    /// A product of no rows, or of more than a work item holds, is declined before anything is
    /// sized to it.
    #[test]
    fn the_rows_a_work_item_holds_bound_the_product() {
        let settings = CubeShuffleMatmulRoutineSettings::DEFAULT;
        for m in [0, PlaneShuffleMatmulMicrokernel::MAX_ROWS + 1] {
            assert!(matches!(
                CubeShuffleMatmulRoutine::prepare(
                    &devices::strix_halo(),
                    &projection(m, 2048, MatmulLayout::Col),
                    &settings
                ),
                Err(error) if error == CubeShuffleMatmulMicrokernel::PACKED_ROWS_OUT_OF_RANGE
            ));
        }
    }

    /// An H100 whose only matrix instruction is the manual mma the tensor-core plane contracts
    /// on, the 16-bit `16 × 8 × 16`.
    fn tensor_cores() -> Hardware {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        };
        devices::offering_mma(devices::bare_h100(), [shape])
    }

    /// `m` rows against an NVFP4 `k × n` rhs in tile order, read as `hw` loads it.
    fn nvfp4(hw: &Hardware, m: usize, n: usize, k: usize) -> MatmulRoutineProblem {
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
        let packing = Packing { operand, scheme };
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

    /// The packed settings whose planes are tensor-core planes, on `hw`.
    fn fragment_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
        CubeShuffleMatmulRoutine::packed_settings(hw)
            .into_iter()
            .filter(|settings| {
                matches!(
                    settings.microkernel.plane,
                    CubeShufflePlaneSettings::Fragment(_)
                )
            })
            .collect()
    }

    /// `planes_along_k` tensor-core planes of `along_n` fragments each.
    fn fragments(along_n: usize, planes_along_k: usize) -> CubeShuffleMatmulRoutineSettings {
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::new(
                CubeShufflePlaneSettings::Fragment(
                    PlaneFragmentMatmulMicrokernelSettings::windowed(along_n, 8),
                ),
                planes_along_k,
            ),
            cubes_per_worker: None,
        }
    }

    /// Against a packed rhs the packed lead leads, and no setting is listed twice, software or
    /// tensor-core.
    #[test]
    fn the_packed_lead_leads_and_no_packed_setting_repeats() {
        let packed = CubeShuffleMatmulRoutine::packed_settings(&tensor_cores());
        assert_eq!(packed[0], CubeShuffleMatmulRoutineSettings::PACKED);
        let names: std::collections::HashSet<_> = packed.iter().map(ToString::to_string).collect();
        assert_eq!(names.len(), packed.len());
    }

    /// Every tensor-core setting prepares on a device offering the 16-bit `16 × 8 × 16`
    /// instruction whenever its `along_m` matches the row bucket's fragment count (up to 32 rows),
    /// on each of a decode's projections; and declines with its plane's reason where the device
    /// offers no such instruction.
    #[test]
    fn a_fragment_setting_runs_where_the_device_offers_the_instruction() {
        let shapes = [(6144, 2560), (2560, 4096), (9728, 2560), (2560, 9728)];
        let hw = tensor_cores();
        let fragment_settings = fragment_settings(&hw);
        assert!(!fragment_settings.is_empty());
        for m in [1usize, 3, 8, 11, 16, 17, 25, 32] {
            let bucket = m.next_power_of_two();
            for (n, k) in shapes {
                for settings in &fragment_settings {
                    let (rows_along, along_m) = match settings.microkernel.plane {
                        CubeShufflePlaneSettings::Fragment(fragment) => {
                            (fragment.rows_along, fragment.along_m.get())
                        }
                        CubeShufflePlaneSettings::Shuffle(_) => (PlaneFragmentRowsAlong::M, 1),
                    };
                    let rows_edge = match rows_along {
                        PlaneFragmentRowsAlong::M => 16,
                        PlaneFragmentRowsAlong::N => 8,
                    };
                    let expected_ok = along_m == bucket.div_ceil(rows_edge);
                    let result =
                        CubeShuffleMatmulRoutine::prepare(&hw, &nvfp4(&hw, m, n, k), settings);
                    assert_eq!(
                        result.is_ok(),
                        expected_ok,
                        "{m}x{n}x{k} at {settings}: {result:?}"
                    );
                }
            }
        }
        for other in [devices::rdna_range(), devices::bare_h100()] {
            for settings in &fragment_settings {
                match CubeShuffleMatmulRoutine::prepare(
                    &other,
                    &nvfp4(&other, 8, 2560, 4096),
                    settings,
                ) {
                    Err(
                        Decline::Unserved { why }
                        | Decline::CardLacks { why }
                        | Decline::FormatUnserved { why }
                        | Decline::ShapeUnserved { why }
                        | Decline::NotItsInput { why },
                    ) => {
                        assert_eq!(
                            Some(why),
                            CubeShuffleMatmulMicrokernel::FRAGMENT_UNDECODED.why(),
                            "{other:?}"
                        )
                    }
                    prepared => panic!("{other:?} at {settings}: {prepared:?}"),
                }
            }
        }
    }

    /// Past `MAX_PACKED_ROW_COUNT` (32) rows a tensor-core setting declines before anything is
    /// sized to it, multi-row settings serve 17..=32 rows, and from nine rows on only the
    /// tensor-core planes serve a packed rhs.
    #[test]
    fn the_rows_of_a_fragment_bound_a_packed_product() {
        let hw = tensor_cores();
        let problem = |m| nvfp4(&hw, m, 2560, 4096);
        let fragment_1 = fragments(1, 8);
        let fragment_m2 = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                1,
                8,
                8,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let fragment_n4 = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                4,
                1,
                8,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(17), &fragment_1).is_err());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(12), &fragment_1).is_ok());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(17), &fragment_m2).is_ok());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(32), &fragment_m2).is_ok());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(33), &fragment_m2).is_err());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(17), &fragment_n4).is_ok());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(32), &fragment_n4).is_ok());
        assert!(CubeShuffleMatmulRoutine::prepare(&hw, &problem(33), &fragment_n4).is_err());
        assert!(
            CubeShuffleMatmulRoutine::prepare(
                &hw,
                &problem(12),
                &CubeShuffleMatmulRoutineSettings::PACKED
            )
            .is_err()
        );
    }

    /// Row counts in one bucket lay the launch out alike: the comptime values a cube shuffle launch
    /// takes against an NVFP4 rhs are equal at 5 rows and at 8 (single-fragment), at 9 and 16 for
    /// `RowsAlong::N` (`along_m = 2`), and at 17 and 32 for multi-row `RowsAlong::M` (`along_m = 2`)
    /// and `RowsAlong::N` (`along_m = 4`).
    #[test]
    fn row_counts_in_one_bucket_launch_equal_comptime_values() {
        use cubek_std::matmul_dimensions::MI;

        let hw = tensor_cores();
        let launched = |rows, settings: &CubeShuffleMatmulRoutineSettings| {
            let problem = nvfp4(&hw, rows, 2560, 4096);
            let (blueprint, _) = CubeShuffleMatmulRoutine::prepare(&hw, &problem, settings)
                .unwrap_or_else(|error| panic!("{rows} rows at {settings}: {error:?}"));
            let view = MatmulView::new(&problem, CubeShuffleMatmulRoutine::ROWS_KIND)
                .expect(MatmulView::PREPARED);
            let blocks = view
                .blocks()
                .expect("an NVFP4 rhs splits the product into blocks");
            let item = view.work_item();
            let compiled = blueprint
                .partitioning
                .kernel_compiling(&blocks.scaled_dimensions());
            let extents: Vec<_> = compiled
                .space()
                .extents()
                .filter(|&(dimension, _)| dimension != MI)
                .collect();
            let microkernel = blueprint.microkernel;
            (
                (compiled.levels().to_vec(), extents),
                microkernel.resolved(),
                microkernel.reads(&item),
                blueprint.partitioning.shares_boxes(),
                blueprint.widths,
            )
        };
        for settings in [CubeShuffleMatmulRoutineSettings::PACKED, fragments(1, 8)] {
            assert_eq!(launched(5, &settings), launched(8, &settings), "{settings}");
        }
        let n_two = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                1,
                8,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        assert_eq!(launched(9, &n_two), launched(16, &n_two), "{n_two}");
        let m_two = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                2,
                8,
                8,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let n_four = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                4,
                1,
                4,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        for settings in [m_two, n_four] {
            assert_eq!(
                launched(17, &settings),
                launched(32, &settings),
                "{settings}"
            );
        }
    }

    /// Two fragments a plane narrow to one where `n` is an odd number of eights, and the planes
    /// along `K` to the windows a short `K` holds.
    #[test]
    fn the_fragment_settings_narrow_to_what_the_rhs_closes() {
        let hw = tensor_cores();
        let (blueprint, _) =
            CubeShuffleMatmulRoutine::prepare(&hw, &nvfp4(&hw, 8, 8 * 3, 512), &fragments(2, 16))
                .expect("a narrow rhs prepares");
        assert_eq!(blueprint.microkernel.columns(), 8);
        assert_eq!(blueprint.microkernel.planes_along_k().get(), 4);
    }

    /// An RTX PRO 6000 offering the 16-bit `16 × 8 × 16` manual mma for `f16` and `bf16`.
    fn rtx_pro_6000_tensor_cores() -> Hardware {
        let f32 = ElemType::Float(FloatKind::F32);
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [FloatKind::F16, FloatKind::BF16].map(|kind| MmaConfig {
                a_type: ElemType::Float(kind),
                b_type: ElemType::Float(kind),
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }),
        )
    }

    /// `PlaneFragmentRowsAlong::N` prepares 1..=8 rows with `16 * along_n` columns per plane and
    /// declines 9..=16 rows.
    #[test]
    fn rows_along_n_prepares_eight_rows_with_sixteen_columns_per_fragment() {
        let hw = rtx_pro_6000_tensor_cores();
        for along_n in [1, 2] {
            let settings = CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                    along_n,
                    8,
                    PlaneFragmentRowsAlong::N,
                ),
                cubes_per_worker: None,
            };
            for m in 1..=8 {
                let (blueprint, _) =
                    CubeShuffleMatmulRoutine::prepare(&hw, &nvfp4(&hw, m, 256, 4096), &settings)
                        .unwrap_or_else(|e| panic!("m={m}, along_n={along_n}: {e:?}"));
                assert_eq!(blueprint.microkernel.columns(), 16 * along_n);
                assert_eq!(
                    blueprint.microkernel.rows_along(),
                    PlaneFragmentRowsAlong::N
                );
            }
            for m in 9..=16 {
                assert!(
                    CubeShuffleMatmulRoutine::prepare(&hw, &nvfp4(&hw, m, 256, 4096), &settings)
                        .is_err(),
                    "m={m}, along_n={along_n} should decline"
                );
            }
        }
    }

    /// Turn and window counts along `K` quantize cleanly via `divisor_at_most` on `K ∈ {4096,
    /// 5120, 32768}` across target devices, with prime-turn fallback preserving valid preparation.
    #[test]
    fn divisor_quantizes_planes_along_k_across_shapes_and_devices() {
        let rtx = rtx_pro_6000_tensor_cores();
        let h100 = tensor_cores();
        let medium = LoadingSchedule::ONE_TILE_MEDIUM_PERSISTENT.settings();
        for hw in [&rtx, &h100, &devices::rdna4(), &devices::strix_halo()] {
            for (k, expected) in [(4096, 16), (5120, 10), (32768, 16)] {
                let (blueprint, _) =
                    CubeShuffleMatmulRoutine::prepare(hw, &nvfp4(hw, 4, 256, k), &medium)
                        .unwrap_or_else(|e| panic!("k={k}: {e:?}"));
                assert_eq!(blueprint.microkernel.planes_along_k().get(), expected);
            }
        }
        // Prime-turn shape (k = 640 -> 5 windows of 128) with target 4 falls back to 4.
        let frag_n = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                1,
                4,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        let (blueprint, _) =
            CubeShuffleMatmulRoutine::prepare(&rtx, &nvfp4(&rtx, 4, 256, 640), &frag_n)
                .expect("prime-window shape falls back cleanly");
        assert_eq!(blueprint.microkernel.planes_along_k().get(), 4);
    }

    /// Small boxes default to [`CubeMeet::InSlots`] (up to 16 KiB) while large uncapped boxes fall
    /// back to [`CubeMeet::Atomic`], and persistent boxes always use [`CubeMeet::InSlots`].
    #[test]
    fn small_boxes_meet_in_slots_and_large_uncapped_boxes_meet_atomically() {
        let hw = rtx_pro_6000_tensor_cores();
        let problem_8 = nvfp4(&hw, 8, 256, 4096);
        let problem_32 = nvfp4(&hw, 32, 256, 4096);
        let small = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                1,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        // 32 × 16 cells × 8 planes × 4 B = 16 KiB == MAX_SMALL_BOX_SLOT_BYTES -> InSlots.
        let medium_multi_row = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                2,
                8,
                8,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        // 32 × 16 cells × 16 planes × 4 B = 32 KiB > MAX_SMALL_BOX_SLOT_BYTES -> Atomic uncapped.
        let large_uncapped = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                2,
                2,
                8,
                16,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let large_persistent = CubeShuffleMatmulRoutineSettings {
            cubes_per_worker: Some(NonZeroUsize::new(2).unwrap()),
            ..large_uncapped
        };

        let (bp_small, grid_small) =
            CubeShuffleMatmulRoutine::prepare(&hw, &problem_8, &small).expect("small box prepares");
        assert_eq!(bp_small.microkernel.meet(), CubeMeet::InSlots);
        assert_eq!(bp_small.widths.out, 8);
        assert_eq!(
            grid_small.shared_memory,
            8 * 128 * 4 + 128 * 2 + CopyEngine::TMA_STAGE_ALIGNMENT
        );

        let (bp_medium, grid_medium) =
            CubeShuffleMatmulRoutine::prepare(&hw, &problem_32, &medium_multi_row)
                .expect("16 KiB multi-row box prepares");
        assert_eq!(bp_medium.microkernel.meet(), CubeMeet::InSlots);
        assert_eq!(bp_medium.widths.out, 8);
        assert_eq!(
            grid_medium.shared_memory,
            8 * 512 * 4 + 512 * 2 + CopyEngine::TMA_STAGE_ALIGNMENT
        );

        let (bp_large, grid_large) =
            CubeShuffleMatmulRoutine::prepare(&hw, &problem_32, &large_uncapped)
                .expect("large uncapped box prepares");
        assert_eq!(bp_large.microkernel.meet(), CubeMeet::Atomic);
        assert_eq!(bp_large.widths.out, 1);
        assert_eq!(grid_large.shared_memory, 512 * 4);

        let (bp_pers, grid_pers) =
            CubeShuffleMatmulRoutine::prepare(&hw, &problem_32, &large_persistent)
                .expect("large persistent box prepares");
        assert_eq!(bp_pers.microkernel.meet(), CubeMeet::InSlots);
        assert_eq!(bp_pers.widths.out, 8);
        assert_eq!(
            grid_pers.shared_memory,
            16 * 512 * 4 + 512 * 2 + CopyEngine::TMA_STAGE_ALIGNMENT
        );
    }

    /// A device that cannot re-view its staged box as vectors holds a packed copy of it too.
    #[test]
    fn a_staged_box_the_device_cannot_re_view_holds_a_packed_copy() {
        let mut hw = rtx_pro_6000_tensor_cores();
        devices::features(&mut hw).memory_reinterpret = false;
        let settings = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                1,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        let (blueprint, grid) =
            CubeShuffleMatmulRoutine::prepare(&hw, &nvfp4(&hw, 8, 256, 4096), &settings)
                .expect("small box prepares");
        assert_eq!(blueprint.widths.out, 8);
        assert_eq!(
            grid.shared_memory,
            8 * 128 * 4 + 128 * 2 + CopyEngine::TMA_STAGE_ALIGNMENT + 128 * 2
        );
    }

    /// Every packed setting prepares or declines cleanly (never `Broken`) across devices ranging
    /// from feature-stripped and subgroup-less adapters to `m2_pro`, `cpu_12`, and
    /// `rtx_pro_6000`.
    #[test]
    fn packed_settings_prepare_or_decline_cleanly_across_devices() {
        let rtx = rtx_pro_6000_tensor_cores();
        let lacking = devices::lacking_every_feature(rtx.clone());
        let wgpu = devices::wgpu_no_subgroups();
        let m2 = devices::m2_pro();
        let cpu = devices::cpu_12();

        // Devices lacking a committed plane width decline every packed setting with a sentence.
        for hw in [&lacking, &wgpu] {
            let problem = nvfp4(hw, 4, 256, 4096);
            for settings in CubeShuffleMatmulRoutine::packed_settings(&rtx) {
                let declined = CubeShuffleMatmulRoutine::prepare(hw, &problem, &settings);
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

        // Committed devices never produce Broken; on rtx_pro_6000 every packed setting serves at
        // least one row bucket in {4, 16, 32}.
        for (hw, every_setting_serves) in [(&rtx, true), (&m2, false), (&cpu, false)] {
            let problems = [4, 16, 32].map(|m| nvfp4(hw, m, 256, 4096));
            let mut served = 0usize;
            for settings in CubeShuffleMatmulRoutine::packed_settings(hw) {
                let mut setting_served = false;
                for problem in &problems {
                    match CubeShuffleMatmulRoutine::prepare(hw, problem, &settings) {
                        Ok(_) => setting_served = true,
                        Err(decline) if !decline.is_broken() => {}
                        Err(broken) => panic!("{settings} returned broken decline: {broken:?}"),
                    }
                }
                if setting_served {
                    served += 1;
                } else {
                    assert!(
                        !every_setting_serves,
                        "{settings} served no row bucket in [4, 16, 32] on rtx"
                    );
                }
            }
            assert!(served > 0, "expected at least one packed setting to serve");
        }
    }

    /// Tensor-core fragments at `depth = 8` widen tile-ordered NVFP4 row-by-row loads to 32
    /// values (four `u32` words = 128 bits) while capping float `lhs` to `hw.vector_ceiling` (8 on
    /// CUDA), whereas `depth = 4` stays at 16 values (two `u32` words = 64 bits).
    #[test]
    fn fragment_depth_eight_widens_nvfp4_rhs_to_thirty_two_and_caps_lhs() {
        let mut hw = rtx_pro_6000_tensor_cores();
        devices::topology(&mut hw).max_vector_size = usize::MAX;
        assert_eq!(hw.vector_ceiling(F16), 8);
        let problem = nvfp4(&hw, 8, 256, 5120);
        let depth8 = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                1,
                8,
                5,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let depth4 = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                1,
                4,
                8,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };

        let (bp8, _) = CubeShuffleMatmulRoutine::prepare(&hw, &problem, &depth8)
            .expect("depth=8 prepares on NVFP4 tiles");
        assert_eq!(bp8.widths.rhs, 32);
        assert_eq!(bp8.widths.lhs, 8);
        assert_eq!(bp8.microkernel.planes_along_k().get(), 5);

        let (bp4, _) = CubeShuffleMatmulRoutine::prepare(&hw, &problem, &depth4)
            .expect("depth=4 prepares on NVFP4 tiles");
        assert_eq!(bp4.widths.rhs, 16);
        assert_eq!(bp4.widths.lhs, 8);
    }

    /// Persistent software `CubeShuffle` caps launched cubes against `box_columns()`
    /// (`columns * groups_along_n`) rather than per-unit `columns()`.
    #[test]
    fn persistent_software_shuffle_caps_cubes_by_box_columns() {
        let hw = rtx_pro_6000_tensor_cores();
        // `n = 256` with `ONE_TILE_COMPACT_PERSISTENT` (`columns = 1, groups_along_n = 4` -> 4
        // columns per box -> 64 boxes total; `cpw * workers = 4 * 188 = 752` must cap at 64).
        let problem = nvfp4(&hw, 4, 256, 4096);
        let settings = LoadingSchedule::ONE_TILE_COMPACT_PERSISTENT.settings();
        let (blueprint, grid) = CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
            .expect("compact persistent prepares");
        assert_eq!(blueprint.microkernel.box_columns(), 4);
        assert_eq!(grid.cubes(), Some(64));
    }

    /// `CubeShuffleMatmulRoutine` and `PlaneShuffleMatmulRoutine` mark `rhs` (and its non-scalar
    /// block scales) as streaming while keeping `lhs` cached, whereas `CubeStaged` /
    /// `UnitRegisters` leave both inputs unstreamed.
    #[test]
    fn shuffle_routines_stream_rhs_and_keep_lhs_cached() {
        use crate::kernels::tensor::{PlainTensor, StoredTensor};
        use crate::kernels::{
            MatmulRoutine, PlaneShuffleMatmulRoutine, UnitRegistersMatmulRoutine,
        };
        use cubecl::ir::attributes::streaming_buffer_positions;
        use cubecl::ir::{AddressType, settings};
        use cubecl::prelude::{KernelBuilder, KernelLauncher, KernelSettings, LaunchArg};
        use cubecl::tile::TileTensor;
        use cubek_test_utils::client;

        let kernel_settings = || {
            KernelSettings::new(
                settings::Dim3::new_single(),
                settings::ExecutionMode::Checked,
                AddressType::U32,
            )
        };
        let streamed_buffers = |arg: TileTensorLaunch| {
            let mut launcher = KernelLauncher::new(kernel_settings());
            let compiled = TileTensor::register(arg, &mut launcher);
            let mut builder = KernelBuilder::new(kernel_settings());
            TileTensor::expand(&compiled, &mut builder);
            let scope = &builder.scope;
            streaming_buffer_positions(scope.ctx(), scope.state().entry_func)
        };

        let client = client();
        let hw = Hardware::from_client(&client);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let lhs = StoredTensor::plain(PlainTensor::zeros(&client, &[4, 128], [128, 1], f32_elem));
        let rhs_col =
            StoredTensor::plain(PlainTensor::zeros(&client, &[128, 64], [1, 128], f32_elem));

        let tensors =
            MatmulTensors::new(&client, lhs.clone(), rhs_col.clone(), MatmulRowsKind::Whole)
                .expect("whole-row float tensors");
        let (cube_bp, cube_grid) =
            CubeShuffleMatmulRoutine::prepare_first_served(&hw, &tensors.problem())
                .expect("cube shuffle prepares on cpu");
        let cube_binding = tensors
            .bind(&cube_bp, &cube_grid)
            .expect("cube shuffle binds")
            .with_streaming_rhs(CubeShuffleMatmulRoutine::STREAMING_RHS);
        assert!(streamed_buffers(cube_binding.lhs).is_empty());
        assert_eq!(streamed_buffers(cube_binding.rhs), vec![0]);

        let (plane_bp, plane_grid) =
            PlaneShuffleMatmulRoutine::prepare_first_served(&hw, &tensors.problem())
                .expect("plane shuffle prepares on cpu");
        let plane_binding = tensors
            .bind(&plane_bp, &plane_grid)
            .expect("plane shuffle binds")
            .with_streaming_rhs(PlaneShuffleMatmulRoutine::STREAMING_RHS);
        assert!(streamed_buffers(plane_binding.lhs).is_empty());
        assert_eq!(streamed_buffers(plane_binding.rhs), vec![0]);

        let tiled = MatmulTensors::new(&client, lhs, rhs_col, MatmulRowsKind::Tiled)
            .expect("tiled float tensors");
        let (unit_bp, unit_grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &tiled.problem())
                .expect("unit registers prepares");
        let unit_binding = tiled
            .bind(&unit_bp, &unit_grid)
            .expect("unit registers binds")
            .with_streaming_rhs(UnitRegistersMatmulRoutine::STREAMING_RHS);
        assert!(streamed_buffers(unit_binding.lhs).is_empty());
        assert!(streamed_buffers(unit_binding.rhs).is_empty());
    }

    /// `BF16 × NVFP4` `CubeShuffleMatmulRoutine::prepare` with `InSlots` vectorizes `widths.out`
    /// to `8` for `box_n ∈ {8, 16, 32}` on `rtx_pro_6000` (with CUDA's unbounded `max_vector_size`,
    /// `memory_reinterpret`, and `alignment`), and narrows cleanly on unaligned `n`, unaligned
    /// output slice starts, col-major outputs, and `CubeMeet::Atomic`.
    #[test]
    fn packed_in_slots_vectorizes_output_width_and_respects_alignment() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let mut hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: bf16,
                b_type: bf16,
                cd_type: f32_elem,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        // CUDA reports `max_vector_size = usize::MAX`, `memory_reinterpret = true`, and
        // `alignment = true`, giving `hw.vector_ceiling(BF16) == 8` and zero-copy widening.
        devices::topology(&mut hw).max_vector_size = usize::MAX;
        devices::features(&mut hw).memory_reinterpret = true;
        devices::features(&mut hw).alignment = true;
        assert_eq!(hw.vector_ceiling(bf16), 8);

        let nvfp4_bf16 = |n: usize| {
            let scheme = tile_order::nvfp4_scheme();
            let packing = Packing {
                operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 groups K"),
                scheme,
            };
            MatmulRoutineProblem::packed(
                8,
                n,
                5120,
                bf16,
                MatmulOperands {
                    rhs: Some(packing),
                    ..MatmulOperands::all(None)
                },
            )
        };

        // `box_n ∈ {8, 16, 32}` (`along_n ∈ {1, 2, 4}` for `Rows::M`): all reach `widths.out == 8`
        // with zero extra packed staging buffer (`memory_reinterpret + alignment`).
        let aligned = nvfp4_bf16(5120);
        for along_n in [1usize, 2, 4] {
            let settings = CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    1,
                    along_n,
                    8,
                    4,
                    PlaneFragmentRowsAlong::M,
                ),
                cubes_per_worker: Some(NonZeroUsize::new(2).unwrap()),
            };
            let (bp, grid) =
                CubeShuffleMatmulRoutine::prepare(&hw, &aligned, &settings).expect("prepares");
            assert_eq!(bp.microkernel.meet(), CubeMeet::InSlots);
            assert_eq!(bp.microkernel.box_columns(), 8 * along_n);
            assert_eq!(bp.widths.out, 8, "along_n={along_n}");
            let cells = bp.partitioning.cells();
            assert_eq!(
                grid.shared_memory,
                4 * cells * 4 + cells * 2 + cubecl::tile::launch::CopyEngine::TMA_STAGE_ALIGNMENT
            );
        }

        // Unaligned `start_bytes.out` narrows `widths.out` safely.
        let settings_box16 = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                2,
                8,
                4,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: Some(NonZeroUsize::new(2).unwrap()),
        };
        for (start_bytes, expected) in [(0u64, 8), (8, 4), (4, 2), (2, 1)] {
            let mut problem = nvfp4_bf16(5120);
            problem.start_bytes.out = start_bytes;
            let (bp, _) = CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings_box16)
                .expect("prepares");
            assert_eq!(bp.widths.out, expected, "start_bytes={start_bytes}");
        }

        // Unaligned `n` narrows `widths.out` safely without exceeding `n`'s alignment or
        // `box_columns`: when `box_columns` divides `n`, `widths.out` matches `n`'s alignment;
        // when `n` overhangs a wider dynamic box (`5124` on `box_columns = 8`), `Masked` clamps
        // `widths.out` to `1`.
        for (n, cols, expected) in [
            (5120usize, 8usize, 8usize),
            (5124, 4, 4),
            (5124, 8, 1),
            (5122, 2, 2),
            (5121, 1, 1),
        ] {
            let software = LoadingSchedule {
                columns: NonZeroUsize::new(cols).unwrap(),
                planes: NonZeroUsize::new(4).unwrap(),
                cubes_per_worker: Some(NonZeroUsize::new(2).unwrap()),
                ..LoadingSchedule::SPLIT_K
            }
            .settings();
            let problem = nvfp4_bf16(n);
            let (bp, _) =
                CubeShuffleMatmulRoutine::prepare(&hw, &problem, &software).expect("prepares");
            assert_eq!(bp.microkernel.meet(), CubeMeet::InSlots);
            assert_eq!(bp.widths.out, expected, "n={n} cols={cols}");
        }

        // Uncapped large boxes meeting atomically (`CubeMeet::Atomic`) keep scalar `widths.out == 1`.
        let atomic_problem = {
            let mut problem = nvfp4_bf16(5120);
            problem.k = 4096;
            problem
        };
        let atomic_settings = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                4,
                8,
                32,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker: None,
        };
        let (bp_atomic, _) =
            CubeShuffleMatmulRoutine::prepare(&hw, &atomic_problem, &atomic_settings)
                .expect("prepares");
        assert_eq!(bp_atomic.microkernel.meet(), CubeMeet::Atomic);
        assert_eq!(bp_atomic.widths.out, 1);

        // Col-major `out` keeps `widths.out == 1` (row-stride alignment along N is elementwise).
        let col_out = nvfp4_bf16(5120).laid(MatmulOperand::Out, MatmulLayout::Col);
        let (bp_col, _) =
            CubeShuffleMatmulRoutine::prepare(&hw, &col_out, &settings_box16).expect("prepares");
        assert_eq!(bp_col.widths.out, 1);
    }

    /// `CubeShuffleMatmulRoutine::prepare` declines packed `e2m1` weights with non-FP8 block
    /// scales (`ScaleDtype::F16`) and fragment depths whose unit run splits a scale block
    /// (`depth = 6` -> `run = 24` over 16-value blocks) with a refusal, while preparing
    /// valid NVFP4 `rows_along=n` fragment settings cleanly on RTX PRO 6000.
    #[test]
    fn nvfp4_rows_along_n_and_invalid_scale_or_depth_settings_prepare_or_decline_cleanly() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

        let hw = devices::rtx_pro_6000();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let make_problem = |m: usize, n: usize, k: usize, scheme: QuantScheme| {
            let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("blocks K");
            let packing = Packing { operand, scheme };
            MatmulRoutineProblem::packed(
                m,
                n,
                k,
                bf16,
                MatmulOperands {
                    rhs: Some(packing),
                    ..MatmulOperands::all(None)
                },
            )
        };

        // 1. E2M1 with F16 block scales must decline for every `fragments_through_stage` setting.
        let e2m1_f16 = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([16, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        let f16_scale_problem = make_problem(8, 5120, 5120, e2m1_f16);
        for rows_along in [PlaneFragmentRowsAlong::M, PlaneFragmentRowsAlong::N] {
            let settings = CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(2, 8, rows_along),
                cubes_per_worker: None,
            };
            assert!(
                matches!(
                    CubeShuffleMatmulRoutine::prepare(&hw, &f16_scale_problem, &settings),
                    Err(Decline::Unserved { .. }
                        | Decline::CardLacks { .. }
                        | Decline::FormatUnserved { .. }
                        | Decline::ShapeUnserved { .. }
                        | Decline::NotItsInput { .. })
                ),
                "{settings} must decline E2M1 with F16 block scales"
            );
        }

        // 2. NVFP4 with depth=6 (unit run = 24, splitting 16-value scale blocks) must decline.
        let nvfp4 = tile_order::nvfp4_scheme();
        let split_block_problem = make_problem(8, 5120, 960, nvfp4);
        let split_block_settings = CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                2,
                6,
                2,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        };
        assert!(matches!(
            CubeShuffleMatmulRoutine::prepare(&hw, &split_block_problem, &split_block_settings),
            Err(Decline::Unserved { .. }
                | Decline::CardLacks { .. }
                | Decline::FormatUnserved { .. }
                | Decline::ShapeUnserved { .. }
                | Decline::NotItsInput { .. })
        ));

        // 3. Valid NVFP4 `units=1x2x8 fragments_through_stage rows_along=n` schedules prepare
        // cleanly for `m <= 8` and decline cleanly for `m > 8` on Devstral `5120 x 5120`.
        for planes_along_k in [4usize, 8, 16] {
            for cpw in [None, NonZeroUsize::new(2), NonZeroUsize::new(4)] {
                let settings = CubeShuffleMatmulRoutineSettings {
                    microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                        2,
                        planes_along_k,
                        PlaneFragmentRowsAlong::N,
                    ),
                    cubes_per_worker: cpw,
                };
                for m in [1usize, 8] {
                    let problem = make_problem(m, 5120, 5120, nvfp4);
                    assert!(
                        CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings).is_ok(),
                        "m={m} {settings} should prepare cleanly on RTX PRO 6000"
                    );
                }
                let over_rows = make_problem(16, 5120, 5120, nvfp4);
                assert!(
                    matches!(
                        CubeShuffleMatmulRoutine::prepare(&hw, &over_rows, &settings),
                        Err(Decline::Unserved { .. }
                            | Decline::CardLacks { .. }
                            | Decline::FormatUnserved { .. }
                            | Decline::ShapeUnserved { .. }
                            | Decline::NotItsInput { .. })
                    ),
                    "m=16 {settings} must decline cleanly"
                );
            }
        }
    }
}
