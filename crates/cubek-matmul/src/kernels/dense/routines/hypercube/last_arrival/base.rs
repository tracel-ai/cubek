use super::super::blueprint::hypercube_blueprint;
use super::kernel::hypercube_last_arrival_matmul_kernel;
use crate::kernels::dense::routines::cube::estimate_in_blocks;
use crate::kernels::{
    CubeStagedMatmulRoutine, MATMUL_HYPERCUBE_PACKED_LHS, MATMUL_PACKED_WALK_PAST_K, MatmulBinding,
    MatmulBlueprint, MatmulLastArrivalBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::{Dimension, Launcher, Space, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{CubeStagedDelivery, MatmulCubeWrite};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMicrokernel, HypercubeStagedMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{KB, KI};
use cubek_std::microkernel::{KernelEstimate, Microkernel, StageRing};
use cubek_std::routine::{CubeResources, Grid, Routine};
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

    /// `partitioning` with one cube's box stretched to its run of the line: the tiles' steps of
    /// the walk, end to end, shared between `cubes`, the longest run as one tile's contraction.
    /// The walk steps `K`, or its blocks in a block-split space, whose blocks a cube holds whole.
    fn one_run(partitioning: &MatmulPartitioning, cubes: usize) -> MatmulPartitioning {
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
            .into_iter()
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

impl Routine for HypercubeLastArrivalMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = HypercubeStagedMicrokernel;
    type Settings = HypercubeLastArrivalMatmulRoutineSettings;
    type Blueprint = HypercubeLastArrivalMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// A star off the default: one and two cubes a worker, a second stage in flight, and the
    /// staged cube's box two instruction steps of `K` a stage, both boxes its microkernel lists
    /// ([`HypercubeStagedMicrokernel::settings`]); then the default's box with its next stage
    /// held in registers, beside a second stage on two and four cubes a worker and beside a
    /// single one on two. Nothing where one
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
            HypercubeStagedMicrokernelSettings::CUBE_BOX.ringed(StageRing::DOUBLE),
            HypercubeStagedMicrokernelSettings::CUBE_BOX_DEEP,
        ]
        .map(|microkernel| Self::Settings {
            microkernel,
            ..lead
        });
        let prefetched = [
            (StageRing::DOUBLE_THROUGH_REGISTERS, 2),
            (StageRing::DOUBLE_THROUGH_REGISTERS, 4),
            (StageRing::SINGLE_THROUGH_REGISTERS, 2),
        ]
        .map(|(ring, cubes)| Self::Settings {
            microkernel: lead.microkernel.ringed(ring),
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
        });
        [lead]
            .into_iter()
            .chain(counts)
            .chain(boxes)
            .chain(prefetched)
            .collect()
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
    /// routines' staging and planes' work, over the run's blocks of `K`.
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
            Some(_) => estimate_in_blocks(
                problem,
                &item,
                &blueprint.microkernel.cube,
                &run,
                run_space.along(KB) * run_space.along(KI),
                grid,
                estimate,
            ),
        }
    }

    /// A plane is as many units as its instruction runs on. The grid is the device's workers times
    /// the setting's count, and each cube resolves its microkernel merging the output by the last
    /// arrival. The slots hold the sum's element and the merge copies one into the output line for
    /// line, so the output is no wider than a line of the sum.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_unindexed()?;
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
        let (view, item, microkernel) = match read {
            Cow::Borrowed(_) => stated,
            Cow::Owned(_) => item(problem)?,
        };
        problem.check_block_scales(
            microkernel.block_scales(),
            microkernel.cube.fill.delivery == CubeStagedDelivery::Tma,
        )?;
        if microkernel.cube.walk().decoded().is_some() {
            view.check_reads(hw)?;
        }
        let target = Self::cubes(hw, settings)?;
        // Against packed inputs each cube contracts them as its microkernel reads them, over the
        // block-split space, its share of the walk whole blocks of `K`.
        let dimensions = [item.dimensions.m, item.dimensions.n];
        let resolved = microkernel.cube.resolve(
            hw,
            &microkernel.cube.contracted(&item),
            item.packings(),
            &view
                .shared_partitioning(microkernel.cube.tiling(), &dimensions, target)
                .cube_space(),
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
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            // A cube walks the boxes its run touches in turn, its stages live across them, so the
            // windows its fragments bounce through into its slot open beside the stages.
            shared_memory: resolved.shared_memory_beside_windows + ARRIVAL_SLOT_BYTES,
        };
        let microkernel = HypercubeStagedMicrokernel {
            cube: resolved.microkernel,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let blueprint = hypercube_blueprint(hw, problem, &item, microkernel, partitioning, storage);
        Ok((blueprint, grid))
    }
}

impl HypercubeLastArrivalMatmulRoutine {
    /// Cubes a worker the settings against a packed input race.
    const PACKED_CUBES_PER_WORKER: [usize; 3] = [1, 2, 4];

    /// The settings a product against a packed input races on `hw`: each box the units' cube
    /// staged routine races against one ([`CubeStagedMatmulRoutine::packed_settings`]) whose
    /// planes each drain their own tile, which is what a hypercube's cubes run, at one, two and
    /// four cubes a worker. None where the routine's own list is empty: on a
    /// device whose cubes do not meet within a launch, or that reports no workers.
    pub fn packed_settings(&self, hw: &Hardware) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
        if HypercubeLastArrivalMatmulRoutine::settings(hw).is_empty() {
            return Vec::new();
        }
        CubeStagedMatmulRoutine
            .packed_settings(hw)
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

impl MatmulRoutine<HypercubeStagedMicrokernel, StageStorage> for HypercubeLastArrivalMatmulRoutine {
    /// Its cubes own a box of the rows together.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    const WRITE: MatmulCubeWrite = MatmulCubeWrite::LastArrival;

    /// The slots the cubes sharing a box park their parts in, and their arrival counters.
    type Extras = MatmulLastArrivalBinding;

    fn bind_extras<Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &HypercubeLastArrivalMatmulRoutineBlueprint,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        tensors.bind_last_arrival(blueprint, launcher)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        &self,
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
    use cubecl::ir::{
        CoordinatePart, ElemType, ElementIndex, ElementPositions, FloatKind, FragmentPositions,
        OperandFact,
    };
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::space::ComputeScope;
    use cubek_microkernel::matmul::cube::CubeStagedMicrokernelSettings;
    use cubek_microkernel::matmul::plane::PlaneFragmentMicrokernelSettings;
    use cubek_microkernel::matmul::{MatmulLayout, MatmulOperands};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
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
        use cubek_std::microkernel::StageRing;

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
            ring: StageRing::DOUBLE,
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
        let problem = MatmulRoutineProblem::dense(37, 29, 300, F16);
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
            let problem = MatmulRoutineProblem::dense(m, n, k, F16);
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
        let problem = MatmulRoutineProblem::dense(4096, 2048, 1024, F16);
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

    /// Against a packed rhs a cube is estimated by its run of the block-split walk: every packed
    /// setting that prepares against an NVFP4 rhs packed along `k` stretches its box along `KB`
    /// alone, whole blocks of `KI` a cube, and the grid's runs cover every tile's blocks.
    #[test]
    fn a_cube_against_a_packed_rhs_is_estimated_by_its_run_of_blocks() {
        let hw = devices::offering_mma(
            devices::h100(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .per_block(vec![16, 1], ScaleDtype::UE4M3)
            .with_store(QuantStore::PackedU32(1));
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("one dimension a block"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            2048,
            2048,
            4096,
            F16,
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        );
        let mut prepared = 0;
        for settings in HypercubeLastArrivalMatmulRoutine.packed_settings(&hw) {
            let Ok((blueprint, grid)) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
            else {
                continue;
            };
            prepared += 1;
            let partitioning = &blueprint.partitioning;
            let cube = partitioning.cube_space().space;
            let cubes = grid.cubes().expect("a static grid") as usize;
            let run = HypercubeLastArrivalMatmulRoutine::one_run(partitioning, cubes)
                .cube_space()
                .space;
            let (boxes_m, boxes_n) = partitioning.cubes();
            let depth = partitioning.stage().extent(KB);
            assert_eq!(run.extent(KI), cube.extent(KI), "{settings}");
            assert!(run.extent(KB).is_multiple_of(depth), "{settings}");
            assert!(
                run.extent(KB) * cubes >= boxes_m * boxes_n * cube.extent(KB),
                "{settings}: the runs cover every tile's blocks"
            );
            let mut estimate = KernelEstimate::from(&grid);
            HypercubeLastArrivalMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        }
        assert!(prepared > 0, "some packed setting prepares");
    }

    /// `hw` with its target's lanes holding an accumulator's cells where `positions` places them,
    /// stating them or hiding them as `stated` says.
    fn holding(
        mut hw: Hardware,
        positions: ElementPositions,
        stated: FragmentPositions,
    ) -> Hardware {
        let mut target = (*hw.target).clone();
        target.mma.element_positions = OperandFact::new(move |_, _, _| Some(positions.clone()));
        target.mma.fragment_positions = stated;
        hw.target = std::sync::Arc::new(target);
        hw
    }

    /// The slots the cubes merge in, and the output, are as wide as the lines the tile writes the
    /// `f32` sum in: where the target hides its fragments' cells, which bounce; where a lane holds
    /// eight cells of a row, as on RDNA4; and where each lane holds a column, as on RDNA3, whose
    /// lines the tile regroups across lanes. Lanes that hold no line, alone or together, write
    /// one cell a line.
    #[test]
    fn the_output_is_as_wide_as_the_lines_its_lanes_write() {
        use FragmentPositions::{AsElementPositions, Hidden};
        let lane = CoordinatePart::of(ElementIndex::Lane);
        let nth = CoordinatePart::of(ElementIndex::Nth);
        let rdna3 = ElementPositions {
            row: vec![nth.spaced_by(2), lane.in_runs_of(16)],
            col: vec![lane.counted_over(16)],
        };
        let rdna4 = ElementPositions {
            row: vec![lane.counted_over(16)],
            col: vec![nth, lane.in_runs_of(16).spaced_by(8)],
        };
        let scattered = ElementPositions {
            row: vec![lane.counted_over(16)],
            col: vec![nth.spaced_by(2), lane.in_runs_of(16)],
        };
        let problem = MatmulRoutineProblem::dense(256, 4096, 4096, F16);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        for (name, positions, stated, width) in [
            ("hidden", rdna3.clone(), Hidden, 4),
            ("rdna4", rdna4, AsElementPositions, 4),
            ("rdna3", rdna3, AsElementPositions, 4),
            ("scattered", scattered, AsElementPositions, 1),
        ] {
            let hw = holding(offering(devices::strix_halo()), positions, stated);
            let (blueprint, _) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings)
                    .expect("the routine runs here");
            assert_eq!(blueprint.widths.out, width, "{name}");
        }
    }
}
