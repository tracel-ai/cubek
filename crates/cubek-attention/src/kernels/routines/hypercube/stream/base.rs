use super::kernel::hypercube_stream_fragment_attention_kernel;
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionArrivingSlots, AttentionBinder, AttentionBlueprint,
    AttentionCacheLayout, AttentionPartitioning, AttentionRoutine, AttentionRoutineProblem,
    AttentionTensors, AttentionWorkspaceArgs, AttentionWorkspaceSlots, HypercubeMerge,
    PACKED_QUERIES_UNREAD, QueryLayout,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Space, StageStorage};
use cubek_microkernel::attention::cube::CubeAttentionPlane;
use cubek_microkernel::attention::hypercube::{
    HypercubeAttentionMicrokernel, HypercubeAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand, S};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Attention with every batch, key head and box of queries' steps of keys laid end to end on one
/// line, shared between a grid sized to the device's workers, one run each: a run may start inside
/// one box and end inside another, and every run but the last holds the same steps, so no cube
/// walks more than its share however the boxes divide the grid
/// ([`AttentionPartitioning::shared`]). Each cube stages its run's keys and values for plane
/// fragments on a square matrix instruction, as the cube routine does.
///
/// What a long prompt's boxes against many keys want, where they are more than the device holds
/// at once but not a whole number of times over: one cube a box, or a fixed count a box, leaves
/// the device idle through the last round of boxes, where a grid sized to the device runs no such
/// round. A box its run holds whole is written into the output as the cube routine writes one; a
/// part of a box several runs share is left in a slot, and the box's last run to arrive merges the
/// slots into the output ([`HypercubeMerge::LastArrival`]). No cube waits on another. Declines
/// where one cube's stores do not reach another within a launch, and on a device that does not say
/// how many workers it has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeStreamFragmentAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStreamFragmentAttentionRoutineSettings {
    pub microkernel: HypercubeAttentionMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeStreamFragmentAttentionRoutineSettings {
    /// Its microkernel's default, one cube a worker: a staging cube of plane fragments takes most
    /// of a worker's shared memory, so one is what a worker runs at once, and the grid is one
    /// round.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeAttentionMicrokernelSettings::FRAGMENT,
        cubes_per_worker: NonZeroUsize::MIN,
    };
}

impl core::fmt::Display for HypercubeStreamFragmentAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}

pub type HypercubeStreamFragmentAttentionRoutineBlueprint =
    AttentionBlueprint<HypercubeAttentionMicrokernel, StageStorage>;

impl HypercubeStreamFragmentAttentionRoutine {
    /// What it declines on a device that does not say how many workers it has, the count its grid
    /// is sized by.
    pub const UNSIZED: Decline = Decline::Unserved {
        why: "the stream routine sizes its grid by the device's workers, which this device does \
              not report",
    };

    /// What it declines where a plane keeps its score in fragments and contracts a stage's keys
    /// in more than one run of them: on an RTX PRO 6000 the two-by-eight box over two cubes a
    /// worker never finished its launch, while the same box over one cube a worker, the cube
    /// routine and the second-launch routine match the reference with it. Until that is
    /// understood, this routine keeps the boxes whose value contracts a stage in one call.
    pub const SCORE_RUNS: Decline = Decline::Unserved {
        why: "the stream routine keeps a plane's score in fragments only where the value \
              contracts a stage's keys in one call",
    };

    /// The cubes its grid holds on `hw` at `settings`, or [`UNSIZED`](Self::UNSIZED) on a device
    /// that does not say how many workers it has.
    fn cubes(
        hw: &Hardware,
        settings: &HypercubeStreamFragmentAttentionRoutineSettings,
    ) -> Result<NonZeroUsize, Decline> {
        let workers = hw
            .workers()
            .and_then(|workers| NonZeroUsize::new(workers as usize))
            .ok_or(Self::UNSIZED)?;
        Ok(workers.saturating_mul(settings.cubes_per_worker))
    }

    /// Slots every row holds: as many as runs can share a box. A run holds at least
    /// `boxes / cubes` boxes' steps, so at most `cubes / boxes` runs fit inside one box, and one
    /// more ends in it.
    fn splits(problem: &AttentionRoutineProblem, partitioning: &AttentionPartitioning) -> usize {
        let boxes = problem.batch_count * problem.kv_head_count * partitioning.boxes();
        partitioning.cubes().div_ceil(boxes.max(1)) + 1
    }
}

impl Routine for HypercubeStreamFragmentAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = HypercubeAttentionMicrokernel;
    type Settings = HypercubeStreamFragmentAttentionRoutineSettings;
    type Blueprint = HypercubeStreamFragmentAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its microkernel's settings over plane fragments
    /// ([`HypercubeAttentionMicrokernelSettings::listed`]) on one cube a worker, then two.
    /// Nothing where one cube's stores do not reach another within a launch, or where the device
    /// does not say how many workers it has, where every one of them declines.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if HypercubeMerge::LastArrival.admits(hw).is_err() || hw.workers().is_none() {
            return Vec::new();
        }
        [1, 2]
            .into_iter()
            .flat_map(|cubes| {
                HypercubeAttentionMicrokernelSettings::FRAGMENT
                    .listed(hw)
                    .into_iter()
                    .map(move |microkernel| Self::Settings {
                        microkernel,
                        cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
                    })
            })
            .collect()
    }

    /// Its cubes' microkernel's, and the output an element at a time: the last arrival merges a
    /// row's slots one element a unit, as the slots are written, and writes them as it holds them.
    fn vectorize(
        microkernel: &HypercubeAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        vectorization.require(VectorRequirement::Elementwise {
            operand: AttentionOperand::Out,
        });
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Its cubes' microkernel's, over one cube's run as if it were one box's keys: a run reads as
    /// many steps of keys and values as that, whichever boxes they lie in, and leaves a partial
    /// for each box it shares, which is at most two.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeStreamFragmentAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let partitioning = &blueprint.partitioning;
        let cube = partitioning.cube_space();
        let step = partitioning.stage().extent(S);
        let boxes = problem.batch_count * problem.kv_head_count * partitioning.boxes();
        let line = boxes * problem.key_count.div_ceil(step);
        let run = line.div_ceil(partitioning.cubes()) * step;
        let run_space = Space::new(
            &cube
                .extents()
                .map(|(dimension, extent)| (dimension, if dimension == S { run } else { extent }))
                .collect::<Vec<_>>(),
        );
        blueprint
            .microkernel
            .estimate(&problem.work_item(), &run_space, grid.planes(), estimate);
    }

    /// The best hypercube of plane fragments at the settings, its grid the device's workers times
    /// the setting's count, sharing the line of every box's steps
    /// ([`AttentionPartitioning::shared`]), each cube holding the shared memory its microkernel
    /// asks for, its stages laid out as its planes read them, and the word it learns it came last in.
    /// Declines a cache of pages, which a run would walk across, and a packed one.
    fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admit_extents()?;
        problem.admit_on(hw)?;
        if let AttentionCacheLayout::Packed(_) = problem.cache {
            return Err(ATTENTION_PACKED_UNREAD);
        }
        if let QueryLayout::EndToEnd { .. } = problem.queries {
            return Err(PACKED_QUERIES_UNREAD);
        }
        HypercubeMerge::LastArrival.admits(hw)?;
        let item = problem.work_item();
        let microkernel = HypercubeAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        if let CubeAttentionPlane::Fragment(plane) = &microkernel.cube.plane
            && plane.reads_keys_in_runs()
        {
            return Err(Self::SCORE_RUNS);
        }
        if microkernel.cube.page_steps.is_some() {
            return Err(Decline::Unserved {
                why: "the stream routine's runs cross from one box's keys into the next's, which \
                      a cache of pages does not lie in",
            });
        }
        let partitioning = AttentionPartitioning::shared(
            problem.space(),
            microkernel.cube.tiling(),
            Self::cubes(hw, settings)?,
        );
        let storage = microkernel.cube.stage_storage(&partitioning.stage());
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(hw, &item, &storage)
                + HypercubeMerge::LastArrival.shared_memory(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint = AttentionBlueprint::new(
            hw,
            problem,
            microkernel,
            partitioning,
            vectorization,
            storage,
        );
        problem.admit_workspace(Self::workspace_slots(problem, &blueprint).bytes(problem))?;
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<HypercubeAttentionMicrokernel, StageStorage>
    for HypercubeStreamFragmentAttentionRoutine
{
    type Kept = AttentionArrivingSlots;

    /// A slot for every run that can share a box, for every query, and a counter for every box
    /// of the cube's queries.
    fn workspace_slots(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeStreamFragmentAttentionRoutineBlueprint,
    ) -> AttentionWorkspaceSlots {
        HypercubeMerge::LastArrival.slots(
            problem,
            Self::splits(problem, &blueprint.partitioning),
            blueprint.microkernel.cube.seq_q(),
        )
    }

    fn carve(
        binder: &AttentionBinder,
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeStreamFragmentAttentionRoutineBlueprint,
    ) -> Result<AttentionArrivingSlots, Decline> {
        binder.arriving(
            Self::splits(problem, &blueprint.partitioning),
            blueprint.microkernel.cube.seq_q(),
        )
    }

    /// One launch: every cube walks its run, writing a box it holds whole into the output and
    /// leaving its part of a shared one in its slot, the box's last arrival merging the slots.
    fn bind<'a>(
        tensors: &'a AttentionTensors,
        args: AttentionWorkspaceArgs<AttentionArrivingSlots>,
        blueprint: HypercubeStreamFragmentAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let binder = AttentionBinder::new(tensors);
        let scale = binder.scale();
        let [slot_out, slot_max, slot_sum] = args.kept.partials.to_args();
        let arrivals = args.kept.to_arrivals_arg();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let microkernel = blueprint.microkernel;
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        let splits = Self::splits(problem, &blueprint.partitioning);
        // Its planes keep their sums in the first, write the output in the second, read the
        // query and the keys' stage in the third and cast their probabilities to the values'
        // element in the last.
        let [sum, out, staged, probabilities] = microkernel
            .served(&problem.work_item())
            .served_kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes of
        // a tile the problem's edge cuts short, and the keys and values are read no further than
        // the attended length, capped at the keys the launch is given, the problem's positions the
        // buffers or their table reach. A cube writes the output of a box its run holds whole,
        // which no other cube touches, and no slot but its own of a box it shares; the last cube of
        // a box reads the box's slots, acquired after every holder stored its own, and writes its
        // output. A box's counter, one of the line's boxes, which the arrivals outnumber, starts at
        // zero, as every launch leaves it; a box whose counter does not is merged early or never,
        // which costs its answer: no access leaves its buffer.
        Ok(move || unsafe {
            hypercube_stream_fragment_attention_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                binding.query,
                key,
                value,
                binding.out,
                binding.logsumexp.into(),
                slot_out,
                slot_max,
                slot_sum,
                arrivals,
                binding.mask.into(),
                binding.lengths,
                problem.query_count as u32,
                problem.key_count as u32,
                scale,
                binding.launcher.partitioning_arg(),
                microkernel,
                splits,
                problem.visibility,
                blueprint.shared_memory.clone(),
                [sum, out, staged, probabilities],
            );
        })
    }
}
