use super::kernel::hypercube_stream_fragment_attention_kernel;
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionBlueprint, AttentionCacheLayout, AttentionPartitioning,
    AttentionRoutine, AttentionRoutineProblem, AttentionTensors, HypercubeMerge,
    PACKED_QUERIES_UNREAD,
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
            "hypercube-stream-fragment-attention {} cubes_per_worker={}",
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
        let boxes = problem.batch * problem.num_kv_heads * partitioning.boxes();
        partitioning.cubes().div_ceil(boxes) + 1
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
        let boxes = problem.batch * problem.num_kv_heads * partitioning.boxes();
        let line = boxes * problem.seq_kv.div_ceil(step);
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
        if let AttentionCacheLayout::Packed(_) = problem.cache {
            return Err(ATTENTION_PACKED_UNREAD);
        }
        if problem.packed_queries {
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
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<HypercubeAttentionMicrokernel, StageStorage>
    for HypercubeStreamFragmentAttentionRoutine
{
    /// One launch: every cube walks its run, writing a box it holds whole into the output and
    /// leaving its part of a shared one in its slot, the box's last arrival merging the slots.
    fn dispatch(
        &self,
        tensors: &AttentionTensors,
        blueprint: HypercubeStreamFragmentAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let binding = tensors.bind(&blueprint, &grid)?;
        let microkernel = blueprint.microkernel;
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        let splits = Self::splits(&problem, &blueprint.partitioning);
        let [slot_out, slot_max, slot_sum] = tensors.split_slots(splits).to_args();
        let arrivals = tensors.box_arrivals(microkernel.cube.seq_q());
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
        unsafe {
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
                arrivals.into_binding().into_tensor_arg().into_buffer_arg(),
                binding.mask.into(),
                binding.lengths,
                problem.seq_q as u32,
                problem.seq_kv as u32,
                tensors.scale(),
                binding.launcher.partitioning_arg(),
                microkernel,
                splits,
                problem.visibility,
                blueprint.shared_memory.clone(),
                [sum, out, staged, probabilities],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{fp8_verify_head_dim_256, manual_mma_64k_lds, qwen};
    use cubek_microkernel::attention::G;
    use cubek_std::devices;

    /// A stream-fragment candidate shares all six GQA heads at head dim 256 within 64 KiB of
    /// shared memory on manual-MMA hardware.
    #[test]
    fn six_head_candidate_fits_in_64k_manual_mma_shared_memory() {
        let hw = manual_mma_64k_lds();
        let problem = fp8_verify_head_dim_256();
        let fits = HypercubeStreamFragmentAttentionRoutine::settings(&hw)
            .iter()
            .any(|settings| {
                HypercubeStreamFragmentAttentionRoutine::prepare(&hw, &problem, settings)
                    .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 6)
            });
        assert!(fits);
    }

    /// Preparing the routine declines when the hardware lacks plane and matrix-instruction
    /// features.
    #[test]
    fn declines_on_hardware_without_fragment_features() {
        let hw = devices::wgpu_no_subgroups();
        let problem = qwen(16, 512);
        assert!(
            HypercubeStreamFragmentAttentionRoutine::prepare(
                &hw,
                &problem,
                &HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT,
            )
            .is_err()
        );
    }
}
