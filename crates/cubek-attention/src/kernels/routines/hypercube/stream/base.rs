use crate::kernels::{
    ATTENTION_PACKED_UNREAD, ArrivingSlotsAttentionWorkspaceView, AttentionArrivingSlots,
    AttentionBinder, AttentionBlueprint, AttentionCacheLayout, AttentionPartitioning,
    AttentionRoutine, AttentionRoutineProblem, AttentionSlotsShape, AttentionWorkspaceArgs,
    AttentionWorkspaceView, HypercubeMerge, PACKED_QUERIES_UNREAD, QueryLayout,
};
use core::num::NonZeroUsize;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Space, StageStorage};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, RawOutputsLaunch, RawTensorLaunch,
    hypercube_composition_kernel,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeStagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::{DualContractMicrokernel, DualContractOperand, S};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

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
///
/// # Guarantees
///
/// The slots a row holds, which its kernel compiles, are the runs that can share a box rounded up
/// to a power of two ([`AttentionPartitioning::split_count`]): at most twice the grid's cubes, the
/// device's workers times the setting's count, whatever the problem. A slot past the runs sharing
/// its box is neither written nor read: the last arrival merges only its box's runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeStreamFragmentAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStreamFragmentAttentionRoutineSettings {
    pub microkernel: HypercubeStagedDualContractMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeStreamFragmentAttentionRoutineSettings {
    /// Its microkernel's default, one cube a worker: a staging cube of plane fragments takes most
    /// of a worker's shared memory, so one is what a worker runs at once, and the grid is one
    /// round.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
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
    AttentionBlueprint<HypercubeStagedDualContractMicrokernel, StageStorage>;

impl HypercubeStreamFragmentAttentionRoutine {
    /// What it declines on a device that does not say how many workers it has, the count its grid
    /// is sized by.
    pub const UNSIZED: Decline = Decline::Unserved {
        why: "the stream routine sizes its grid by the device's workers, which this device does \
              not report",
    };

    /// What it declines where a plane keeps its score in fragments and contracts a stage's keys
    /// in more than one run of them: on an RTX PRO 6000 the two-by-eight box over two cubes a
    /// worker does not finish its launch, while the same box over one cube a worker, the cube
    /// routine and the second-launch routine match the reference with it.
    pub const SCORE_RUNS: Decline = Decline::Unserved {
        why: "the stream routine keeps a plane's score in fragments only where the value \
              contracts a stage's keys in one call",
    };
}

impl HypercubeStreamFragmentAttentionRoutine {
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
}

impl Routine for HypercubeStreamFragmentAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = HypercubeStagedDualContractMicrokernel;
    type Settings = HypercubeStreamFragmentAttentionRoutineSettings;
    type Blueprint = HypercubeStreamFragmentAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its microkernel's settings over plane fragments
    /// ([`HypercubeStagedDualContractMicrokernelSettings::listed`]) on one cube a worker, then two.
    /// Nothing where one cube's stores do not reach another within a launch, or where the device
    /// does not say how many workers it has, where every one of them declines.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if HypercubeMerge::LastArrival.admits(hw).is_err() || hw.workers().is_none() {
            return Vec::new();
        }
        [1, 2]
            .into_iter()
            .flat_map(|cubes| {
                HypercubeStagedDualContractMicrokernelSettings::DEFAULT
                    .listed(hw)
                    .into_iter()
                    .map(move |microkernel| Self::Settings {
                        microkernel,
                        cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
                    })
            })
            .collect()
    }

    /// Its cubes' microkernel's; `prepare` adds the slot-width access cap on the output so the
    /// last-arrival merge writes whole vectors dividing the slot width.
    fn vectorize(
        microkernel: &HypercubeStagedDualContractMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<DualContractOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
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
        let line = partitioning.line_boxes() * problem.key_count.div_ceil(step);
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
    /// Declines a packed cache.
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
        let microkernel =
            HypercubeStagedDualContractMicrokernel::best(hw, &item, &settings.microkernel)?;
        if microkernel.cube().plane().reads_keys_in_runs() {
            return Err(Self::SCORE_RUNS);
        }
        let partitioning = AttentionPartitioning::shared(
            problem.space(),
            microkernel.cube().tiling(),
            Self::cubes(hw, settings)?,
        );
        let storage = microkernel.cube().stage_storage(partitioning.stage());
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(hw, &item, &storage)
                + HypercubeMerge::LastArrival.shared_memory(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let plane_value_dim =
            problem.value_dim_count / microkernel.cube().layout().planes_along_values;
        let slot_width_scalars = HypercubeMerge::slot_width_for(hw, plane_value_dim);
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        vectorization.require(VectorRequirement::Access {
            operand: DualContractOperand::Out,
            elements: slot_width_scalars,
        });
        let blueprint = AttentionBlueprint::new(
            hw,
            problem,
            microkernel,
            partitioning,
            vectorization,
            storage,
        )
        .with_slot_width(slot_width_scalars);
        problem.admit_word_bindings(&blueprint)?;
        problem.admit_workspace_on(
            hw,
            ArrivingSlotsAttentionWorkspaceView::bytes(
                problem,
                Self::kept_shape(problem, &blueprint),
            ),
        )?;
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<HypercubeStagedDualContractMicrokernel, StageStorage>
    for HypercubeStreamFragmentAttentionRoutine
{
    type Kept = ArrivingSlotsAttentionWorkspaceView;

    /// A slot for every run that can share a box, for every query, and a counter for every box
    /// of the cube's queries.
    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        blueprint: &HypercubeStreamFragmentAttentionRoutineBlueprint,
    ) -> AttentionSlotsShape {
        AttentionSlotsShape {
            split_count: blueprint.partitioning.split_count(),
            box_query_count: blueprint.microkernel.cube().seq_q(),
        }
    }

    /// One launch: every cube walks its run, writing a box it holds whole into the output and
    /// leaving its part of a shared one in its slot, the box's last arrival merging the slots.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<AttentionArrivingSlots>,
        blueprint: HypercubeStreamFragmentAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let [slot_out, slot_max, slot_sum] = args.kept.partials.to_args();
        let arrivals = args.kept.to_arrivals_arg();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let microkernel = blueprint.microkernel;
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        let splits = blueprint.partitioning.split_count();
        // Its planes keep their sums in the first, write the output in the second, read the
        // query and the keys' stage in the third and cast their probabilities to the values'
        // element in the last.
        let [sum, out, staged, probabilities] = microkernel
            .served(&problem.work_item())
            .served_kernel_elements();
        let composed = CompositionBlueprint::for_attention_with(
            Scope::Hypercube,
            cubek_compose::AttentionMicrokernel::HypercubeStreamFragment {
                microkernel,
                split_count: splits,
                visibility: problem.visibility,
            },
            blueprint.shared_memory.clone(),
            1,
            1,
        );
        let operands = KernelOperandsLaunch::attention(
            binding.query,
            key,
            value,
            None,
            binding.tables.mask,
            binding.tables.distance_bias,
            RawTensorLaunch::u32(binding.lengths),
            None,
            &[problem.query_count as u32, problem.key_count as u32],
            binding.scale,
        );
        let raw_out = RawOutputsLaunch::attention_slots(
            RawTensorLaunch::vectorized(slot_out, sum, blueprint.slot_width_scalars),
            RawTensorLaunch::scalar(slot_max, sum),
            RawTensorLaunch::scalar(slot_sum, sum),
            None,
            None,
        );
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
            hypercube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                1,
                operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(binding.out),
                binding.logsumexp.map(Box::new).into(),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(arrivals),
                binding.launcher.partitioning_arg(),
                composed,
                [sum, staged, probabilities, out],
            );
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{
        featureless, fp8_verify_head_dim_256, manual_mma, manual_mma_64k_lds, offering, qwen,
    };
    use crate::kernels::{
        ATTENTION_WORKSPACE_ABSENT, HYPERCUBE_CUBES_UNMET, KeyFixup, KvBitWidths, PackedLayout,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::dual_contract::G;
    use cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings;
    use cubek_microkernel::dual_contract::plane::PlaneFragmentDualContractMicrokernelSettings;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    type Settings = HypercubeStreamFragmentAttentionRoutineSettings;

    /// A long prompt's chunk, with a workspace.
    fn prompt() -> AttentionRoutineProblem {
        qwen(512, 512).unbounded()
    }

    /// An H100 offering its square instruction.
    fn h100() -> Hardware {
        offering(devices::h100(), 16)
    }

    /// `hw` reporting no count of workers.
    fn workerless(mut hw: Hardware) -> Hardware {
        let topology = devices::topology(&mut hw);
        topology.num_streaming_multiprocessors = None;
        topology.num_cpu_cores = None;
        hw
    }

    /// Where its cubes cannot meet within a launch, or where the device does not say how many
    /// workers it has, it lists nothing.
    #[test]
    fn lists_nothing_where_every_setting_declines() {
        let mut unmet = h100();
        devices::features(&mut unmet).device_memory_scope = false;

        assert!(!HypercubeStreamFragmentAttentionRoutine::settings(&h100()).is_empty());
        assert!(HypercubeStreamFragmentAttentionRoutine::settings(&unmet).is_empty());
        assert!(HypercubeStreamFragmentAttentionRoutine::settings(&workerless(h100())).is_empty());
    }

    /// Its last arrival reads the other cubes' slots within the launch: lacking every feature, the
    /// default declines for that before anything else.
    #[test]
    fn declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());

        let declined =
            HypercubeStreamFragmentAttentionRoutine::prepare(&hw, &prompt(), &Settings::DEFAULT);

        assert_eq!(declined.err(), Some(HYPERCUBE_CUBES_UNMET));
    }

    /// A packed cache is read by the hypercube shuffles and the staged cube alone.
    #[test]
    fn a_packed_cache_declines() {
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            }),
            ..prompt()
        };

        let declined =
            HypercubeStreamFragmentAttentionRoutine::prepare(&h100(), &packed, &Settings::DEFAULT);

        assert_eq!(declined.err(), Some(ATTENTION_PACKED_UNREAD));
    }

    /// Queries lying end to end are read by the cube routines alone.
    #[test]
    fn queries_end_to_end_decline() {
        let end_to_end = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 512 },
            ..prompt()
        };

        let declined = HypercubeStreamFragmentAttentionRoutine::prepare(
            &h100(),
            &end_to_end,
            &Settings::DEFAULT,
        );

        assert_eq!(declined.err(), Some(PACKED_QUERIES_UNREAD));
    }

    /// A plane keeping its score in fragments whose value contracts a stage's keys in runs
    /// declines; one contracting them in one call prepares.
    #[test]
    fn a_score_in_fragments_contracted_in_runs_declines() {
        let manual = [manual_mma(F16, 16), manual_mma(F16, 8)];
        let hw = devices::offering_mma(h100(), manual);
        let keys = |key_fragments| Settings {
            microkernel: HypercubeStagedDualContractMicrokernelSettings {
                cube: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(
                        1,
                        key_fragments,
                    ),
                    ..Settings::DEFAULT.microkernel.cube
                },
            },
            ..Settings::DEFAULT
        };
        let prepared =
            |settings| HypercubeStreamFragmentAttentionRoutine::prepare(&hw, &prompt(), &settings);

        assert!(prepared(keys(1)).is_ok());
        assert_eq!(
            prepared(keys(4)).err(),
            Some(HypercubeStreamFragmentAttentionRoutine::SCORE_RUNS)
        );
    }

    /// Its grid is sized by the device's workers: on a device that does not report them, it
    /// declines.
    #[test]
    fn declines_where_the_device_reports_no_workers() {
        let declined = HypercubeStreamFragmentAttentionRoutine::prepare(
            &workerless(h100()),
            &prompt(),
            &Settings::DEFAULT,
        );

        assert_eq!(
            declined.err(),
            Some(HypercubeStreamFragmentAttentionRoutine::UNSIZED)
        );
    }

    /// Its runs leave their slots and the boxes' counters in the workspace: without one, it
    /// declines.
    #[test]
    fn declines_without_a_workspace() {
        let declined = HypercubeStreamFragmentAttentionRoutine::prepare(
            &h100(),
            &qwen(512, 512),
            &Settings::DEFAULT,
        );

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// A stream-fragment candidate shares all six GQA heads at head dim 256 within 64 KiB of
    /// shared memory on manual-MMA hardware.
    #[test]
    fn six_head_candidate_fits_in_64k_manual_mma_shared_memory() {
        let hw = manual_mma_64k_lds();
        let problem = fp8_verify_head_dim_256().unbounded();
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
        let problem = qwen(16, 512).unbounded();
        assert!(
            HypercubeStreamFragmentAttentionRoutine::prepare(
                &hw,
                &problem,
                &HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT,
            )
            .is_err()
        );
    }

    /// A paged FP8 cache widens on a device without native FP8 MMA and declines unaligned word
    /// bindings cleanly.
    #[test]
    fn a_paged_fp8_cache_widens_without_fp8_mma_and_declines_unaligned_words() {
        use crate::kernels::ATTENTION_WORD_ALIGNMENT_UNMET;
        use crate::kernels::test_support::{cached, storing_fp8};

        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let no_fp8_mma = storing_fp8(offering(devices::rtx_pro_6000(), 16));
        let mut paged = cached(512, 4096, e4m3, e4m3).unbounded();
        paged.cache = AttentionCacheLayout::Pages { page_size: 64 };

        let (blueprint, _) = HypercubeStreamFragmentAttentionRoutine::prepare(
            &no_fp8_mma,
            &paged,
            &Settings::DEFAULT,
        )
        .expect("paged e4m3 widens in stream fragment routine");
        let served = blueprint.microkernel.served(&paged.work_item()).elements;
        assert_eq!((served.rhs0, served.rhs1), (F16, F16));

        let mut unaligned = paged;
        unaligned.start_bytes.rhs1 = 2;
        let declined = HypercubeStreamFragmentAttentionRoutine::prepare(
            &no_fp8_mma,
            &unaligned,
            &Settings::DEFAULT,
        );
        assert_eq!(declined.err(), Some(ATTENTION_WORD_ALIGNMENT_UNMET));
    }
}
