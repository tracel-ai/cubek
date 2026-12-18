use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionBinder, AttentionBlueprint, AttentionCacheLayout,
    AttentionPartialSlots, AttentionPartitioning, AttentionRoutine, AttentionRoutineProblem,
    AttentionSlotsShape, AttentionWorkspaceArgs, AttentionWorkspaceView, HYPERCUBE_ONE_CUBE,
    HypercubeMerge, PACKED_QUERIES_UNREAD, PartialAttentionRoutine,
    PartialSlotsAttentionWorkspaceView, PlaneSplitKeysMergeAttentionProblem, QueryLayout,
    QueryOrder,
};
use core::num::NonZeroUsize;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode, RawOutputsLaunch, RawTensorLaunch,
    hypercube_composition_kernel,
};
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeStagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand};
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

/// Partial attention, with several cubes owning every box of queries, every cube walking its own
/// run of the keys: each cube stages its run's keys and values once for its plane fragments, on a
/// square matrix instruction, and each plane leaves its queries undivided in a slot of its own, its
/// softmax state beside them. It writes no output: the split-keys merge launched after it merges
/// the slots into the output, a plane a query of a head. The cubes cover the queries, the heads and the runs,
/// one batch and key head each.
///
/// What a long prompt's few boxes against many keys want: a cube a box would leave the device
/// idle. Its cubes have no merge of their own on the last arrival, since that merge writes the
/// output through a binding its planes read as a tile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeFragmentPartialAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeFragmentPartialAttentionRoutineSettings {
    pub microkernel: HypercubeStagedAttentionMicrokernelSettings,
    /// Cubes sharing one box, each on its own run of the keys: part of the partitioning, which
    /// distributes it whatever the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl HypercubeFragmentPartialAttentionRoutineSettings {
    /// Its microkernel's default on eight cubes a box.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedAttentionMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(8).unwrap(),
    };
}

impl core::fmt::Display for HypercubeFragmentPartialAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

pub type HypercubeFragmentPartialAttentionRoutineBlueprint =
    AttentionBlueprint<HypercubeStagedAttentionMicrokernel, StageStorage>;

impl Routine for HypercubeFragmentPartialAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = HypercubeStagedAttentionMicrokernel;
    type Settings = HypercubeFragmentPartialAttentionRoutineSettings;
    type Blueprint = HypercubeFragmentPartialAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its microkernel's settings over plane fragments
    /// ([`HypercubeStagedAttentionMicrokernelSettings::listed`]) on eight, four, two, three, six,
    /// sixteen, thirty-two and sixty-four cubes a box, then seven, ten and thirteen: two cubes a
    /// box fits medium-to-large batches without collapsing on skewed lengths, higher counts
    /// saturate large devices when a multi-head box collapses a GQA group into one box, and
    /// non-power-of-two counts fill the last wave where a power of two leaves workers idle.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        [8, 4, 2, 3, 6, 16, 32, 64, 7, 10, 13]
            .into_iter()
            .flat_map(|cubes| {
                HypercubeStagedAttentionMicrokernelSettings::DEFAULT
                    .listed(hw)
                    .into_iter()
                    .map(move |microkernel| Self::Settings {
                        microkernel,
                        cubes_along_keys: NonZeroUsize::new(cubes).unwrap(),
                    })
            })
            .collect()
    }

    /// Nothing of its own: it only distributes the cubes, and their microkernel makes every
    /// access.
    fn vectorize(
        microkernel: &HypercubeStagedAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: its cubes' microkernel walks each cube's run of the keys and counts
    /// each cube's partial.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeFragmentPartialAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint.microkernel.estimate(
            &problem.work_item(),
            blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
    }

    /// The best hypercube of plane fragments at the settings, its settings' cubes on every box
    /// whatever the keys ([`AttentionPartitioning::new`]), each holding its planes along the keys
    /// and the shared memory its microkernel asks for, its stages laid out as its planes read them.
    /// Serves a cache of any length, at any device fill: neither is a call's to decline, since an
    /// autotune key prepares its candidates at one representative for every call of its bucket.
    /// The merge after it is prepared by the strategy that launches it.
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
        if settings.cubes_along_keys.get() < 2 {
            return Err(HYPERCUBE_ONE_CUBE);
        }
        let item = problem.work_item();
        let microkernel =
            HypercubeStagedAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        let partitioning = AttentionPartitioning::new(
            problem.space(),
            microkernel.cube().tiling(),
            None,
            settings.cubes_along_keys,
            QueryOrder::InOrder,
        );
        let storage = microkernel.cube().stage_storage(partitioning.stage());
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(hw, &item, &storage),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let plane_value_dim =
            problem.value_dim_count / microkernel.cube().layout().planes_along_values;
        let slot_width_scalars = HypercubeMerge::slot_width_for(hw, plane_value_dim);
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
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
            PartialSlotsAttentionWorkspaceView::bytes(
                problem,
                Self::kept_shape(problem, &blueprint),
            ),
        )?;
        Ok((blueprint, grid))
    }
}

impl PartialAttentionRoutine<HypercubeStagedAttentionMicrokernel, StageStorage>
    for HypercubeFragmentPartialAttentionRoutine
{
    fn merge_problem(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeFragmentPartialAttentionRoutineBlueprint,
    ) -> PlaneSplitKeysMergeAttentionProblem {
        PlaneSplitKeysMergeAttentionProblem::of_partials(
            problem,
            Self::slots_shape(problem, blueprint).plane().splits(),
            Self::slot_width(blueprint),
        )
    }

    fn slot_width(blueprint: &HypercubeFragmentPartialAttentionRoutineBlueprint) -> usize {
        blueprint.slot_width_scalars
    }
}

impl AttentionRoutine<HypercubeStagedAttentionMicrokernel, StageStorage>
    for HypercubeFragmentPartialAttentionRoutine
{
    type Kept = PartialSlotsAttentionWorkspaceView;

    /// A slot for each cube sharing a box, for every query.
    fn kept_shape(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeFragmentPartialAttentionRoutineBlueprint,
    ) -> AttentionSlotsShape {
        AttentionSlotsShape {
            split_count: Self::slots_shape(problem, blueprint).plane().splits(),
            box_query_count: blueprint.microkernel.cube().seq_q(),
        }
    }

    /// Every plane leaving its partial in its slot.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<AttentionPartialSlots>,
        blueprint: HypercubeFragmentPartialAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let [slot_out, slot_max, slot_sum] = args.kept.to_args();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let problem = tensors.problem();
        let cubes = Self::slots_shape(problem, &blueprint).plane().splits();
        let microkernel = blueprint.microkernel;
        let (key, value) = binding.cache.into_tiles()?;
        // Its planes keep their sums in the first, read the query and the keys' stage in the
        // second and cast their probabilities to the values' element in the last; they leave
        // their rows in the slots, and the output is read for its shape alone.
        let [sum, _, staged, probabilities] = microkernel
            .served(&problem.work_item())
            .served_kernel_elements();
        let composed = CompositionBlueprint::single_with(
            Scope::Hypercube,
            blueprint.partitioning.kernel().clone(),
            MicrokernelNode::Attention(
                cubek_compose::AttentionMicrokernel::HypercubeFragmentPartial {
                    microkernel,
                    cube_count: cubes,
                    visibility: problem.visibility,
                },
            ),
            blueprint.shared_memory.clone(),
            1,
            1,
        );
        let out_elem = problem.elements.out;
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
        // SAFETY: every operand is bound through the launcher, which masks the reads of a tile the
        // problem's edge cuts short, the keys and values are read no further than the attended
        // length, capped at the keys the launch is given, the problem's positions the buffers or
        // their table reach, and the output is read for its shape alone. A plane writes no slot but
        // its own, for the rows of its box the problem holds.
        Ok(move || unsafe {
            hypercube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                1,
                operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(binding.out),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, staged, probabilities, out_elem],
            );
        })
    }
}

impl HypercubeFragmentPartialAttentionRoutine {
    /// How the slots `blueprint` leaves for `problem` lie: a slot for each cube sharing a box, a
    /// query a merging plane.
    fn slots_shape(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeFragmentPartialAttentionRoutineBlueprint,
    ) -> HypercubeSplitKeysMergeMicrokernel {
        blueprint.microkernel.cubes_merge(
            &problem.work_item(),
            blueprint.partitioning.cubes_along_keys(),
            HypercubeMerge::SecondLaunch.plane_queries_of_box(blueprint.microkernel.cube().seq_q()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ATTENTION_WORKSPACE_ABSENT;
    use crate::kernels::test_support::{
        FP8_CACHES, cached, featureless, fp8_verify_head_dim_256, manual_mma_64k_lds, offering,
        offering_fp8, qwen, storing_fp8,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::attention::G;
    use cubek_std::devices;
    use std::collections::BTreeSet;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

    /// The elements the score and the value read, at every setting that prepares for `problem` on
    /// `hw`.
    fn fragment_reads(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
    ) -> BTreeSet<(ElemType, ElemType)> {
        HypercubeFragmentPartialAttentionRoutine::settings(hw)
            .iter()
            .filter_map(|settings| {
                HypercubeFragmentPartialAttentionRoutine::prepare(hw, problem, settings).ok()
            })
            .map(|(blueprint, _)| {
                let served = blueprint.microkernel.served(&problem.work_item()).elements;
                (served.key, served.value)
            })
            .collect()
    }

    /// Every setting prepares, a decode step and a prompt's chunk alike, where the device offers a
    /// square instruction: its cubes of one plane along the keys fit the shared memory of the
    /// devices it is raced on.
    #[test]
    fn every_setting_prepares() {
        for hw in [
            offering(devices::m2_pro(), 8),
            offering(devices::h100(), 16),
        ] {
            let listed = HypercubeFragmentPartialAttentionRoutine::settings(&hw);
            for settings in &listed {
                for problem in [qwen(1, 4096).unbounded(), qwen(16, 1000).unbounded()] {
                    let prepared =
                        HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, settings);
                    assert!(prepared.is_ok(), "{settings} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    /// The fragments multiply `e4m3` keys and `e4m3` values on the device's FP8 instruction, the
    /// `f16` query converted ahead and the probabilities cast to `e4m3` beside the values, and
    /// read every other side as the query's `f16`.
    #[test]
    fn an_fp8_cache_is_read_on_the_fp8_instruction() {
        let hw = offering_fp8();
        for (key, value) in FP8_CACHES {
            let prompt = cached(512, 4096, key, value).unbounded();
            let reads = fragment_reads(&hw, &prompt);
            assert!(
                reads.iter().any(|&(score, _)| score == E4M3) == (key == E4M3)
                    && reads.iter().any(|&(_, read)| read == E4M3) == (value == E4M3)
                    && reads.iter().all(|&(score, read)| {
                        [F16, E4M3].contains(&score) && [F16, E4M3].contains(&read)
                    }),
                "{key:?} keys, {value:?} values: the fragments read {reads:?}"
            );
        }
    }

    /// On a device without the FP8 instruction each side of an FP8 cache is widened to the
    /// query's `f16` by its stage as it fills.
    #[test]
    fn an_fp8_cache_is_widened_without_the_fp8_instruction() {
        let hw = storing_fp8(offering(devices::rtx_pro_6000(), 16));
        for (key, value) in FP8_CACHES {
            let prompt = cached(512, 4096, key, value).unbounded();
            let widened = fragment_reads(&hw, &prompt);
            assert!(
                !widened.is_empty() && widened.iter().all(|&read| read == (F16, F16)),
                "{key:?} keys, {value:?} values: the fragments read {widened:?}"
            );
        }
    }

    /// Its planes run a matrix instruction on a plane width the device commits to: lacking every
    /// feature, the default's microkernel serves nothing.
    #[test]
    fn declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());
        let settings = HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT;
        let problem = qwen(16, 1000).unbounded();

        let declined = HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, &settings);

        let unserved = Decline::Unserved {
            why: HypercubeStagedAttentionMicrokernel::decline(&settings.microkernel),
        };
        assert_eq!(declined.err(), Some(unserved));
    }

    /// Queries lying end to end are read by the cube routines alone.
    #[test]
    fn queries_end_to_end_decline() {
        let hw = offering(devices::h100(), 16);
        let settings = HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT;
        let problem = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 16 },
            ..qwen(16, 1000).unbounded()
        };

        let declined = HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, &settings);

        assert_eq!(declined.err(), Some(PACKED_QUERIES_UNREAD));
    }

    /// Its cubes leave their partials in the workspace: without one, it declines.
    #[test]
    fn declines_without_a_workspace() {
        let hw = offering(devices::h100(), 16);
        let settings = HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT;

        let declined =
            HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &qwen(16, 1000), &settings);

        assert_eq!(declined.err(), Some(ATTENTION_WORKSPACE_ABSENT));
    }

    /// Splitting a box's keys across cubes requires at least two cubes along the keys.
    #[test]
    fn one_cube_along_keys_declines() {
        let hw = offering(devices::h100(), 16);
        let settings = HypercubeFragmentPartialAttentionRoutineSettings {
            cubes_along_keys: NonZeroUsize::MIN,
            ..HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT
        };

        let declined = HypercubeFragmentPartialAttentionRoutine::prepare(
            &hw,
            &qwen(16, 1000).unbounded(),
            &settings,
        );

        assert_eq!(declined.err(), Some(HYPERCUBE_ONE_CUBE));
    }

    /// A 64-cube fragment candidate shares all six GQA heads at head dim 256 within 64 KiB of
    /// shared memory on manual-MMA hardware.
    #[test]
    fn six_head_64_cube_candidate_fits_in_64k_manual_mma_shared_memory() {
        let hw = manual_mma_64k_lds();
        let problem = fp8_verify_head_dim_256().unbounded();
        let fits = HypercubeFragmentPartialAttentionRoutine::settings(&hw)
            .iter()
            .any(|settings| {
                settings.cubes_along_keys.get() == 64
                    && HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, settings)
                        .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 6)
            });
        assert!(fits);
    }

    /// A four-head fragment candidate at head dim 256 fits within 64 KiB of shared memory on
    /// CMMA-only hardware.
    #[test]
    fn four_head_candidate_fits_in_64k_cmma_shared_memory() {
        let hw = storing_fp8(offering(devices::strix_halo(), 16));
        let problem = fp8_verify_head_dim_256().unbounded();
        let fits = HypercubeFragmentPartialAttentionRoutine::settings(&hw)
            .iter()
            .any(|settings| {
                HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &problem, settings)
                    .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 4)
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
            HypercubeFragmentPartialAttentionRoutine::prepare(
                &hw,
                &problem,
                &HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
            )
            .is_err()
        );
    }

    /// A paged FP8 cache widens on a device without native FP8 MMA (both decode and prefill) and
    /// preserves native FP8 MMA where the device offers it.
    #[test]
    fn a_paged_fp8_cache_widens_without_fp8_mma_and_uses_native_fp8_with_it() {
        use crate::kernels::ATTENTION_WORD_ALIGNMENT_UNMET;

        let no_fp8_mma = storing_fp8(offering(devices::rtx_pro_6000(), 16));
        let with_fp8_mma = offering_fp8();
        for seq_q in [1, 512] {
            for (key, value) in FP8_CACHES {
                let mut paged = cached(seq_q, 4096, key, value).unbounded();
                paged.cache = AttentionCacheLayout::Pages { page_size: 64 };

                let widened = fragment_reads(&no_fp8_mma, &paged);
                assert!(
                    !widened.is_empty() && widened.iter().all(|&read| read == (F16, F16)),
                    "seq_q={seq_q} ({key:?}, {value:?}): got {widened:?}"
                );

                let native = fragment_reads(&with_fp8_mma, &paged);
                assert_eq!(
                    native.iter().any(|&(score, _)| score == E4M3),
                    key == E4M3,
                    "seq_q={seq_q} ({key:?}, {value:?}): native reads {native:?}"
                );
                assert_eq!(
                    native.iter().any(|&(_, val)| val == E4M3),
                    value == E4M3,
                    "seq_q={seq_q} ({key:?}, {value:?}): native reads {native:?}"
                );
            }
        }

        let mut unaligned = cached(1, 4096, E4M3, E4M3).unbounded();
        unaligned.cache = AttentionCacheLayout::Pages { page_size: 64 };
        unaligned.start_bytes.key = 2;
        let declined = HypercubeFragmentPartialAttentionRoutine::prepare(
            &no_fp8_mma,
            &unaligned,
            &HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
        );
        assert_eq!(declined.err(), Some(ATTENTION_WORD_ALIGNMENT_UNMET));
    }

    /// `HypercubeMerge::slot_width_for` selects 4 when the per-plane `dv` divides 4 and falls back
    /// to 2 or 1 otherwise.
    #[test]
    fn slot_width_vectorizes_when_value_dim_divides_four() {
        let hw = offering(devices::h100(), 16);
        assert_eq!(HypercubeMerge::slot_width_for(&hw, 128), 4);
        assert_eq!(HypercubeMerge::slot_width_for(&hw, 96), 4);
        assert_eq!(HypercubeMerge::slot_width_for(&hw, 64), 4);
        assert_eq!(HypercubeMerge::slot_width_for(&hw, 6), 2);
        assert_eq!(HypercubeMerge::slot_width_for(&hw, 5), 1);

        let problem = qwen(1, 4096).unbounded();
        let (bp, _) = HypercubeFragmentPartialAttentionRoutine::prepare(
            &hw,
            &problem,
            &HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
        )
        .expect("default prepares on H100");
        assert_eq!(HypercubeFragmentPartialAttentionRoutine::slot_width(&bp), 4);
    }

    /// The `(1, 8)` swizzled register-held-query settings prepare on FP8 manual-MMA hardware while
    /// keeping `query` at its stored element (`f16`) so no separate query-conversion launch runs.
    #[test]
    fn register_held_query_one_by_eight_swizzled_keeps_query_as_stored_on_fp8_cache() {
        use cubek_microkernel::attention::plane::QueryHolder;
        use cubek_std::microkernel::StageLayout;

        let hw = offering_fp8();
        let decode = cached(1, 4096, E4M3, E4M3).unbounded();
        let item = decode.work_item();
        let matching: Vec<_> = HypercubeFragmentPartialAttentionRoutine::settings(&hw)
            .into_iter()
            .filter(|s| {
                let cube = s.microkernel.cube;
                s.cubes_along_keys.get() == 8
                    && cube.plane.query == QueryHolder::Registers
                    && cube.plane.seq_q.get() == 1
                    && cube.plane.seq_kv.get() == 8
                    && cube.planes_along_queries.get() == 1
                    && cube.layout == StageLayout::SwizzledBlocks
            })
            .collect();
        assert_eq!(matching.len(), 10);
        for setting in matching {
            let (bp, _) = HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &decode, &setting)
                .unwrap_or_else(|e| panic!("{setting} should prepare on FP8 cache: {e:?}"));
            let served = bp.microkernel.served(&item).elements;
            assert_eq!(served.query, F16, "{setting} must read query as stored");
            assert_eq!(served.key, E4M3, "{setting} must read FP8 keys natively");
            assert_eq!(
                served.value, E4M3,
                "{setting} must read FP8 values natively"
            );
            assert_eq!(
                bp.widths.value, 16,
                "{setting} must stage E4M3 values at 128-bit width"
            );
            assert_eq!(
                HypercubeFragmentPartialAttentionRoutine::slot_width(&bp),
                4,
                "{setting} must vectorize partial slots to 4 sum scalars"
            );
        }
    }
}
