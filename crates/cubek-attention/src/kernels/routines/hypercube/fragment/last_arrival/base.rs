use super::kernel::hypercube_last_arrival_fragment_attention_kernel;
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, ArrivingSlotsAttentionWorkspaceView, AttentionArrivingSlots,
    AttentionBinder, AttentionBlueprint, AttentionCacheLayout, AttentionPartitioning,
    AttentionRoutine, AttentionRoutineProblem, AttentionSlotsShape, AttentionWorkspaceArgs,
    AttentionWorkspaceView, HYPERCUBE_ONE_CUBE, HypercubeMerge, PACKED_QUERIES_UNREAD, QueryLayout,
    QueryOrder,
};
use core::num::NonZeroUsize;
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeStagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Interleaved split-keys plane-fragment attention merged in its own launch on the last arrival:
/// each active cube stages its interleaved run of keys and values for its plane fragments, short
/// single-cube boxes write directly to `out` without slots or atomics, inactive cubes terminate
/// immediately, and multi-cube boxes merge vectorized partials on the last arriving cube and reset
/// their arrival counter to zero ([`HypercubeMerge::LastArrival`]).
///
/// Declines packed caches, end-to-end packed queries, single-cube splits, and devices where one
/// cube's stores do not reach another within a launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeLastArrivalFragmentAttentionRoutine;

/// The settings of `HypercubeLastArrivalFragmentAttentionRoutine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalFragmentAttentionRoutineSettings {
    pub microkernel: HypercubeStagedAttentionMicrokernelSettings,
    /// Cubes sharing one box, each on its own interleaved run of the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl HypercubeLastArrivalFragmentAttentionRoutineSettings {
    /// Its microkernel's default on eight cubes a box.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedAttentionMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(8).unwrap(),
    };
}

impl core::fmt::Display for HypercubeLastArrivalFragmentAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

/// What [`HypercubeLastArrivalFragmentAttentionRoutine`] compiles.
pub type HypercubeLastArrivalFragmentAttentionRoutineBlueprint =
    AttentionBlueprint<HypercubeStagedAttentionMicrokernel, StageStorage>;

impl Routine for HypercubeLastArrivalFragmentAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = HypercubeStagedAttentionMicrokernel;
    type Settings = HypercubeLastArrivalFragmentAttentionRoutineSettings;
    type Blueprint = HypercubeLastArrivalFragmentAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Decode-targeted plane-fragment settings
    /// ([`HypercubeStagedAttentionMicrokernelSettings::last_arrival_listed`]) crossed with eight,
    /// four, two, three, six, seven, ten, twelve, sixteen, twenty-four, and thirty-two cubes a
    /// box, lead first. Empty where the device cannot merge across cubes within one launch.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if HypercubeMerge::LastArrival.admits(hw).is_err() {
            return Vec::new();
        }
        [8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32]
            .into_iter()
            .flat_map(|cubes| {
                HypercubeStagedAttentionMicrokernelSettings::DEFAULT
                    .last_arrival_listed(hw)
                    .into_iter()
                    .map(move |microkernel| Self::Settings {
                        microkernel,
                        cubes_along_keys: NonZeroUsize::new(cubes).unwrap(),
                    })
            })
            .collect()
    }

    /// Its cubes' microkernel's; `prepare` adds the slot-width access cap on `Out` so the
    /// last-arrival merge writes whole vectors dividing the slot width.
    fn vectorize(
        microkernel: &HypercubeStagedAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
    }

    /// Its cubes' microkernel walks each cube's run of keys and writes partials, and the last
    /// arrival reads those partials back in the same launch.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &HypercubeLastArrivalFragmentAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = problem.work_item();
        let cube_space = blueprint.partitioning.cube_space();
        blueprint
            .microkernel
            .estimate(&item, cube_space, grid.planes(), estimate);
        if let Some(staging) = estimate.staging.as_mut() {
            staging.reads.push(item.partial_stream(cube_space));
        }
    }

    /// The best hypercube of plane fragments at `settings`, merging on the last arrival with
    /// interleaved key turns and vectorized partial slots.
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
        HypercubeMerge::LastArrival.admits(hw)?;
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
            operand: AttentionOperand::Out,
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

impl AttentionRoutine<HypercubeStagedAttentionMicrokernel, StageStorage>
    for HypercubeLastArrivalFragmentAttentionRoutine
{
    type Kept = ArrivingSlotsAttentionWorkspaceView;

    /// A slot for each cube sharing a box, for every query, and a counter per box of queries.
    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        blueprint: &HypercubeLastArrivalFragmentAttentionRoutineBlueprint,
    ) -> AttentionSlotsShape {
        AttentionSlotsShape {
            split_count: blueprint.partitioning.cubes_along_keys().get(),
            box_query_count: blueprint.microkernel.cube().seq_q(),
        }
    }

    /// One launch: every active cube walks its interleaved key turn, writing single-cube boxes
    /// directly to `out` and merging multi-cube boxes on the last arrival.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<AttentionArrivingSlots>,
        blueprint: HypercubeLastArrivalFragmentAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let [slot_out, slot_max, slot_sum] = args.kept.partials.to_args();
        let arrivals = args.kept.to_arrivals_arg();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        let problem = tensors.problem();
        let cubes = blueprint.partitioning.cubes_along_keys().get();
        let microkernel = blueprint.microkernel;
        let (key, value) = binding.cache.into_tiles()?;
        // Its planes keep their sums in the first, write the output in the second, read the query
        // and the keys' stage in the third and cast their probabilities to the values' element in
        // the last.
        let [sum, out, staged, probabilities] = microkernel
            .served(&problem.work_item())
            .served_kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes of
        // a tile the problem's edge cuts short, and the keys and values are read no further than
        // the attended length, capped at the keys the launch is given, the problem's positions the
        // buffers or their table reach. Inactive cubes terminate without writing; single-cube
        // boxes write directly to `out`; multi-cube boxes write only their own slot and merge
        // `0..active_cube_count` on the last arrival before resetting their arrival counter to
        // zero.
        Ok(move || unsafe {
            hypercube_last_arrival_fragment_attention_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.slot_width_scalars,
                binding.query,
                key,
                value,
                binding.out,
                binding.logsumexp.into(),
                slot_out,
                slot_max,
                slot_sum,
                arrivals,
                binding.tables,
                binding.lengths,
                problem.query_count as u32,
                problem.key_count as u32,
                binding.scale,
                binding.launcher.partitioning_arg(),
                microkernel,
                cubes,
                problem.visibility,
                blueprint.shared_memory.clone(),
                [sum, out, staged, probabilities],
            );
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::binder::AttentionQueryArg;
    use crate::kernels::test_support::{cached, featureless, offering_fp8};
    use crate::kernels::{
        ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_SHORT, AttentionCache, AttentionExecutor,
        AttentionKernel, AttentionQueries, AttentionScoring, AttentionTensors, AttentionVisibility,
        AttentionWorkspace, CubeStagedAttentionRoutine, CubeStagedAttentionRoutineSettings,
        HYPERCUBE_CUBES_UNMET, HypercubeFragmentPartialAttentionRoutine,
        HypercubeFragmentPartialAttentionRoutineSettings, KeyFixup, KvBitWidths, KvSource,
        PackedLayout, PreparedQueryRead, QueryPlacement, ScoreTables,
    };
    use cubecl::cmma::LdMatrixForm;
    use cubecl::frontend::{DynamicScalar, GenericSlot};
    use cubecl::ir::attributes::streaming_buffer_positions;
    use cubecl::ir::{AddressType, ElemType, FloatKind, UIntKind, settings};
    use cubecl::prelude::{
        Atomic, ComptimeOption, Const, KernelBuilder, KernelLauncher, KernelSettings, LaunchArg,
        Tensor, Vector,
    };
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::stage::Pipelining;
    use cubecl::tile::{Partitioning, TileTensor};
    use cubek_microkernel::attention::cube::CubeStagedAttentionMicrokernelSettings;
    use cubek_microkernel::attention::plane::{
        PlaneFragmentAttentionMicrokernelSettings, QueryHolder,
    };
    use cubek_std::devices;
    use cubek_std::microkernel::StageLayout;
    use cubek_std::tensor::PlainTensor;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    /// A `(1, 8)` register-held-query, swizzled, multi-warp microkernel setting.
    fn decode_setting(
        planes_along_values: usize,
        pipelining: Pipelining,
        cubes_along_keys: usize,
    ) -> HypercubeLastArrivalFragmentAttentionRoutineSettings {
        HypercubeLastArrivalFragmentAttentionRoutineSettings {
            microkernel: HypercubeStagedAttentionMicrokernelSettings {
                cube: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings {
                        query: QueryHolder::Registers,
                        ..PlaneFragmentAttentionMicrokernelSettings::fragments(1, 8)
                    },
                    heads: NonZeroUsize::new(1).unwrap(),
                    planes_along_values: NonZeroUsize::new(planes_along_values).unwrap(),
                    pipelining,
                    layout: StageLayout::SwizzledBlocks,
                    ..CubeStagedAttentionMicrokernelSettings::DEFAULT
                },
            },
            cubes_along_keys: NonZeroUsize::new(cubes_along_keys).unwrap(),
        }
    }

    /// On Blackwell (`rtx_pro_6000`), `HypercubeLastArrivalFragment` lists its tight decode-targeted
    /// settings including `planes_along_values ∈ {1, 2, 4}` with `QueryHolder::Registers`,
    /// `(1, 8)` and `(1, 4)` swizzled boxes over `(heads ∈ {1, 4, 8}, planes_along_values ∈ {1, 2, 4})`,
    /// and `cubes_along_keys ∈ {2, 3, 4, 6, 7, 8, 10, 12, 16, 24, 32}`; without
    /// `device_memory_scope`, it lists nothing and declines.
    #[test]
    fn settings_cover_multiwarp_decode_and_decline_without_device_memory_scope() {
        let hw = offering_fp8();
        let listed = HypercubeLastArrivalFragmentAttentionRoutine::settings(&hw);
        assert_eq!(listed.len(), 21 * 11);
        assert_eq!(
            listed[0],
            HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT
        );
        for pv in [1, 2, 4] {
            assert!(
                listed.contains(&decode_setting(pv, Pipelining::SINGLE, 2)),
                "missing single-buffered pv={pv} split=2"
            );
            assert!(
                listed.contains(&decode_setting(pv, Pipelining::DOUBLE, 8)),
                "missing double-buffered pv={pv} split=8"
            );
        }
        for splits in [3, 6, 12, 24] {
            let mut four_head = decode_setting(2, Pipelining::SINGLE, splits);
            four_head.microkernel.cube.heads = NonZeroUsize::new(4).unwrap();
            assert!(
                listed.contains(&four_head),
                "missing single-buffered (1, 8) heads=4 pv=2 split={splits}"
            );
            four_head.microkernel.cube.pipelining = Pipelining::DOUBLE;
            assert!(
                listed.contains(&four_head),
                "missing double-buffered (1, 8) heads=4 pv=2 split={splits}"
            );
            four_head.microkernel.cube.plane.seq_kv = NonZeroUsize::new(4).unwrap();
            assert!(
                listed.contains(&four_head),
                "missing double-buffered (1, 4) heads=4 pv=2 split={splits}"
            );
        }

        let mut unmet = hw;
        devices::features(&mut unmet).device_memory_scope = false;
        assert!(HypercubeLastArrivalFragmentAttentionRoutine::settings(&unmet).is_empty());
        let problem = cached(1, 4096, E4M3, E4M3).unbounded();
        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(
                &unmet,
                &problem,
                &HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT,
            )
            .err(),
            Some(HYPERCUBE_CUBES_UNMET)
        );
    }

    /// Compact `(1, 4)` register-held-query decode (`heads=4, pv=2, DOUBLE`) prepares cleanly at
    /// `splits ∈ {12, 24}` and single-cube `CubeStaged` with 128-bit FP8 value reads and zero query
    /// conversion.
    #[test]
    fn compact_one_by_four_decode_prepares_at_splits_12_and_24() {
        let hw = offering_fp8();
        let decode = cached(1, 4096, E4M3, E4M3).unbounded();
        for splits in [12usize, 24] {
            let mut setting = decode_setting(2, Pipelining::DOUBLE, splits);
            setting.microkernel.cube.plane.seq_kv = NonZeroUsize::new(4).unwrap();
            setting.microkernel.cube.heads = NonZeroUsize::new(4).unwrap();
            let (bp, _) =
                HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &decode, &setting)
                    .unwrap_or_else(|e| panic!("(1, 4) last-arrival splits={splits}: {e:?}"));
            assert_eq!(bp.widths.value, 16);
            assert_eq!(bp.slot_width_scalars, 4);
            let prepared = AttentionExecutor::prepare(&hw, &setting.into(), &decode)
                .unwrap_or_else(|e| panic!("executor splits={splits}: {e:?}"));
            assert_eq!(prepared.query(), &PreparedQueryRead::AsStored);
            assert_eq!(prepared.workspace_bytes().query_bytes, 0);
        }
        let mut cube_setting = CubeStagedAttentionRoutineSettings::DEFAULT;
        cube_setting.microkernel = decode_setting(2, Pipelining::DOUBLE, 12).microkernel.cube;
        cube_setting.microkernel.plane.seq_kv = NonZeroUsize::new(4).unwrap();
        cube_setting.microkernel.heads = NonZeroUsize::new(4).unwrap();
        assert!(cube_setting.microkernel.is_decode_held_query());
        let (cube_bp, _) = CubeStagedAttentionRoutine::prepare(&hw, &decode, &cube_setting)
            .expect("(1, 4) CubeStaged prepares");
        assert_eq!(cube_bp.widths.value, 16);
    }

    /// Every precondition declines cleanly without workspace, with a short workspace, on
    /// featureless hardware, with a single cube split, on a packed cache, or on end-to-end queries.
    #[test]
    fn declines_cleanly_when_preconditions_unmet() {
        let hw = offering_fp8();
        let default = HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT;
        let decode = cached(1, 4096, E4M3, E4M3);

        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &decode, &default).err(),
            Some(ATTENTION_WORKSPACE_ABSENT)
        );

        let (bp, _) = HypercubeLastArrivalFragmentAttentionRoutine::prepare(
            &hw,
            &decode.unbounded(),
            &default,
        )
        .expect("default prepares with unbounded workspace");
        let needed = ArrivingSlotsAttentionWorkspaceView::bytes(
            &decode,
            HypercubeLastArrivalFragmentAttentionRoutine::kept_shape(&decode, &bp),
        );
        let short = AttentionRoutineProblem {
            workspace: Some(crate::kernels::AttentionWorkspaceBytes {
                arrivals_bytes: needed.arrivals_bytes - 1,
                ..needed
            }),
            ..decode.clone()
        };
        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &short, &default).err(),
            Some(ATTENTION_WORKSPACE_SHORT)
        );

        let one_cube = HypercubeLastArrivalFragmentAttentionRoutineSettings {
            cubes_along_keys: NonZeroUsize::MIN,
            ..default
        };
        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(
                &hw,
                &decode.unbounded(),
                &one_cube
            )
            .err(),
            Some(HYPERCUBE_ONE_CUBE)
        );

        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            }),
            ..decode.unbounded()
        };
        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &packed, &default).err(),
            Some(ATTENTION_PACKED_UNREAD)
        );

        let end_to_end = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 16 },
            ..decode.unbounded()
        };
        assert_eq!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &end_to_end, &default).err(),
            Some(PACKED_QUERIES_UNREAD)
        );

        let bare = featureless(hw);
        assert!(
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(
                &bare,
                &decode.unbounded(),
                &default
            )
            .is_err()
        );
    }

    /// E4M3 `val_dim = 128` staged attention selects `widths.value == 16` (128-bit) on
    /// `rtx_pro_6000`, and narrows to `8` when `LdMatrixForm::M16N16B8` is absent or when
    /// `val_dim` is not a multiple of 16.
    #[test]
    fn staged_e4m3_value_width_is_16_on_rtx_pro_6000_and_narrows_safely() {
        let hw = offering_fp8();
        let decode = cached(1, 4096, E4M3, E4M3).unbounded();
        let setting = decode_setting(2, Pipelining::SINGLE, 4);

        let (la_bp, _) =
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &decode, &setting)
                .expect("last-arrival prepares on rtx_pro_6000");
        assert_eq!(la_bp.widths.value, 16);
        assert_eq!(la_bp.slot_width_scalars, 4);

        let partial_setting = HypercubeFragmentPartialAttentionRoutineSettings {
            microkernel: setting.microkernel,
            cubes_along_keys: setting.cubes_along_keys,
        };
        let (part_bp, _) =
            HypercubeFragmentPartialAttentionRoutine::prepare(&hw, &decode, &partial_setting)
                .expect("fragment partial prepares on rtx_pro_6000");
        assert_eq!(part_bp.widths.value, 16);

        let cube_setting = CubeStagedAttentionRoutineSettings {
            microkernel: setting.microkernel.cube,
            ..CubeStagedAttentionRoutineSettings::DEFAULT
        };
        let (cube_bp, _) = CubeStagedAttentionRoutine::prepare(&hw, &decode, &cube_setting)
            .expect("cube staged prepares on rtx_pro_6000");
        assert_eq!(cube_bp.widths.value, 16);

        // Without M16N16B8 (non-paired ldmatrix), staged E4M3 V stays at 8.
        let mut no_pair = hw.clone();
        devices::features(&mut no_pair)
            .matmul
            .ldmatrix_forms
            .remove(&LdMatrixForm::M16N16B8);
        let (narrow_hw_bp, _) =
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&no_pair, &decode, &setting)
                .expect("last-arrival prepares without M16N16B8");
        assert_eq!(narrow_hw_bp.widths.value, 8);

        // Non-multiple-of-16 val_dim (72 = 9 * 8) narrows safely to 8.
        let mut dv72 = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 72), F16);
        dv72.elements.key = E4M3;
        dv72.elements.value = E4M3;
        let dv72 = dv72.unbounded();
        let single_warp = decode_setting(1, Pipelining::SINGLE, 4);
        let (dv72_bp, _) =
            HypercubeLastArrivalFragmentAttentionRoutine::prepare(&hw, &dv72, &single_warp)
                .expect("dv=72 prepares");
        assert_eq!(dv72_bp.widths.value, 8);
    }

    /// `planes_along_values ∈ {1, 2, 4}` with `QueryHolder::Registers` prepares cleanly in both
    /// `HypercubeFragmentPartial` and `HypercubeLastArrivalFragment` with zero query conversion,
    /// and `HypercubeLastArrivalFragment` accounts for its single-launch partial reads in its
    /// estimate.
    #[test]
    fn multiwarp_register_query_prepares_and_estimates_for_partial_and_last_arrival() {
        let hw = offering_fp8();
        let decode = cached(1, 4096, E4M3, E4M3).unbounded();
        for pv in [1, 2, 4] {
            for splits in [2, 4, 8] {
                let la_setting = decode_setting(pv, Pipelining::SINGLE, splits);
                let part_setting = HypercubeFragmentPartialAttentionRoutineSettings {
                    microkernel: la_setting.microkernel,
                    cubes_along_keys: la_setting.cubes_along_keys,
                };
                let la_prepared = AttentionExecutor::prepare(&hw, &la_setting.into(), &decode)
                    .unwrap_or_else(|e| panic!("last-arrival pv={pv} splits={splits}: {e:?}"));
                let part_prepared = AttentionExecutor::prepare(&hw, &part_setting.into(), &decode)
                    .unwrap_or_else(|e| panic!("partial pv={pv} splits={splits}: {e:?}"));

                assert_eq!(la_prepared.query(), &PreparedQueryRead::AsStored);
                assert_eq!(part_prepared.query(), &PreparedQueryRead::AsStored);
                assert_eq!(la_prepared.workspace_bytes().query_bytes, 0);
                assert!(la_prepared.workspace_bytes().arrivals_bytes > 0);
                assert_eq!(part_prepared.workspace_bytes().arrivals_bytes, 0);

                let la_est = AttentionExecutor::estimated(&decode, &la_prepared);
                let part_est = AttentionExecutor::estimated(&decode, &part_prepared);
                assert!(la_est.merge.is_none());
                assert!(part_est.merge.is_some());
                let la_reads = la_est.attention.staging.as_ref().unwrap().reads.len();
                let part_reads = part_est.attention.staging.as_ref().unwrap().reads.len();
                assert_eq!(la_reads, part_reads + 1);
            }
        }
    }

    /// Expanding BOTH `hypercube_fragment_partial_attention_kernel` and
    /// `hypercube_last_arrival_fragment_attention_kernel` on Blackwell (`rtx_pro_6000`) with
    /// `planes_along_values ∈ {1, 2, 4}`, `QueryHolder::Registers`, `widths.value == 16`,
    /// `slot_width_scalars == 4`, `.over_run(S)`, and `.streaming()` succeeds cleanly and marks
    /// only K and V buffers streaming on single-query decode (and none on multi-query prefill).
    #[test]
    fn blackwell_ir_expands_fragment_partial_and_last_arrival_across_multiwarp_and_wide_values() {
        let client = cubecl::test_device().client();
        let hw = offering_fp8();
        let make_scope = |cube_dim: cubecl::CubeDim| {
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
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&client, shape.to_vec(), elem))
        };

        let (batch, heads, kv_heads, head_dim, val_dim, page_size, pages_per_seq) = (
            2usize, 32usize, 8usize, 128usize, 128usize, 64usize, 16usize,
        );
        let pool_pages = batch * pages_per_seq;
        let kv = KvSource::new(AttentionCache::float(
            zeros(&[pool_pages, kv_heads, page_size, head_dim], E4M3),
            zeros(&[pool_pages, kv_heads, page_size, val_dim], E4M3),
        ))
        .paged(zeros(&[batch, pages_per_seq], U32));
        let lengths = zeros(&[batch], U32);

        // Decode (seq_q = 1): OneQuery -> K and V buffers are streaming.
        let decode_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 1, head_dim], F16),
            lengths: lengths.clone(),
        };
        let decode_out = zeros(&[batch, 1, heads, val_dim], F16);
        let decode_probe = AttentionTensors::attention(
            &client,
            decode_queries,
            kv.clone(),
            AttentionScoring::standard(AttentionVisibility::new(false, None, QueryPlacement::Last)),
            decode_out,
        )
        .expect("paged FP8 decode tensors");

        // Allocate one workspace covering every expanded configuration.
        let mut ws_bytes = crate::kernels::AttentionWorkspaceBytes::ZERO;
        for pv in [1, 2, 4] {
            let setting = decode_setting(pv, Pipelining::SINGLE, 4);
            let prepared = AttentionExecutor::prepare(
                &hw,
                &setting.into(),
                &decode_probe.problem().unbounded(),
            )
            .expect("last-arrival prepares");
            ws_bytes = ws_bytes.covering(prepared.workspace_bytes());
        }
        let decode_tensors =
            decode_probe.with_workspace(AttentionWorkspace::allocate(&client, ws_bytes));
        let decode_binder = AttentionBinder::new(&decode_tensors);
        let decode_problem = decode_tensors.problem();

        for (pv, pipelining) in [
            (1, Pipelining::SINGLE),
            (2, Pipelining::DOUBLE),
            (4, Pipelining::SINGLE),
        ] {
            let la_setting = decode_setting(pv, pipelining, 4);
            let part_setting = HypercubeFragmentPartialAttentionRoutineSettings {
                microkernel: la_setting.microkernel,
                cubes_along_keys: la_setting.cubes_along_keys,
            };

            // 1. Expand HypercubeFragmentPartial
            {
                let (bp, grid) = HypercubeFragmentPartialAttentionRoutine::prepare(
                    &hw,
                    decode_problem,
                    &part_setting,
                )
                .unwrap_or_else(|e| panic!("partial prepare pv={pv}: {e:?}"));
                assert_eq!(bp.widths.value, 16);
                assert_eq!(bp.slot_width_scalars, 4);
                let mut bind_grid = grid.clone();
                bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                bind_grid.shared_memory = 0;
                let kept = crate::kernels::PartialSlotsAttentionWorkspaceView::carve(
                    &decode_binder,
                    HypercubeFragmentPartialAttentionRoutine::kept_shape(decode_problem, &bp),
                )
                .expect("partial slots carve");
                let [slot_out_a, slot_max_a, slot_sum_a] = kept.to_args();
                let binding = decode_binder
                    .bind(&bp, &bind_grid, &AttentionQueryArg::AsStored)
                    .expect("partial binds");
                let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");

                use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionExpand};
                use cubecl::tile::launch::{Buffered, Destination, OutputArgs, StoredTileOperand};
                use cubek_compose::{
                    AttentionMicrokernel, CompositionBlueprint, KernelOperands,
                    KernelOperandsLaunch, RawOutputs, RawOutputsLaunch, RawTensorLaunch,
                    hypercube_composition_kernel,
                };
                use cubek_std::scope::Scope;

                let [sum, _, staged, prob] = bp
                    .microkernel
                    .served(&decode_problem.work_item())
                    .served_kernel_elements();
                let out_elem = decode_problem.elements.out;
                let composed = CompositionBlueprint::for_attention_with(
                    Scope::Hypercube,
                    AttentionMicrokernel::HypercubeFragmentPartial {
                        microkernel: bp.microkernel,
                        cube_count: la_setting.cubes_along_keys.get(),
                        visibility: decode_problem.visibility,
                    },
                    bp.shared_memory.clone(),
                    1,
                    1,
                );
                let operands_arg = KernelOperandsLaunch::attention(
                    binding.query,
                    key_a,
                    val_a,
                    None,
                    binding.tables.mask,
                    binding.tables.distance_bias,
                    RawTensorLaunch::u32(binding.lengths),
                    None,
                    &[
                        decode_problem.query_count as u32,
                        decode_problem.key_count as u32,
                    ],
                    binding.scale,
                );
                let raw_out_arg = RawOutputsLaunch::attention_slots(
                    RawTensorLaunch::vectorized(slot_out_a, sum, bp.slot_width_scalars),
                    RawTensorLaunch::scalar(slot_max_a, sum),
                    RawTensorLaunch::scalar(slot_sum_a, sum),
                    None,
                    None,
                );

                let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim);
                type Es = DynamicScalar<GenericSlot<1>>;
                type Ev = DynamicScalar<GenericSlot<2>>;
                type Eo = DynamicScalar<GenericSlot<3>>;
                builder.scope.register_type::<Es>(staged);
                builder.scope.register_type::<Ev>(prob);
                builder.scope.register_type::<Eo>(out_elem);

                let operands_c = KernelOperands::register(operands_arg, &mut launcher);
                let unbound_c = ComptimeOption::<
                    <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
                >::register(ComptimeOptionArgs::None, &mut launcher);
                let o_c = <Buffered as Destination>::Arg::<Eo>::register(
                    OutputArgs::Tensor(binding.out),
                    &mut launcher,
                );
                let raw_out_c = ComptimeOption::<RawOutputs>::register(
                    ComptimeOptionArgs::Some(raw_out_arg),
                    &mut launcher,
                );
                let part_c =
                    Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

                let operands_e = KernelOperands::expand(&operands_c, &mut builder);
                let unbound_e = ComptimeOption::<
                    <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
                >::expand(&unbound_c, &mut builder);
                let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
                let mut raw_out_e = ComptimeOption::<RawOutputs>::expand(&raw_out_c, &mut builder);
                let mut slots_e = ComptimeOptionExpand::None;
                let part_e = Partitioning::expand(&part_c, &mut builder);

                // Buffer positions: 0=Q, 1=K, 2=K page_table, 3=V, 4=V page_table, ...
                // Only K (1) and V (3) value buffers are streaming; Q and page tables are cached.
                let streaming = streaming_buffer_positions(
                    builder.scope.ctx(),
                    builder.scope.state().entry_func,
                );
                assert_eq!(
                    streaming,
                    vec![1, 3],
                    "decode K/V must stream, not Q or page tables"
                );

                hypercube_composition_kernel::expand::<
                    f32,
                    Es,
                    Ev,
                    Eo,
                    Const<1>,
                    Buffered,
                    StoredTileOperand,
                >(
                    &builder.scope,
                    1,
                    &operands_e,
                    &unbound_e,
                    &mut o_e,
                    ComptimeOptionExpand::None,
                    ComptimeOptionExpand::None,
                    &mut raw_out_e,
                    &mut slots_e,
                    ComptimeOptionExpand::None,
                    part_e,
                    composed,
                    [sum, staged, prob, out_elem],
                );
            }

            // 2. Expand HypercubeLastArrivalFragment
            {
                let (bp, grid) = HypercubeLastArrivalFragmentAttentionRoutine::prepare(
                    &hw,
                    decode_problem,
                    &la_setting,
                )
                .unwrap_or_else(|e| panic!("last-arrival prepare pv={pv}: {e:?}"));
                assert_eq!(bp.widths.value, 16);
                assert_eq!(bp.slot_width_scalars, 4);
                let mut bind_grid = grid.clone();
                bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                bind_grid.shared_memory = 0;
                let kept = ArrivingSlotsAttentionWorkspaceView::carve(
                    &decode_binder,
                    HypercubeLastArrivalFragmentAttentionRoutine::kept_shape(decode_problem, &bp),
                )
                .expect("arriving slots carve");
                let [slot_out_a, slot_max_a, slot_sum_a] = kept.partials.to_args();
                let arrivals_a = kept.to_arrivals_arg();
                let binding = decode_binder
                    .bind(&bp, &bind_grid, &AttentionQueryArg::AsStored)
                    .expect("last-arrival binds");
                let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");

                let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim);
                let q_c = TileTensor::register(binding.query, &mut launcher);
                let k_c = TileTensor::register(key_a, &mut launcher);
                let v_c = TileTensor::register(val_a, &mut launcher);
                let o_c = TileTensor::register(binding.out, &mut launcher);
                let lse_c = <ComptimeOption<&mut TileTensor<'static>> as LaunchArg>::register(
                    binding.logsumexp.into(),
                    &mut launcher,
                );
                let so_c = <Tensor<Vector<f32, Const<4>>> as LaunchArg>::register(
                    slot_out_a,
                    &mut launcher,
                );
                let sm_c = <Tensor<f32> as LaunchArg>::register(slot_max_a, &mut launcher);
                let ss_c = <Tensor<f32> as LaunchArg>::register(slot_sum_a, &mut launcher);
                let arr_c = <[Atomic<u32>] as LaunchArg>::register(arrivals_a, &mut launcher);
                let tbl_c = ScoreTables::register(binding.tables, &mut launcher);
                let len_c = <Tensor<u32> as LaunchArg>::register(binding.lengths, &mut launcher);
                let part_c =
                    Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

                let q_e = TileTensor::expand(&q_c, &mut builder);
                let k_e = TileTensor::expand(&k_c, &mut builder);
                let v_e = TileTensor::expand(&v_c, &mut builder);
                let mut o_e = TileTensor::expand(&o_c, &mut builder);
                let lse_e = <ComptimeOption<&mut TileTensor<'static>> as LaunchArg>::expand(
                    &lse_c,
                    &mut builder,
                );
                let mut so_e =
                    <Tensor<Vector<f32, Const<4>>> as LaunchArg>::expand(&so_c, &mut builder);
                let mut sm_e = <Tensor<f32> as LaunchArg>::expand(&sm_c, &mut builder);
                let mut ss_e = <Tensor<f32> as LaunchArg>::expand(&ss_c, &mut builder);
                let arr_e = <[Atomic<u32>] as LaunchArg>::expand(&arr_c, &mut builder);
                let tbl_e = ScoreTables::expand(&tbl_c, &mut builder);
                let len_e = <Tensor<u32> as LaunchArg>::expand(&len_c, &mut builder);
                let part_e = Partitioning::expand(&part_c, &mut builder);

                let streaming = streaming_buffer_positions(
                    builder.scope.ctx(),
                    builder.scope.state().entry_func,
                );
                assert_eq!(streaming, vec![1, 3]);

                let [sum, out_elem, staged, prob] = bp
                    .microkernel
                    .served(&decode_problem.work_item())
                    .served_kernel_elements();
                type E = DynamicScalar<GenericSlot<1>>;
                type Es = DynamicScalar<GenericSlot<2>>;
                type Ev = DynamicScalar<GenericSlot<3>>;
                builder.scope.register_type::<E>(out_elem);
                builder.scope.register_type::<Es>(staged);
                builder.scope.register_type::<Ev>(prob);
                let queries_e = u32::expand(&(), &mut builder);
                let keys_e = u32::expand(&(), &mut builder);
                let scale_e = f32::expand(&(), &mut builder);
                hypercube_last_arrival_fragment_attention_kernel::expand::<f32, E, Es, Ev, Const<4>>(
                    &builder.scope,
                    bp.slot_width_scalars,
                    &q_e,
                    &k_e,
                    &v_e,
                    &mut o_e,
                    lse_e,
                    &mut so_e,
                    &mut sm_e,
                    &mut ss_e,
                    &arr_e,
                    &tbl_e,
                    &len_e,
                    queries_e,
                    keys_e,
                    scale_e,
                    part_e,
                    bp.microkernel,
                    la_setting.cubes_along_keys.get(),
                    decode_problem.visibility,
                    bp.shared_memory.clone(),
                    [sum, out_elem, staged, prob],
                );
            }
        }

        // Prefill (seq_q = 8): ManyQueries -> K and V buffers must NOT be streaming.
        let prefill_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 8, head_dim], F16),
            lengths,
        };
        let prefill_out = zeros(&[batch, 8, heads, val_dim], F16);
        let prefill_tensors = AttentionTensors::attention(
            &client,
            prefill_queries,
            kv,
            AttentionScoring::standard(AttentionVisibility::new(true, None, QueryPlacement::Last)),
            prefill_out,
        )
        .expect("paged FP8 prefill tensors");
        let prefill_binder = AttentionBinder::new(&prefill_tensors);
        let cube_setting = CubeStagedAttentionRoutineSettings {
            microkernel: decode_setting(1, Pipelining::SINGLE, 2).microkernel.cube,
            ..CubeStagedAttentionRoutineSettings::DEFAULT
        };
        let (cube_bp, cube_grid) =
            CubeStagedAttentionRoutine::prepare(&hw, prefill_tensors.problem(), &cube_setting)
                .expect("cube staged prepares on prefill");
        let mut bind_grid = cube_grid.clone();
        bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
        bind_grid.shared_memory = 0;
        let binding = prefill_binder
            .bind(&cube_bp, &bind_grid, &AttentionQueryArg::AsStored)
            .expect("prefill binds");
        let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");
        let (mut launcher, mut builder) = make_scope(cube_grid.launch.cube_dim);
        let q_c = TileTensor::register(binding.query, &mut launcher);
        let k_c = TileTensor::register(key_a, &mut launcher);
        let v_c = TileTensor::register(val_a, &mut launcher);
        let _ = TileTensor::expand(&q_c, &mut builder);
        let _ = TileTensor::expand(&k_c, &mut builder);
        let _ = TileTensor::expand(&v_c, &mut builder);
        assert!(
            streaming_buffer_positions(builder.scope.ctx(), builder.scope.state().entry_func)
                .is_empty(),
            "multi-query prefill must keep KV tiles cached in L2"
        );
    }

    /// `HypercubeLastArrivalFragment` and `CubeStaged` are registered in `AttentionRace::OneQuery`,
    /// and `HypercubeLastArrivalFragment` falls back to `HypercubeFragmentPartial` in
    /// `instead_by_rule`.
    #[test]
    fn registered_in_one_query_race_with_cube_staged() {
        let one_query = crate::kernels::AttentionRace::OneQuery.kernels();
        assert!(one_query.contains(&AttentionKernel::CubeStaged));
        assert!(one_query.contains(&AttentionKernel::HypercubeLastArrivalFragment));
        assert!(one_query.contains(&AttentionKernel::HypercubeFragmentPartial));
        assert_eq!(
            AttentionKernel::HypercubeLastArrivalFragment.instead_by_rule(),
            Some(AttentionKernel::HypercubeFragmentPartial)
        );
    }

    /// On 64 KiB shared-memory square-MMA hardware at `head_dim = val_dim = 512, kv_heads = 2,
    /// heads = 16` (`bf16` Q, `e4m3` paged KV), `HypercubeLastArrivalFragment` decode (`seq_q = 1`)
    /// and `CubeStaged` prefill (`seq_q = 64`) both have `planes_along_values ∈ {2, 4}` candidates
    /// that prepare within 64 KiB LDS and expand cleanly into CubeCL IR.
    #[test]
    fn wide_head_512_decode_and_prefill_expand_in_64k_lds() {
        use crate::kernels::test_support::manual_mma_64k_lds;
        use crate::kernels::{
            ArrivingSlotsAttentionWorkspaceView, AttentionBinder, AttentionCache, AttentionQueries,
            AttentionScoring, AttentionTensors, AttentionVisibility, AttentionWorkspace,
            AttentionWorkspaceBytes, KvSource, QueryPlacement,
        };
        use cubecl::features::MmaConfig;
        use cubecl::ir::{ElemType, FloatKind};
        use cubecl::prelude::{
            Atomic, ComptimeOption, ComptimeOptionArgs, ComptimeOptionExpand, Const, DynamicScalar,
            GenericSlot, LaunchArg, Tensor, Vector,
        };
        use cubecl::tile::TileTensor;
        use cubecl::tile::launch::{Buffered, Destination, OutputArgs, StoredTileOperand};
        use cubek_compose::{
            CompositionBlueprint, KernelOperands, KernelOperandsLaunch, RawTensorLaunch,
            cube_composition_kernel,
        };
        use cubek_microkernel::attention::CacheLines;
        use cubek_std::scope::Scope;

        const BF16: ElemType = ElemType::Float(FloatKind::BF16);
        const F32: ElemType = ElemType::Float(FloatKind::F32);

        let mut hw = manual_mma_64k_lds();
        let mut mma = hw.properties.features.matmul.mma.clone();
        mma.extend([16, 32].map(|k| MmaConfig {
            a_type: BF16,
            b_type: BF16,
            cd_type: F32,
            m: 16,
            n: 16,
            k,
        }));
        hw = devices::offering_mma(hw, mma);

        let (batch, heads, kv_heads, head_dim, val_dim) = (1, 16, 2, 512, 512);
        let (page_size, pages_per_seq) = (64, 4);
        let client = cubecl::test_device().client();
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&client, shape.to_vec(), elem))
        };
        let keys = zeros(&[pages_per_seq, kv_heads, page_size, head_dim], E4M3);
        let values = zeros(&[pages_per_seq, kv_heads, page_size, val_dim], E4M3);
        let page_table = zeros(&[batch, pages_per_seq], U32);
        let kv = KvSource::new(AttentionCache::float(keys, values)).paged(page_table);
        let lengths = zeros(&[batch], U32);

        let make_scope = |cube_dim: cubecl::CubeDim| {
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

        // 1. Decode (`seq_q = 1`): HypercubeLastArrivalFragment pv ∈ {2, 4}, seq_kv ∈ {1, 2}.
        let decode_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 1, head_dim], BF16),
            lengths: lengths.clone(),
        };
        let decode_out = zeros(&[batch, 1, heads, val_dim], BF16);
        let decode_probe = AttentionTensors::attention(
            &client,
            decode_queries,
            kv.clone(),
            AttentionScoring::standard(AttentionVisibility::Attended),
            decode_out,
        )
        .expect("decode tensors");

        let listed_la = HypercubeLastArrivalFragmentAttentionRoutine::settings(&hw);
        let decode_configs = [
            (2usize, 2usize, Pipelining::SINGLE),
            (2, 4, Pipelining::SINGLE),
            (1, 2, Pipelining::DOUBLE),
            (1, 4, Pipelining::DOUBLE),
        ];
        let mut ws_bytes = AttentionWorkspaceBytes::ZERO;
        let la_settings: Vec<_> = decode_configs
            .into_iter()
            .map(|(seq_kv, pv, pipelining)| {
                let setting = listed_la
                    .iter()
                    .copied()
                    .find(|s| {
                        s.cubes_along_keys.get() == 32
                            && s.microkernel.cube.plane.seq_kv.get() == seq_kv
                            && s.microkernel.cube.planes_along_values.get() == pv
                            && s.microkernel.cube.pipelining == pipelining
                            && s.microkernel.cube.heads.get() == 1
                    })
                    .unwrap_or_else(|| {
                        panic!("missing last-arrival seq_kv={seq_kv} pv={pv} {pipelining:?}")
                    });
                let prepared = AttentionExecutor::prepare(
                    &hw,
                    &setting.into(),
                    &decode_probe.problem().unbounded(),
                )
                .unwrap_or_else(|e| panic!("executor prepare seq_kv={seq_kv} pv={pv}: {e:?}"));
                ws_bytes = ws_bytes.covering(prepared.workspace_bytes());
                setting
            })
            .collect();
        let decode_tensors =
            decode_probe.with_workspace(AttentionWorkspace::allocate(&client, ws_bytes));
        let decode_problem = decode_tensors.problem();
        let decode_binder = AttentionBinder::new(&decode_tensors);

        for setting in la_settings {
            let (bp, grid) = HypercubeLastArrivalFragmentAttentionRoutine::prepare(
                &hw,
                decode_problem,
                &setting,
            )
            .unwrap_or_else(|e| panic!("prepare {setting}: {e:?}"));
            assert!(grid.shared_memory <= 64 * 1024);
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let kept = ArrivingSlotsAttentionWorkspaceView::carve(
                &decode_binder,
                HypercubeLastArrivalFragmentAttentionRoutine::kept_shape(decode_problem, &bp),
            )
            .expect("carve slots");
            let [slot_out_a, slot_max_a, slot_sum_a] = kept.partials.to_args();
            let arrivals_a = kept.to_arrivals_arg();
            let binding = decode_binder
                .bind(&bp, &bind_grid, &AttentionQueryArg::AsStored)
                .expect("last-arrival binds");
            let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");

            let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim);
            let q_c = TileTensor::register(binding.query, &mut launcher);
            let k_c = TileTensor::register(key_a, &mut launcher);
            let v_c = TileTensor::register(val_a, &mut launcher);
            let o_c = TileTensor::register(binding.out, &mut launcher);
            let lse_c = <ComptimeOption<&mut TileTensor<'static>> as LaunchArg>::register(
                binding.logsumexp.into(),
                &mut launcher,
            );
            let so_c =
                <Tensor<Vector<f32, Const<4>>> as LaunchArg>::register(slot_out_a, &mut launcher);
            let sm_c = <Tensor<f32> as LaunchArg>::register(slot_max_a, &mut launcher);
            let ss_c = <Tensor<f32> as LaunchArg>::register(slot_sum_a, &mut launcher);
            let arr_c = <[Atomic<u32>] as LaunchArg>::register(arrivals_a, &mut launcher);
            let tbl_c = ScoreTables::register(binding.tables, &mut launcher);
            let len_c = <Tensor<u32> as LaunchArg>::register(binding.lengths, &mut launcher);
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

            let q_e = TileTensor::expand(&q_c, &mut builder);
            let k_e = TileTensor::expand(&k_c, &mut builder);
            let v_e = TileTensor::expand(&v_c, &mut builder);
            let mut o_e = TileTensor::expand(&o_c, &mut builder);
            let lse_e = <ComptimeOption<&mut TileTensor<'static>> as LaunchArg>::expand(
                &lse_c,
                &mut builder,
            );
            let mut so_e =
                <Tensor<Vector<f32, Const<4>>> as LaunchArg>::expand(&so_c, &mut builder);
            let mut sm_e = <Tensor<f32> as LaunchArg>::expand(&sm_c, &mut builder);
            let mut ss_e = <Tensor<f32> as LaunchArg>::expand(&ss_c, &mut builder);
            let arr_e = <[Atomic<u32>] as LaunchArg>::expand(&arr_c, &mut builder);
            let tbl_e = ScoreTables::expand(&tbl_c, &mut builder);
            let len_e = <Tensor<u32> as LaunchArg>::expand(&len_c, &mut builder);
            let part_e = Partitioning::expand(&part_c, &mut builder);

            let [sum, out_elem, staged, prob] = bp
                .microkernel
                .served(&decode_problem.work_item())
                .served_kernel_elements();
            type E = DynamicScalar<GenericSlot<1>>;
            type Es = DynamicScalar<GenericSlot<2>>;
            type Ev = DynamicScalar<GenericSlot<3>>;
            builder.scope.register_type::<E>(out_elem);
            builder.scope.register_type::<Es>(staged);
            builder.scope.register_type::<Ev>(prob);
            let queries_e = u32::expand(&(), &mut builder);
            let keys_e = u32::expand(&(), &mut builder);
            let scale_e = f32::expand(&(), &mut builder);
            hypercube_last_arrival_fragment_attention_kernel::expand::<f32, E, Es, Ev, Const<4>>(
                &builder.scope,
                bp.slot_width_scalars,
                &q_e,
                &k_e,
                &v_e,
                &mut o_e,
                lse_e,
                &mut so_e,
                &mut sm_e,
                &mut ss_e,
                &arr_e,
                &tbl_e,
                &len_e,
                queries_e,
                keys_e,
                scale_e,
                part_e,
                bp.microkernel,
                setting.cubes_along_keys.get(),
                decode_problem.visibility,
                bp.shared_memory.clone(),
                [sum, out_elem, staged, prob],
            );
        }

        // 2. Prefill (`seq_q = 64`): CubeStaged pv = 4 over SwizzledBlocks and AlongKeys/PaddedRows.
        let prefill_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 64, head_dim], BF16),
            lengths,
        };
        let prefill_out = zeros(&[batch, 64, heads, val_dim], BF16);
        let prefill_tensors = AttentionTensors::attention(
            &client,
            prefill_queries,
            kv,
            AttentionScoring::standard(AttentionVisibility::new(true, None, QueryPlacement::Last)),
            prefill_out,
        )
        .expect("prefill tensors");
        let prefill_problem = prefill_tensors.problem();
        let prefill_binder = AttentionBinder::new(&prefill_tensors);
        let listed_cube = CubeStagedAttentionRoutine::settings(&hw);

        for (seq_kv, value_lines, layout, pipelining) in [
            (
                2usize,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
                Pipelining::SINGLE,
            ),
            (
                1,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
                Pipelining::DOUBLE,
            ),
        ] {
            let setting = listed_cube
                .iter()
                .copied()
                .find(|s| {
                    s.microkernel.planes_along_values.get() == 4
                        && s.microkernel.heads.get() == 4
                        && s.microkernel.planes_along_queries.get() == 2
                        && s.microkernel.plane.seq_kv.get() == seq_kv
                        && s.microkernel.plane.value_lines == value_lines
                        && s.microkernel.layout == layout
                        && s.microkernel.pipelining == pipelining
                })
                .unwrap_or_else(|| {
                    panic!("missing prefill setting seq_kv={seq_kv} {value_lines:?} {layout:?}")
                });
            let (bp, grid) = CubeStagedAttentionRoutine::prepare(&hw, prefill_problem, &setting)
                .unwrap_or_else(|e| panic!("prepare prefill seq_kv={seq_kv}: {e:?}"));
            assert!(grid.shared_memory <= 64 * 1024);
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let binding = prefill_binder
                .bind(&bp, &bind_grid, &AttentionQueryArg::AsStored)
                .expect("prefill binds");
            let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");
            let [sum, _, staged, prob] = bp
                .microkernel
                .served(&prefill_problem.work_item())
                .served_kernel_elements();
            let out_elem = prefill_problem.elements.out;
            let composed = CompositionBlueprint::for_attention_with(
                Scope::Cube,
                cubek_compose::AttentionMicrokernel::CubeStaged {
                    microkernel: bp.microkernel,
                    visibility: prefill_problem.visibility,
                    compact: bp.compact_packed_queries,
                },
                bp.shared_memory.clone(),
                1,
                1,
            );
            let operands_arg = KernelOperandsLaunch::attention(
                binding.query,
                key_a,
                val_a,
                None,
                binding.tables.mask,
                binding.tables.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                None,
                &[binding.query_count, 1, prefill_problem.key_count as u32],
                binding.scale,
            );
            let (mut launcher, mut builder) = make_scope(grid.launch.cube_dim);
            type Es = DynamicScalar<GenericSlot<1>>;
            type Ev = DynamicScalar<GenericSlot<2>>;
            type Eo = DynamicScalar<GenericSlot<3>>;
            builder.scope.register_type::<Es>(staged);
            builder.scope.register_type::<Ev>(prob);
            builder.scope.register_type::<Eo>(out_elem);
            let operands_c = KernelOperands::register(operands_arg, &mut launcher);
            let unbound_c = <ComptimeOption<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            > as LaunchArg>::register(
                ComptimeOptionArgs::None, &mut launcher
            );
            let o_c = <Buffered as Destination>::Arg::<Eo>::register(
                OutputArgs::Tensor(binding.out),
                &mut launcher,
            );
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);
            let operands_e = KernelOperands::expand(&operands_c, &mut builder);
            let unbound_e = <ComptimeOption<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            > as LaunchArg>::expand(&unbound_c, &mut builder);
            let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
            let part_e = Partitioning::expand(&part_c, &mut builder);
            let mut raw_out_e = ComptimeOptionExpand::None;
            cube_composition_kernel::expand::<f32, Es, Ev, Eo, Const<1>, Buffered, StoredTileOperand>(
                &builder.scope,
                1,
                &operands_e,
                &unbound_e,
                &mut o_e,
                ComptimeOptionExpand::None,
                &mut raw_out_e,
                part_e,
                composed,
                [sum, staged, prob, out_elem],
            );
        }
    }
}
