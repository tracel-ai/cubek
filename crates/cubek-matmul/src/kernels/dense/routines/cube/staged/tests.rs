//! Tests for the staged cube matmul routine: its settings, what each prepares, and the declines.

mod base {
    use super::super::base::prepare_filled;
    use super::super::*;
    use crate::kernels::MatmulRoutine;
    use crate::kernels::{
        CUBE_STRIPS, MATMUL_PACKED_WALK_PAST_K, MatmulRoutineProblem, MatmulView, machines,
    };
    use core::num::NonZeroUsize;
    use cubecl::features::{MmaConfig, WgmmaConfig, WgmmaElems};
    use cubecl::ir::{ElemType, FloatKind, OpaqueType};
    use cubecl::tile::StageOrder;
    use cubecl::tile::launch::{CopyEngine, Decline, MoveFill};
    use cubecl::tile::layout::ElemAlignment;
    use cubecl::tile::space::{ComputeScope, CubeOrder};
    use cubecl::tile::stage::Pipelining;
    use cubecl::tile::stage::RowChunks;
    use cubecl::tile::stage::StagedOperands;
    use cubecl::tile::{Scratch, StageStorage};
    use cubek_microkernel::matmul::MatmulMicrokernel;
    use cubek_microkernel::matmul::cube::{
        CubeStagedBoxDecline, CubeStagedFill, CubeStagedFillingDecline,
        CubeStagedMatmulMicrokernelSettings, CubeStagedStore, CubeStagedTmaDecline,
        CubeStagedTmaStoreDecline,
    };
    use cubek_microkernel::matmul::plane::{
        PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel,
        PlaneFragmentMatmulMicrokernelSettings,
    };
    use cubek_microkernel::matmul::{
        MatmulDestination, MatmulLayout, MatmulOperand, MatmulOperands, MatmulStoredTile,
        MatmulWorkItem,
    };
    use cubek_std::layout::stored::{Operand, OuterScaleSpread, Packing};
    use cubek_std::layout::tile_order::{TileOrder, TileWords};
    use cubek_std::layout::{BindingOrder, tile_order};
    use cubek_std::matmul_dimensions::{K, M, N};
    use cubek_std::microkernel::{KernelEstimate, Microkernel, StageLayout};
    use cubek_std::routine::{Grid, Routine};
    use cubek_std::{Hardware, devices};

    /// A routine's preparation of a problem at one of its settings, named by the setting.
    type Prepared = (
        String,
        Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
    );

    /// `R` at each of `settings`, prepared on `problem`.
    fn prepared_by<R>(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: Vec<R::Settings>,
    ) -> Vec<Prepared>
    where
        R: Routine<Problem = MatmulRoutineProblem, Blueprint = CubeStagedMatmulRoutineBlueprint>,
    {
        settings
            .iter()
            .map(|settings| (settings.to_string(), R::prepare(hw, problem, settings)))
            .collect()
    }

    /// Every block-scaled setting the cube staged routines list on `hw`, each prepared on
    /// `problem` by its routine, then the default, which the block-scaled autotune races too and
    /// which declines a product its step is not whole steps of.
    fn block_scaled_prepared(hw: &Hardware, problem: &MatmulRoutineProblem) -> Vec<Prepared> {
        let mut prepared = Vec::new();
        prepared.extend(prepared_by::<CubeStagedMatmulRoutine>(
            hw,
            problem,
            CubeStagedMatmulRoutine::block_scaled_settings(hw),
        ));
        prepared.extend(prepared_by::<CubeStagedTmaStoredMatmulRoutine>(
            hw,
            problem,
            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw),
        ));
        prepared.extend(prepared_by::<CubeStagedMatmulRoutine>(
            hw,
            problem,
            vec![CubeStagedMatmulRoutineSettings::DEFAULT],
        ));
        prepared
    }

    /// Every setting against a packed input the cube staged routines list on `hw` (packed, its
    /// one-step boxes among them, and block-scaled), each prepared on `problem` by its routine.
    fn packed_prepared(hw: &Hardware, problem: &MatmulRoutineProblem) -> Vec<Prepared> {
        let mut prepared = Vec::new();
        prepared.extend(prepared_by::<CubeStagedMatmulRoutine>(
            hw,
            problem,
            CubeStagedMatmulRoutine::packed_settings(hw),
        ));
        prepared.extend(prepared_by::<CubeStagedFillerMatmulRoutine>(
            hw,
            problem,
            CubeStagedFillerMatmulRoutine::packed_settings(hw),
        ));
        prepared.extend(block_scaled_prepared(hw, problem));
        prepared
    }

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `hw` whose only matrix instruction is the `16×16×16` `f16` one of the fragment API, summed in
    /// `f32`.
    fn offering(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// The work item a cube staged routine hands its microkernel for `problem`.
    fn work_item_of(problem: &MatmulRoutineProblem) -> MatmulWorkItem {
        MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item()
    }

    fn problem() -> MatmulRoutineProblem {
        MatmulRoutineProblem::dense(37, 29, 19, F16)
    }

    /// The default, its microkernel's settings as `set` leaves them.
    fn default_with(
        set: impl FnOnce(&mut CubeStagedMatmulMicrokernelSettings),
    ) -> CubeStagedMatmulRoutineSettings {
        let mut settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        set(&mut settings.microkernel);
        settings
    }

    /// [`SPLIT_ALONG_K`](CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K), its microkernel's
    /// settings as `set` leaves them.
    fn split_with(
        set: impl FnOnce(&mut CubeStagedMatmulMicrokernelSettings),
    ) -> CubeStagedMatmulRoutineSettings {
        let mut settings = CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K;
        set(&mut settings.microkernel);
        settings
    }

    /// On a device lacking every feature they read (planes, stores reaching other cubes, atomics),
    /// the cube staged routines prepare or decline as unsupported at every setting they list on
    /// the device that has them, never failing otherwise.
    #[test]
    fn every_routine_prepares_or_declines_lacking_every_feature() {
        let full = offering(devices::h100());
        let lacking = devices::lacking_every_feature(full.clone());
        let mut prepared = prepared_by::<CubeStagedMatmulRoutine>(
            &lacking,
            &problem(),
            CubeStagedMatmulRoutine::settings(&full),
        );
        prepared.extend(prepared_by::<CubeStagedFillerMatmulRoutine>(
            &lacking,
            &problem(),
            CubeStagedFillerMatmulRoutine::settings(&full),
        ));
        prepared.extend(prepared_by::<CubeStagedTmaStoredMatmulRoutine>(
            &lacking,
            &problem(),
            CubeStagedTmaStoredMatmulRoutine::settings(&full),
        ));
        prepared.extend(prepared_by::<CubeStagedWgmmaMatmulRoutine>(
            &lacking,
            &problem(),
            CubeStagedWgmmaMatmulRoutine::settings(&full),
        ));
        for (name, prepared) in prepared {
            assert!(
                matches!(prepared, Ok(_) | Err(Decline::Unserved { .. })),
                "{name}: {prepared:?}"
            );
        }
        let region = CubeStagedRegionProblem {
            product: problem(),
            spec: MatmulRegionSpec::default(),
        };
        let non_tma = devices::rdna4();
        let regions = [
            CubeStagedRegionMatmulRoutine::settings(&full),
            CubeStagedRegionMatmulRoutine::all_settings(&non_tma),
        ]
        .concat();
        assert!(!regions.is_empty(), "the full device runs the region path");
        for settings in regions {
            let prepared =
                CubeStagedRegionMatmulRoutine::prepare(&lacking, &region, &settings).map(|_| ());
            assert!(
                matches!(prepared, Ok(()) | Err(Decline::Unserved { .. })),
                "{settings}: {prepared:?}"
            );
        }
    }

    /// Every setting prepares on a row and a col rhs, padded stages and all, but a ring whose
    /// stages the device's shared memory cannot hold; the default always prepares. Each walks the
    /// stage its placement states.
    #[test]
    fn every_setting_prepares_where_the_instruction_is_offered() {
        let hw = offering(devices::bare_strix_halo());
        for problem in [problem(), col_rhs()] {
            for (position, settings) in CubeStagedMatmulRoutine::settings(&hw).iter().enumerate() {
                let prepared = CubeStagedMatmulRoutine::prepare(&hw, &problem, settings);
                let outgrown = matches!(prepared, Err(Decline::SharedMemoryPastDevice { .. }));
                assert!(
                    prepared.is_ok() || (position > 0 && outgrown),
                    "{settings}: {prepared:?}"
                );
                if let Ok((blueprint, _)) = prepared {
                    let partitioning = &blueprint.partitioning;
                    assert_eq!(
                        blueprint.microkernel.stage(&partitioning.cube_space()),
                        partitioning.stage(),
                        "{settings}"
                    );
                }
            }
        }
    }

    /// The deep box on eight planes stages 40 KB padded, two stages in flight filled by the
    /// units: the tile holds the stage waiting behind the contracted one in registers, behind one
    /// slot on a core of 64 KB of shared memory, which two slots are past, and behind two on a
    /// core of 128 KB. Both prepare, the larger core holding one stage more.
    #[test]
    fn the_deep_box_takes_one_slot_where_two_outgrow_the_shared_memory() {
        let count = |n: usize| NonZeroUsize::new(n).unwrap();
        let deep = default_with(|microkernel| {
            microkernel.plane = PlaneFragmentMatmulMicrokernelSettings {
                along_m: count(4),
                along_n: count(4),
                depth: count(2),
                ..microkernel.plane
            };
            microkernel.pipelining = Pipelining::DOUBLE;
        });
        let small = offering(devices::bare_strix_halo());
        let large = {
            let mut hw = small.clone();
            devices::topology(&mut hw).max_shared_memory_size = 128 * 1024;
            hw
        };
        let prepared = |hw: &Hardware| {
            CubeStagedMatmulRoutine::prepare(hw, &col_rhs(), &deep).expect("the deep box prepares")
        };
        let (blueprint, small_grid) = prepared(&small);
        let (_, large_grid) = prepared(&large);
        let stage = blueprint.partitioning.stage().bytes(
            &small,
            StagedOperands::Both,
            &work_item_of(&col_rhs()),
            &blueprint.shared_memory.storage,
            blueprint.microkernel.plane().statement().orders,
            blueprint.microkernel.reads(),
            MatmulOperands::all(None),
            |fill| blueprint.microkernel.fill().engine_of(fill),
        );
        assert!(small_grid.shared_memory < 2 * stage, "{small_grid:?}");
        assert_eq!(large_grid.shared_memory - small_grid.shared_memory, stage);
    }

    /// Over a stack whose outer scales are one a row of each slab, every packed setting that
    /// prepares more than one stage in flight under per-row scales declines, and every other
    /// prepares or declines as it does there.
    #[test]
    fn a_ring_declines_a_stack_scaled_by_slab_row() {
        let hw = offering(devices::bare_strix_halo());
        let settings = [
            CubeStagedMatmulRoutine::packed_settings(&hw),
            CubeStagedMatmulRoutine::packed_group_settings(),
        ]
        .concat();
        let prepared = |spread| {
            prepared_by::<CubeStagedMatmulRoutine>(
                &hw,
                &MatmulRoutineProblem::routed_over_row_scaled_stack(spread),
                settings.clone(),
            )
        };
        let by_slab_row = prepared(OuterScaleSpread::PerSlabRow);
        let by_row = prepared(OuterScaleSpread::PerRow);
        let ring = |row: &Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>| {
            row.as_ref()
                .is_ok_and(|(blueprint, _)| blueprint.microkernel.pipelining().stage_count() > 1)
        };
        for ((name, slab_row), (_, row)) in by_slab_row.iter().zip(&by_row) {
            let expected = match ring(row) {
                true => Some(&CubeStagedMatmulRoutine::ROW_SCALES_IN_A_RING),
                false => row.as_ref().err(),
            };
            assert_eq!(slab_row.as_ref().err(), expected, "{name}");
        }
        assert!(
            by_row.iter().any(|(_, row)| ring(row)),
            "no ring among the packed settings"
        );
        assert!(
            by_slab_row.iter().any(|(_, slab_row)| slab_row.is_ok()),
            "no packed setting serves a stack scaled by slab row"
        );
    }

    /// A setting settles to one launch at an anchored row count and at a row count the key
    /// anchors to it: the tuner ranks a candidate on the first and launches it on the second, so
    /// what one cube holds, its shape, its ring and its fill are the same for both, and so is a
    /// decline. A box sixteen fragments high cuts a tile of 244 rows short and none of 256, and a
    /// tile cut short is where its fragments bounce through a window.
    #[test]
    fn a_setting_settles_alike_at_the_rows_a_key_anchors() {
        use crate::kernels::{MatmulBatching, MatmulKey, OperandKey};
        let hw = offering(devices::bare_strix_halo());
        let key = |m, n, k, rhs| {
            MatmulKey::dense(
                F16,
                m,
                n,
                k,
                1,
                OperandKey::float(Some(K), MatmulBatching::Batched),
                OperandKey::float(Some(rhs), MatmulBatching::Shared),
            )
        };
        let ranked = |problem: &MatmulRoutineProblem,
                      settings: &CubeStagedMatmulRoutineSettings| {
            CubeStagedMatmulRoutine::prepare(&hw, problem, settings)
                .map(|(blueprint, grid)| {
                    (
                        grid.shared_memory,
                        grid.launch.cube_dim,
                        blueprint.partitioning.cube_space().space,
                        blueprint.microkernel.pipelining(),
                        blueprint.microkernel.fill(),
                    )
                })
                .map_err(|decline| format!("{decline:?}"))
        };
        for (n, k, rhs) in [(4096, 1024, N), (1024, 3072, K)] {
            let anchored = key(256, n, k, rhs).to_float_problem();
            let short = key(244, n, k, rhs).to_float_problem();
            let default = CubeStagedMatmulRoutineSettings::DEFAULT;
            assert!(
                ranked(&short, &default).is_ok(),
                "the default on n {n}, k {k}"
            );
            for settings in CubeStagedMatmulRoutine::settings(&hw) {
                assert_eq!(
                    ranked(&anchored, &settings),
                    ranked(&short, &settings),
                    "{settings} on n {n}, k {k}"
                );
            }
        }
    }

    /// The `16×16×16` `f16` shape summed in `f32`.
    const SHAPE: MmaConfig = MmaConfig {
        a_type: F16,
        b_type: F16,
        cd_type: F32,
        m: 16,
        n: 16,
        k: 16,
    };

    /// The instruction the default elects on `hw` for `problem`, and the width its planes launch.
    fn elected(hw: Hardware, problem: &MatmulRoutineProblem) -> (PlaneFragmentInstruction, usize) {
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        let (blueprint, grid) = CubeStagedMatmulRoutine::prepare(&hw, problem, &settings)
            .expect("the plane routine prepares everywhere");
        (
            blueprint.microkernel.plane().instruction(),
            grid.planes().width,
        )
    }

    /// The tile layer's pick alone: the vendor's transport for a sum written out, and not the tile
    /// DSL's at the same shape, which would build a twin.
    #[test]
    fn the_candidates_are_the_tiles_pick_alone() {
        let hw = devices::offering_mma(offering(devices::bare_strix_halo()), [SHAPE]);
        let item = MatmulView::new(&problem(), CubeStagedMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        let settings = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let instructions: Vec<_> =
            PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings)
                .map(|candidate| candidate.instruction())
                .collect();
        assert_eq!(
            instructions,
            [PlaneFragmentInstruction::Cmma { shape: SHAPE }]
        );
    }

    /// No two settings the cube staged routines list build the same kernel: on a device offering
    /// its `f16` instruction to both transports, no two settings that prepare a product prepare
    /// the same blueprint, so a race times each kernel once. The instruction is the tile layer's,
    /// so a setting that named a transport would repeat another setting's kernel.
    #[test]
    fn no_two_settings_build_the_same_kernel() {
        let eight = MmaConfig {
            m: 8,
            n: 8,
            k: 8,
            ..SHAPE
        };
        let narrow = MmaConfig { n: 8, ..SHAPE };
        let devices = [
            (
                "strix_halo",
                devices::offering_mma(offering(devices::strix_halo()), [narrow]),
            ),
            (
                "h100",
                devices::offering_mma(offering(devices::h100()), [narrow]),
            ),
            (
                "m2_pro",
                devices::offering_mma(
                    devices::offering_cmma(
                        devices::without_matrix_instructions(devices::m2_pro()),
                        [eight],
                    ),
                    [eight],
                ),
            ),
        ];
        for (device, hw) in devices {
            for problem in [
                MatmulRoutineProblem::dense(1024, 1024, 1024, F16),
                col_rhs(),
            ] {
                let mut prepared = Vec::new();
                prepared.extend(prepared_by::<CubeStagedMatmulRoutine>(
                    &hw,
                    &problem,
                    CubeStagedMatmulRoutine::settings(&hw),
                ));
                prepared.extend(prepared_by::<CubeStagedFillerMatmulRoutine>(
                    &hw,
                    &problem,
                    CubeStagedFillerMatmulRoutine::settings(&hw),
                ));
                prepared.extend(prepared_by::<CubeStagedTmaStoredMatmulRoutine>(
                    &hw,
                    &problem,
                    CubeStagedTmaStoredMatmulRoutine::settings(&hw),
                ));
                let built: Vec<_> = prepared
                    .into_iter()
                    .filter_map(|(name, prepared)| Some((name, prepared.ok()?.0)))
                    .collect();
                assert!(!built.is_empty(), "{device}: no setting prepares");
                for (position, (name, blueprint)) in built.iter().enumerate() {
                    for (other, other_blueprint) in &built[position + 1..] {
                        assert!(
                            blueprint != other_blueprint,
                            "{device}: {name} and {other} build the same kernel"
                        );
                    }
                }
            }
        }
    }

    /// Each list of the merged routine holds each setting once on every device stub: merging the
    /// rings that differed only in where a waiting stage sat, and the engines' lists into the
    /// units', repeats no candidate.
    #[test]
    fn every_list_holds_each_setting_once() {
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            for listed in [
                CubeStagedMatmulRoutine::settings(&hw),
                CubeStagedMatmulRoutine::packed_settings(&hw),
                CubeStagedMatmulRoutine::block_scaled_settings(&hw),
            ] {
                for (index, settings) in listed.iter().enumerate() {
                    assert!(
                        !listed[..index].contains(settings),
                        "{settings} is listed twice on {hw:?}"
                    );
                }
            }
        }
    }

    /// Each setting the two routines whose planes drain their box whole list is one Tunable of a
    /// race's set, in the order listed, so the lists' members, order and names are the sets'.
    /// `CubeStagedRegionMatmulRoutine` opens with `CubeStagedTmaStoredMatmulRoutine`'s prompt
    /// boxes and appends compact `16×N` and `32×N` decode whole-box settings.
    #[test]
    fn the_whole_box_routines_list_the_same_settings_in_order() {
        fn names(settings: Vec<impl core::fmt::Display>) -> Vec<String> {
            settings.iter().map(ToString::to_string).collect()
        }
        let (_, hw) = machines()
            .into_iter()
            .find(|(machine, _)| *machine == "rtx-pro-6000")
            .expect("the composition's device offering block-scaled instructions");
        let float = [
            "units=2x8x4 planes=2x2 stages_in_flight=3 filling_planes=1",
            "units=2x4x4 planes=2x2 stages_in_flight=3 filling_planes=1",
        ];
        let region_float = [
            "units=2x8x4 planes=2x2 stages_in_flight=3 filling_planes=1",
            "units=2x4x4 planes=2x2 stages_in_flight=3 filling_planes=1",
            "units=1x2x2 planes=1x2 stages_in_flight=3 filling_planes=0",
            "units=1x2x2 planes=1x4 stages_in_flight=3 filling_planes=0",
            "units=1x4x2 planes=1x4 stages_in_flight=3 filling_planes=0",
            "units=2x2x2 planes=1x2 stages_in_flight=3 filling_planes=0",
            "units=2x2x2 planes=1x4 stages_in_flight=3 filling_planes=0",
            "units=2x4x2 planes=1x4 stages_in_flight=3 filling_planes=0",
        ];
        let block_scaled = [
            "units=4x4x2 planes=2x4 stages_in_flight=3 filling_planes=0",
            "units=2x4x2 planes=4x2 stages_in_flight=3 filling_planes=0",
            "units=2x4x2 planes=2x4 stages_in_flight=3 filling_planes=0",
            "units=2x4x4 planes=4x2 stages_in_flight=3 filling_planes=0",
            "units=2x4x4 planes=2x4 stages_in_flight=3 filling_planes=0",
            "units=4x4x2 planes=2x4 stages_in_flight=4 filling_planes=2",
        ];
        let named = |routine: &str, settings: &[&str]| -> Vec<String> {
            settings
                .iter()
                .map(|setting| format!("{routine} {setting}"))
                .collect()
        };
        let tma_stored = "cube-staged-tma-stored-matmul";
        let region = "cube-staged-region-matmul";
        assert_eq!(
            names(CubeStagedTmaStoredMatmulRoutine::settings(&hw)),
            named(tma_stored, &float)
        );
        let tma_stored_block_scaled =
            names(CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(&hw));
        let expected_tma_prefix = named(tma_stored, &block_scaled);
        assert_eq!(
            &tma_stored_block_scaled[..expected_tma_prefix.len()],
            expected_tma_prefix.as_slice()
        );
        assert!(
            tma_stored_block_scaled.len() > expected_tma_prefix.len(),
            "tma_stored block_scaled_settings should append extended whole-box settings"
        );
        assert_eq!(
            names(CubeStagedRegionMatmulRoutine::settings(&hw)),
            named(region, &region_float)
        );
        let region_block_scaled = names(CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw));
        let expected_prefix = named(region, &block_scaled);
        assert_eq!(
            &region_block_scaled[..expected_prefix.len()],
            expected_prefix.as_slice()
        );
        assert!(
            region_block_scaled.len() > expected_prefix.len(),
            "region block_scaled_settings should append TMA decode whole-box settings"
        );
    }

    /// The TMA engine fills a stage only where the tile's own engine decision lands it there:
    /// wherever cubek's checks of the descriptor pass, the tile agrees, so no setting on any of
    /// these problems prepares by TMA to be refused as a stage the tile lands no box of.
    #[test]
    fn a_tma_fill_agrees_with_the_tiles_engine() {
        let hw = devices::offering_mma(offering(devices::h100()), [MmaConfig { n: 8, ..SHAPE }]);
        let mut landed = 0;
        for problem in [
            MatmulRoutineProblem::dense(1024, 1024, 1024, F16),
            col_rhs(),
            col_rhs_of(256, 512, 64),
            problem(),
        ] {
            for settings in CubeStagedMatmulRoutine::settings(&hw) {
                let filled = prepare_filled(
                    &hw,
                    &problem,
                    &settings.microkernel,
                    settings.cube_order,
                    CubeStagedFill::BY_TMA,
                );
                match filled {
                    Ok(_) => landed += 1,
                    Err(decline) => assert_ne!(
                        decline,
                        crate::kernels::MATMUL_TILE_LANDS_NO_TMA_BOX,
                        "{settings} on {problem:?}"
                    ),
                }
            }
        }
        assert!(landed > 0, "no setting lands by TMA");
    }

    /// On a device with neither copy engine, the merged routine fills every stage by the units.
    #[test]
    fn without_a_copy_engine_every_stage_is_filled_by_the_units() {
        let mut hw =
            devices::offering_mma(offering(devices::h100()), [MmaConfig { n: 8, ..SHAPE }]);
        devices::features(&mut hw)
            .types
            .opaque
            .remove(&OpaqueType::Barrier);
        assert!(!hw.unit_async_copy() && !hw.bulk_tensor_copy());
        let mut prepared = 0;
        for problem in [
            MatmulRoutineProblem::dense(1024, 1024, 1024, F16),
            col_rhs(),
        ] {
            for settings in CubeStagedMatmulRoutine::settings(&hw) {
                let Ok((blueprint, _)) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                else {
                    continue;
                };
                prepared += 1;
                assert_eq!(
                    blueprint.microkernel.fill().engine,
                    CopyEngine::Units,
                    "{settings}"
                );
            }
        }
        assert!(prepared > 0, "no setting prepares");
    }

    /// A device offering its shape only under the tile DSL's transport runs it there.
    #[test]
    fn a_shape_offered_only_to_mma_runs_through_it() {
        let hw = devices::offering_mma(devices::bare_strix_halo(), [SHAPE]);
        let (instruction, width) = elected(hw, &problem());
        assert!(
            matches!(instruction, PlaneFragmentInstruction::Mma { .. }),
            "{instruction}"
        );
        assert_eq!(width, 32);
    }

    /// Hopper's plane group MMA of `f16` into `f32`: `64 × n × 16`, `n` a multiple of 8 to 256.
    const WGMMA_F16: WgmmaConfig = WgmmaConfig {
        elems: WgmmaElems {
            a: F16,
            b: F16,
            cd: F32,
        },
        m: 64,
        n_granularity: 8,
        n_max: 256,
        k: 16,
    };

    /// An H100 offering its plane group MMA beside a fragment instruction.
    fn hopper() -> Hardware {
        devices::offering_wgmma(offering(devices::h100()), [WGMMA_F16])
    }

    /// On a device with a plane group MMA, only the plane group routine's setting runs it, on a col
    /// rhs, and declines a row rhs it cannot read; every setting of the units' routine prepares as
    /// it does without one, on any other instruction.
    #[test]
    fn only_the_setting_that_asks_for_it_runs_the_plane_group_mma() {
        let hw = hopper();
        let wgmma = CubeStagedWgmmaMatmulRoutine::settings(&hw);
        assert_eq!(wgmma.len(), 1);
        assert!(
            CubeStagedMatmulRoutine::settings(&hw)
                .iter()
                .all(|settings| settings.microkernel.plane.holder == ComputeScope::Plane)
        );
        for (problem, col) in [(problem(), false), (col_rhs(), true)] {
            let prepared = CubeStagedWgmmaMatmulRoutine::prepare(&hw, &problem, &wgmma[0]);
            match (col, prepared) {
                (true, Ok((blueprint, _))) => assert!(matches!(
                    blueprint.microkernel.plane().instruction(),
                    PlaneFragmentInstruction::Wgmma { n: 128, .. }
                )),
                (false, Err(Decline::Unserved { .. })) => {}
                (_, prepared) => panic!("on a col rhs {col}: {prepared:?}"),
            }
            for (position, settings) in CubeStagedMatmulRoutine::settings(&hw).iter().enumerate() {
                match CubeStagedMatmulRoutine::prepare(&hw, &problem, settings) {
                    Ok((blueprint, _)) => assert!(
                        !matches!(
                            blueprint.microkernel.plane().instruction(),
                            PlaneFragmentInstruction::Wgmma { .. }
                        ),
                        "{settings}"
                    ),
                    Err(Decline::SharedMemoryPastDevice { .. }) if position > 0 => {}
                    prepared => panic!("{settings} on a col rhs {col}: {prepared:?}"),
                }
            }
        }
    }

    /// A `128 × 256 × 512` `f16` product whose rhs is a col rhs: an `[n, k]` buffer behind the
    /// `[k, n]` view.
    fn col_rhs() -> MatmulRoutineProblem {
        col_rhs_of(128, 256, 512)
    }

    /// An `f16` product of `m × n × k` whose rhs lies col-major, `K` its rows: what one TMA box
    /// lands whole under a matrix instruction.
    fn col_rhs_of(m: usize, n: usize, k: usize) -> MatmulRoutineProblem {
        use crate::kernels::{MatmulBatching, MatmulKey, OperandKey};
        MatmulKey::dense(
            F16,
            m,
            n,
            k,
            1,
            OperandKey::float(Some(K), MatmulBatching::Batched),
            OperandKey::float(Some(K), MatmulBatching::Shared),
        )
        .to_float_problem()
    }

    /// Both matrix transports load their `B` col-major, so a col rhs is bound in its buffer's
    /// order and read in lines along `K`.
    #[test]
    fn the_matrix_transports_bind_a_col_rhs_in_its_buffers_order() {
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        let prepared = |hw: Hardware| {
            CubeStagedMatmulRoutine::prepare(&hw, &col_rhs(), &settings)
                .expect("the routine runs here")
                .0
        };
        let cmma = prepared(offering(devices::bare_strix_halo()));
        let mma = prepared(devices::offering_mma(devices::bare_strix_halo(), [SHAPE]));
        for blueprint in [cmma, mma] {
            assert_eq!(
                blueprint.microkernel.plane().statement().orders.rhs,
                BindingOrder::InBufferOrder,
                "{}",
                blueprint.microkernel.plane().instruction()
            );
            assert!(blueprint.widths.rhs > 1, "{:?}", blueprint.widths);
        }
    }

    /// A row rhs is bound as the product names it whatever the instruction.
    #[test]
    fn a_row_rhs_is_bound_as_the_product_names_it() {
        let problem = MatmulRoutineProblem::dense(128, 256, 512, F16);
        let hw = offering(devices::bare_strix_halo());
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(
            &hw,
            &problem,
            &CubeStagedMatmulRoutineSettings::DEFAULT,
        )
        .expect("the routine runs here");
        assert_eq!(
            blueprint.microkernel.plane().statement().orders.rhs,
            BindingOrder::Stated
        );
    }

    /// No instruction for the elements, or a plane whose width the device will not commit to, which
    /// a fragment spread across the plane needs: the plane routine refuses, as a plane holds a
    /// fragment, and the unit routines take the product.
    #[test]
    fn the_plane_routine_refuses_where_no_matrix_instruction_runs() {
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        for hw in [
            devices::bare_strix_halo(),
            offering(devices::rdna_range()),
            offering(devices::wgpu_no_subgroups()),
        ] {
            let prepared = CubeStagedMatmulRoutine::prepare(&hw, &problem(), &settings);
            assert!(prepared.is_err(), "{hw:?}");
        }
    }
    /// The device prunes the list: the boxes measured best where an engine fills the stages are
    /// listed only where that engine runs, beside every setting a device without one lists.
    #[test]
    fn the_engines_boxes_are_listed_only_where_an_engine_runs() {
        let with_engines = CubeStagedMatmulRoutine::settings(&devices::h100());
        for hw in [devices::strix_halo(), devices::wgpu_no_subgroups()] {
            let without = CubeStagedMatmulRoutine::settings(&hw);
            assert!(
                without
                    .iter()
                    .all(|settings| with_engines.contains(settings)),
                "{hw:?}"
            );
            assert!(with_engines.len() > without.len(), "{hw:?}");
        }
    }
    /// A CPU runtime offers no matrix instruction, so it runs no plane: the plane routine
    /// declines there, and the unit routine is the floor.
    #[test]
    fn declines_a_cube_past_the_units_a_cpu_holds() {
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        let declined = CubeStagedMatmulRoutine::prepare(&devices::cpu_12(), &problem(), &settings);
        assert!(declined.is_err(), "{declined:?}");
    }
    /// A second stage in flight holds a second stage of shared memory, and the blueprint carries
    /// the depth to the kernel's ring.
    #[test]
    fn a_double_ring_holds_two_stages() {
        let hw = offering(devices::bare_strix_halo());
        let problem = MatmulRoutineProblem::dense(256, 512, 64, F16);
        let prepared = |ring| {
            let settings = default_with(|microkernel| microkernel.pipelining = ring);
            CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the routine runs here")
        };
        let (single, single_grid) = prepared(Pipelining::SINGLE);
        let (double, double_grid) = prepared(Pipelining::DOUBLE);
        let stage = single.partitioning.stage().bytes(
            &hw,
            StagedOperands::Both,
            &work_item_of(&problem),
            &single.shared_memory.storage,
            single.microkernel.plane().statement().orders,
            single.microkernel.reads(),
            MatmulOperands::all(None),
            |fill| single.microkernel.fill().engine_of(fill),
        );
        assert_eq!(double_grid.shared_memory - single_grid.shared_memory, stage);
        assert_eq!(double.microkernel.pipelining(), Pipelining::DOUBLE);
        assert_eq!(single.microkernel.pipelining(), Pipelining::SINGLE);
    }

    /// An RDNA GPU as ROCm reports it, its target's lanes laid out as `core`'s: planes of 32 and
    /// the 16-bit `16 × 16` matrix cores, sixteen and thirty-two deep, as the fragment API and the
    /// manual mma.
    fn rocm_rdna(core: cubecl::ir::amd::AmdWmma) -> Hardware {
        use cubecl::ir::amd::AmdMatrixCore;
        use cubecl::ir::{FragmentPositions, TargetProperties};

        let mut hw = devices::rdna_range();
        let topology = devices::topology(&mut hw);
        topology.plane_size_min = 32;
        topology.plane_size_max = 32;
        topology.max_shared_memory_size = 64 * 1024;
        let shapes = || {
            [16, 32].map(|k| MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k,
            })
        };
        let hw = devices::offering_mma(devices::offering_cmma(hw, shapes()), shapes());
        let mut mma = AmdMatrixCore::Wmma(core).mma_properties();
        mma.fragment_positions = FragmentPositions::AsElementPositions;
        Hardware::new(hw.properties.clone(), &TargetProperties { mma })
    }

    /// An `f16` activation of `rows` rows against an NVFP4 weight of 288 columns, over 512 of
    /// `K`: columns no box divides.
    fn against_an_nvfp4_weight(rows: usize) -> MatmulRoutineProblem {
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        MatmulRoutineProblem::packed(
            rows,
            288,
            512,
            F16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        )
    }

    /// The boxes staging a packed rhs as it is stored, its planes decoding it as each fragment
    /// loads, are listed where a plane decodes it: on RDNA4 the cube staged routine and the
    /// hypercube both prepare the tall box against an NVFP4 weight at rows and columns no box
    /// divides, the hypercube's cubes staging the weight as the cube staged walk does. RDNA3's
    /// plane holds each cell twice, so its weights lie block by block: the boxes are listed, and
    /// dequantize the weight in their fill.
    #[test]
    fn a_packed_rhs_staged_as_stored_is_listed_where_a_plane_decodes_it() {
        use crate::kernels::{
            HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineSettings,
        };
        use cubecl::ir::amd::AmdWmma;
        use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
        use cubek_microkernel::matmul::plane::{
            PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel,
        };

        let problem = against_an_nvfp4_weight(200);
        let stored = CubeStagedMatmulRoutine::STORED_WIDEST
            .into_iter()
            .chain(CubeStagedMatmulRoutine::STORED_TALL);
        let tall =
            CubeStagedMatmulRoutineSettings::on_grid(CubeStagedMatmulRoutine::STORED_TALL[2]);

        let rdna4 = rocm_rdna(AmdWmma::Rdna4);
        assert!(CubeStagedMatmulRoutine::packed_settings(&rdna4).contains(&tall));
        CubeStagedMatmulRoutine::prepare(&rdna4, &problem, &tall).expect("RDNA4 runs the tall box");
        let hypercube = HypercubeLastArrivalMatmulRoutineSettings {
            microkernel: HypercubeStagedMatmulMicrokernelSettings {
                cube: tall.microkernel,
            },
            cubes_per_worker: NonZeroUsize::new(4).unwrap(),
        };
        assert!(HypercubeLastArrivalMatmulRoutine::packed_settings(&rdna4).contains(&hypercube));
        let hypercube_problem = problem
            .clone()
            .with_workspace(crate::kernels::MatmulWorkspaceCapacity::UNBOUNDED);
        HypercubeLastArrivalMatmulRoutine::prepare(&rdna4, &hypercube_problem, &hypercube)
            .expect("RDNA4's hypercube runs the tall box");

        let rdna3 = rocm_rdna(AmdWmma::Rdna3);
        let decoding = PlaneFragmentMatmulMicrokernel::decoding_on;
        assert_eq!(decoding(&rdna4), PlaneFragmentDecoding::EachCodeOnce);
        assert_eq!(decoding(&rdna3), PlaneFragmentDecoding::EachCodeRepeated);
        let rdna3 = CubeStagedMatmulRoutine::packed_settings(&rdna3);
        for settings in stored {
            assert!(
                rdna3.contains(&CubeStagedMatmulRoutineSettings::on_grid(settings)),
                "{settings}"
            );
        }
    }

    /// Prompt lengths inside one box run one kernel: against an NVFP4 weight only, the comptime
    /// values a cube staged launch and a hypercube launch of the tall box take are equal at 33
    /// rows and at 34: the partitioning each compiles, its walk, and every operand's width.
    #[test]
    fn prompt_lengths_inside_one_box_launch_equal_comptime_values() {
        use crate::kernels::{
            HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineSettings,
            MatmulPartitioning, MatmulWorkspaceCapacity,
        };
        use cubecl::ir::amd::AmdWmma;
        use cubek_microkernel::matmul::MatmulRowsKind;
        use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;

        let hw = rocm_rdna(AmdWmma::Rdna4);
        // The partitioning a launch over a packed input compiles: the dimensions its blocks'
        // scales cut compiled in.
        let compiled = |problem: &MatmulRoutineProblem,
                        rows_kind: MatmulRowsKind,
                        partitioning: &MatmulPartitioning| {
            let blocks = MatmulView::new(problem, rows_kind)
                .expect(MatmulView::PREPARED)
                .blocks()
                .expect("an NVFP4 weight splits the product into blocks");
            partitioning.kernel_compiling(&blocks.scaled_dimensions())
        };
        let tall =
            CubeStagedMatmulRoutineSettings::on_grid(CubeStagedMatmulRoutine::STORED_TALL[2]);
        let staged = |rows| {
            let problem = against_an_nvfp4_weight(rows);
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &tall)
                .expect("RDNA4 runs the tall box");
            (
                compiled(
                    &problem,
                    CubeStagedMatmulRoutine::ROWS_KIND,
                    &blueprint.partitioning,
                ),
                blueprint.shared_memory,
                blueprint.widths,
            )
        };
        assert_eq!(staged(33), staged(34));

        let hypercube = HypercubeLastArrivalMatmulRoutineSettings {
            microkernel: HypercubeStagedMatmulMicrokernelSettings {
                cube: tall.microkernel,
            },
            cubes_per_worker: NonZeroUsize::new(4).unwrap(),
        };
        let hypercube_at = |rows| {
            let problem =
                against_an_nvfp4_weight(rows).with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let (blueprint, _) =
                HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &hypercube)
                    .expect("RDNA4's hypercube runs the tall box");
            (
                compiled(
                    &problem,
                    HypercubeLastArrivalMatmulRoutine::ROWS_KIND,
                    &blueprint.partitioning,
                ),
                blueprint.shared_memory,
                blueprint.widths,
            )
        };
        assert_eq!(hypercube_at(33), hypercube_at(34));
    }

    /// The tall box's blueprint against [`against_an_nvfp4_weight`] of 200 rows on RDNA4, which
    /// stages the weight as it is stored and decodes it as each fragment loads, and its estimate.
    fn tall_box_decoding_at_its_fragments() -> (
        MatmulRoutineProblem,
        CubeStagedMatmulRoutineBlueprint,
        KernelEstimate,
    ) {
        use cubecl::ir::amd::AmdWmma;

        let problem = against_an_nvfp4_weight(200);
        let tall =
            CubeStagedMatmulRoutineSettings::on_grid(CubeStagedMatmulRoutine::STORED_TALL[2]);
        let (blueprint, grid) =
            CubeStagedMatmulRoutine::prepare(&rocm_rdna(AmdWmma::Rdna4), &problem, &tall)
                .expect("RDNA4 runs the tall box");
        let mut estimate = KernelEstimate::from(&grid);
        CubeStagedMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        (problem, blueprint, estimate)
    }

    /// Bytes of the lhs `blueprint`'s cube stages over `k`, at the activation's two bytes a value:
    /// none where its planes read it where it lies.
    fn staged_lhs_bytes(blueprint: &CubeStagedMatmulRoutineBlueprint, k: u64) -> u64 {
        match blueprint.microkernel.stages(MatmulOperand::Lhs) {
            true => blueprint.partitioning.rows() * k * F16.size() as u64,
            false => 0,
        }
    }

    /// A packed rhs staged as it is stored, its planes decoding each fragment as it loads, is
    /// estimated as the units decoding it: its staging states the decode as what they compute
    /// before contracting.
    #[test]
    fn a_packed_rhs_its_planes_decode_is_estimated_as_decoded() {
        let (_, _, estimate) = tall_box_decoding_at_its_fragments();
        let staging = estimate.staging.expect("a staged estimate");
        assert_eq!(staging.fill, MoveFill::Decoded { value_bits: 4 });
    }

    /// In a walk the units fill, every plane along `M` reads a packed rhs it decodes as each
    /// fragment loads at the activation's two bytes a value, though the stage holds its words.
    #[test]
    fn a_packed_rhs_its_planes_decode_is_read_at_the_element_it_decodes_into() {
        let (problem, blueprint, estimate) = tall_box_decoding_at_its_fragments();
        let staging = estimate.staging.expect("a staged estimate");
        let microkernel = &blueprint.microkernel;
        let k = problem.k as u64;
        let lhs = staged_lhs_bytes(&blueprint, k);
        let rhs_decoded = blueprint.partitioning.columns() * k * F16.size() as u64;
        let along_m = microkernel.planes().along_m.get() as u64;
        let along_n = microkernel.planes().along_n.get() as u64;
        assert!(staging.filled_by_units());
        assert_eq!(staging.shared_reads, along_n * lhs + along_m * rhs_decoded);
        assert!(
            staging.shared_writes < lhs + rhs_decoded,
            "the stage holds the words"
        );
    }

    /// A walk an engine fills reads a packed rhs its planes decode as its stages hold it, its
    /// words, whatever they decode: the decoded reads are measured where the units fill alone.
    #[test]
    fn an_engine_filled_walk_reads_a_packed_rhs_as_its_stages_hold_it() {
        let (problem, blueprint, mut estimate) = tall_box_decoding_at_its_fragments();
        let k = problem.k as u64;
        let (rows, columns) = (
            blueprint.partitioning.rows(),
            blueprint.partitioning.columns(),
        );
        let boxes = MatmulOperands {
            lhs: rows * k,
            rhs: columns * k,
            out: rows * columns,
        };
        estimate.staging.as_mut().expect("a staged estimate").engine = CopyEngine::Tma;
        blueprint
            .microkernel
            .count_shared(&work_item_of(&problem), boxes, &mut estimate);
        let staging = estimate.staging.expect("a staged estimate");
        let microkernel = &blueprint.microkernel;
        let lhs = staged_lhs_bytes(&blueprint, k);
        let rhs_words = staging.shared_writes - lhs;
        let along_m = microkernel.planes().along_m.get() as u64;
        let along_n = microkernel.planes().along_n.get() as u64;
        assert_eq!(staging.shared_reads, along_n * lhs + along_m * rhs_words);
    }

    /// The TMA engine stores a box wherever a descriptor addresses the output, each cube writing
    /// its own box once, and its routine refuses the problem everywhere else, under the decline
    /// that names why. A box the engine stores is drained whole into shared memory and clipped by
    /// the descriptor, so its fragments never bounce at the output's edge.
    #[test]
    fn a_tma_store_is_taken_where_nothing_refuses_it() {
        let stored =
            |settings: CubeStagedMatmulRoutineSettings| CubeStagedTmaStoredMatmulRoutineSettings {
                microkernel: settings.microkernel,
                filling_planes: 0,
                cube_order: settings.cube_order,
            };
        let settings = stored(default_with(|microkernel| {
            microkernel.pipelining = Pipelining::DOUBLE
        }));
        let prepared =
            |hw: Hardware,
             problem: &MatmulRoutineProblem,
             settings: &CubeStagedTmaStoredMatmulRoutineSettings| {
                CubeStagedTmaStoredMatmulRoutine::prepare(&hw, problem, settings)
            };
        let aligned = col_rhs_of(256, 512, 64);
        let (blueprint, _) = prepared(
            devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
            &aligned,
            &settings,
        )
        .unwrap();
        assert_eq!(blueprint.microkernel.store(), CubeStagedStore::Tma);
        assert_eq!(blueprint.widths.out, 1);

        let overhanging = col_rhs_of(33, 512, 64);
        let (blueprint, _) = prepared(
            devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
            &overhanging,
            &settings,
        )
        .unwrap();
        assert_eq!(blueprint.microkernel.store(), CubeStagedStore::Tma);
        assert_eq!(blueprint.microkernel.scratch(), Scratch::None);

        // Rows of 60 halves are 120 bytes, not whole 16-byte lines.
        let misaligned = col_rhs_of(256, 60, 64);
        let batched = MatmulRoutineProblem {
            batches: vec![2],
            ..aligned.clone()
        };
        for (hw, problem, decline) in [
            (
                devices::offering_mma(devices::bare_strix_halo(), [MmaConfig { n: 8, ..SHAPE }]),
                &aligned,
                CubeStagedTmaStoreDecline::NoBulkTensorCopy,
            ),
            (
                devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
                &misaligned,
                CubeStagedTmaStoreDecline::Misaligned,
            ),
            (
                devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
                &batched,
                CubeStagedTmaStoreDecline::Batched,
            ),
        ] {
            assert_eq!(
                prepared(hw, problem, &settings).err(),
                Some(decline.into()),
                "{problem:?}"
            );
        }
        let split = prepared(
            devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
            &aligned,
            &stored(CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K),
        );
        assert_eq!(split.err(), Some(CubeStagedBoxDecline::SplitAlongK.into()));
    }

    /// A box a destination takes out of shared memory is checked as a box that drains whole and
    /// never as one a descriptor stores: an output whose rows no descriptor addresses prepares,
    /// where the TMA store refuses it, and planes splitting `K` still decline.
    #[test]
    fn prepare_for_region_skips_the_descriptor_checks() {
        let hw = devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]);
        let region_settings =
            |settings: CubeStagedMatmulRoutineSettings| CubeStagedRegionMatmulRoutineSettings {
                microkernel: settings.microkernel,
                filling_planes: 0,
                cube_order: settings.cube_order,
            };
        let stored =
            |settings: CubeStagedMatmulRoutineSettings| CubeStagedTmaStoredMatmulRoutineSettings {
                microkernel: settings.microkernel,
                filling_planes: 0,
                cube_order: settings.cube_order,
            };
        let base_settings = default_with(|microkernel| microkernel.pipelining = Pipelining::DOUBLE);
        let settings = stored(base_settings);
        let region_setting = region_settings(base_settings);
        let region_of = |product: MatmulRoutineProblem| CubeStagedRegionProblem {
            product,
            spec: MatmulRegionSpec::default(),
        };
        // Rows of 60 halves are 120 bytes, which no descriptor addresses.
        let misaligned = col_rhs_of(256, 60, 64);
        assert_eq!(
            CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &misaligned, &settings).err(),
            Some(CubeStagedTmaStoreDecline::Misaligned.into())
        );
        let (blueprint, _) =
            CubeStagedRegionMatmulRoutine::prepare(&hw, &region_of(misaligned), &region_setting)
                .expect("a box a destination takes is not stored by a descriptor");
        assert_eq!(blueprint.microkernel.store(), CubeStagedStore::Tma);

        let split = CubeStagedRegionMatmulRoutine::prepare(
            &hw,
            &region_of(col_rhs_of(256, 512, 64)),
            &region_settings(CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K),
        );
        assert_eq!(split.err(), Some(CubeStagedBoxDecline::SplitAlongK.into()));
    }

    /// On a device with no bulk tensor copy the region path declines settings that set aside TMA
    /// filling planes as unsupported, never broken.
    #[test]
    fn prepare_for_region_without_bulk_tensor_copy_declines_filling_planes() {
        let hw = devices::offering_mma(devices::bare_strix_halo(), [MmaConfig { n: 8, ..SHAPE }]);
        let problem = CubeStagedRegionProblem {
            product: col_rhs_of(256, 512, 64),
            spec: MatmulRegionSpec::default(),
        };
        let tma_only = CubeStagedRegionMatmulRoutineSettings {
            microkernel: default_with(|_| {}).microkernel,
            filling_planes: 1,
            cube_order: CubeOrder::default(),
        };
        let decline = CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, &tma_only)
            .expect_err("filling planes require a bulk tensor copy");
        assert!(!decline.is_broken(), "{decline:?}");
    }

    /// On a device with no bulk tensor copy the region path fills stages via `CubeStagedFill::on`
    /// and stores through `CubeStagedStore::Tma` when `filling_planes == 0`.
    #[test]
    fn prepare_for_region_without_bulk_tensor_copy_uses_unit_fill() {
        let hw = devices::offering_mma(devices::bare_strix_halo(), [MmaConfig { n: 8, ..SHAPE }]);
        let problem = CubeStagedRegionProblem {
            product: col_rhs_of(256, 512, 64),
            spec: MatmulRegionSpec::default(),
        };
        let unit = CubeStagedRegionMatmulRoutineSettings {
            microkernel: default_with(|_| {}).microkernel,
            filling_planes: 0,
            cube_order: CubeOrder::default(),
        };
        let (blueprint, _) = CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, &unit)
            .expect("unit-filled region path prepares without bulk tensor copy");
        assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::Units);
        assert_eq!(blueprint.microkernel.store(), CubeStagedStore::Tma);
    }

    #[test]
    fn region_packed_settings_gate_on_matrix_instructions() {
        assert!(CubeStagedRegionMatmulRoutine::packed_settings(&devices::bare_h100()).is_empty());
        let no_mma = devices::without_matrix_instructions(devices::m2_pro());
        assert!(!no_mma.offers_matrix_instruction());
        assert!(CubeStagedRegionMatmulRoutine::packed_settings(&no_mma).is_empty());
        assert!(
            !CubeStagedRegionMatmulRoutine::packed_settings(&offering(devices::h100())).is_empty()
        );
        assert!(!CubeStagedRegionMatmulRoutine::packed_settings(&devices::rdna4()).is_empty());
    }

    #[test]
    fn cube_staged_block_scaled_lists_box_m_32_and_narrow_16x16() {
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        use cubek_std::matmul_dimensions::{MI, NI};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let packing = |scheme: cubecl::quant::scheme::QuantScheme, dimensions| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .expect("NVFP4 is one block along k"),
            scheme,
        };
        let make_problem = |m: usize, n: usize, k: usize| MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                ..MatmulOperands::all(None)
            },
            ..MatmulRoutineProblem::packed(
                m,
                n,
                k,
                F16,
                MatmulOperands {
                    lhs: Some(packing(nvfp4_row_scheme(), [M, K])),
                    rhs: Some(packing(tile_order::nvfp4_scheme(), [K, N])),
                    out: None,
                },
            )
        };

        let tma_settings = CubeStagedMatmulRoutine::block_scaled_settings(&hw);
        for (m, n) in [(17, 48), (29, 5120), (32, 5120)] {
            let problem = make_problem(m, n, 4096);
            let tma_boxes: Vec<(usize, usize)> = tma_settings
                .iter()
                .filter_map(|settings| {
                    let (blueprint, _) =
                        CubeStagedMatmulRoutine::prepare(&hw, &problem, settings).ok()?;
                    if blueprint.microkernel.fill().engine != CopyEngine::Tma {
                        return None;
                    }
                    let cube = blueprint.partitioning.cube_space().space;
                    Some((cube.extent(MI), cube.extent(NI)))
                })
                .collect();
            for expected in [(16, 16), (32, 32), (32, 64), (32, 128)] {
                assert!(
                    tma_boxes.contains(&expected),
                    "expected {expected:?} TMA box at {m}x{n}: {tma_boxes:?}"
                );
            }
        }

        let mut copy_only = hw.clone();
        std::sync::Arc::make_mut(&mut copy_only.properties)
            .features
            .tma
            .clear();
        assert!(!copy_only.bulk_tensor_copy() && copy_only.unit_async_copy());
        let problem = make_problem(29, 5120, 4096);
        let copy_boxes: Vec<(usize, usize)> =
            CubeStagedMatmulRoutine::block_scaled_settings(&copy_only)
                .iter()
                .filter_map(|settings| {
                    let (blueprint, _) =
                        CubeStagedMatmulRoutine::prepare(&copy_only, &problem, settings).ok()?;
                    assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::AsyncCopy);
                    let cube = blueprint.partitioning.cube_space().space;
                    Some((cube.extent(MI), cube.extent(NI)))
                })
                .collect();
        for expected in [(32, 32), (32, 64)] {
            assert!(
                copy_boxes.contains(&expected),
                "expected {expected:?} AsyncCopy box: {copy_boxes:?}"
            );
        }

        let lacking = devices::lacking_every_feature(hw);
        assert!(CubeStagedMatmulRoutine::block_scaled_settings(&lacking).is_empty());
    }

    #[test]
    fn region_block_scaled_settings_prepare_tma_and_non_tma_decode_boxes() {
        use cubek_std::matmul_dimensions::{MI, NI};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        for m in [7, 29, 32] {
            let problem = CubeStagedRegionProblem {
                product: paired_w4a4(&hw, m, 2 * 4 * 8 * 3, 5120, true),
                spec: MatmulRegionSpec::default(),
            };
            let tma_boxes: Vec<(usize, usize)> =
                CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw)
                    .iter()
                    .filter_map(|settings| {
                        let (blueprint, _) =
                            CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, settings).ok()?;
                        assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::Tma);
                        let cube = blueprint.partitioning.cube_space();
                        Some((cube.extent(MI), cube.extent(NI) * cube.roles()))
                    })
                    .collect();
            for expected in [(16, 32), (16, 64), (16, 128), (32, 64), (32, 128)] {
                assert!(
                    tma_boxes.contains(&expected),
                    "expected {expected:?} TMA region box at m={m}: {tma_boxes:?}"
                );
            }
        }

        let mut copy_only = hw.clone();
        std::sync::Arc::make_mut(&mut copy_only.properties)
            .features
            .tma
            .clear();
        let problem = CubeStagedRegionProblem {
            product: paired_w4a4(&copy_only, 29, 2 * 4 * 8 * 3, 5120, true),
            spec: MatmulRegionSpec::default(),
        };
        let copy_boxes: Vec<(usize, usize)> =
            CubeStagedRegionMatmulRoutine::block_scaled_settings(&copy_only)
                .iter()
                .filter_map(|settings| {
                    let (blueprint, _) =
                        CubeStagedRegionMatmulRoutine::prepare(&copy_only, &problem, settings)
                            .ok()?;
                    assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::AsyncCopy);
                    let cube = blueprint.partitioning.cube_space();
                    Some((cube.extent(MI), cube.extent(NI) * cube.roles()))
                })
                .collect();
        for expected in [(16, 32), (16, 64), (16, 128), (32, 64), (32, 128)] {
            assert!(
                copy_boxes.contains(&expected),
                "expected {expected:?} non-TMA AsyncCopy region box: {copy_boxes:?}"
            );
        }
    }

    #[test]
    fn region_prepare_falls_back_from_tma_for_float_times_packed_paired() {
        use cubek_std::layout::ColumnRoles;
        use cubek_std::matmul_dimensions::{MI, NI};

        let hw = devices::offering_mma(
            offering(devices::rtx_pro_6000()),
            [MmaConfig { n: 8, ..SHAPE }],
        );
        assert!(hw.bulk_tensor_copy() && hw.unit_async_copy());
        let scheme = tile_order::nvfp4_scheme();
        let words = hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32));
        let make_problem = |m: usize, order: Option<TileOrder>, outer: OuterScaleSpread| {
            let mut operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 operand");
            let stored = order.map(|order| {
                operand = operand
                    .in_tile_order(order, N, words)
                    .expect("tile order operand");
                let (columns, rows) = order.tile();
                MatmulStoredTile { rows, columns }
            });
            let mut product = MatmulRoutineProblem {
                stored_tiles: MatmulOperands {
                    lhs: None,
                    rhs: stored,
                    out: None,
                },
                ..MatmulRoutineProblem::packed(
                    m,
                    256,
                    512,
                    F16,
                    MatmulOperands {
                        lhs: None,
                        rhs: Some(Packing { operand, scheme }),
                        out: None,
                    },
                )
            }
            .in_roles(ColumnRoles::Pairs);
            product.inputs.rhs.outer_spread = outer;
            CubeStagedRegionProblem {
                product,
                spec: MatmulRegionSpec::default(),
            }
        };

        let paired = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("128 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        let listed = CubeStagedRegionMatmulRoutine::packed_settings(&hw);
        for (steps, planes) in [
            ((1, 2), (1, 4)),
            ((1, 4), (1, 4)),
            ((2, 2), (1, 4)),
            ((2, 4), (1, 4)),
        ] {
            let expected = CubeStagedRegionMatmulRoutineSettings {
                microkernel: CubeStagedMatmulMicrokernelSettings::in_steps(
                    steps,
                    planes,
                    Pipelining::DOUBLE,
                )
                .stage_steps(2),
                filling_planes: 0,
                cube_order: CubeOrder::RowMajor,
            };
            assert!(listed.contains(&expected), "missing decode box {expected}");
        }

        for m in [7, 29] {
            let problem = make_problem(m, Some(paired), OuterScaleSpread::Whole);
            let (first_bp, _) = CubeStagedRegionMatmulRoutine::prepare_first_served(&hw, &problem)
                .expect("TMA device serves Float x Packed paired region via fallback");
            assert_eq!(first_bp.microkernel.store(), CubeStagedStore::Tma);

            let fallback_boxes: Vec<(usize, usize)> = listed
                .iter()
                .filter_map(|settings| {
                    let (bp, _) =
                        CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, settings).ok()?;
                    bp.microkernel.decoded()?;
                    assert_eq!(bp.microkernel.fill().engine, CopyEngine::AsyncCopy);
                    let cube = bp.partitioning.cube_space();
                    Some((cube.extent(MI), cube.extent(NI) * cube.roles()))
                })
                .collect();
            for expected in [(16, 64), (16, 128), (32, 64), (32, 128)] {
                assert!(
                    fallback_boxes.contains(&expected),
                    "expected {expected:?} Float x Packed decode box at m={m}: {fallback_boxes:?}"
                );
            }
        }

        let decode_setting = CubeStagedRegionMatmulRoutineSettings {
            microkernel: CubeStagedMatmulMicrokernelSettings::in_steps(
                (1, 2),
                (1, 4),
                Pipelining::DOUBLE,
            )
            .stage_steps(2),
            filling_planes: 0,
            cube_order: CubeOrder::RowMajor,
        };
        let untiled = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
            .expect("32 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(7, Some(untiled), OuterScaleSpread::Whole),
                &decode_setting,
            )
            .err(),
            Some(CubeStagedRegionMatmulRoutine::SCALES_NOT_IN_TILES)
        );
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(7, None, OuterScaleSpread::Whole),
                &decode_setting,
            )
            .err(),
            Some(CubeStagedTmaDecline::RolesApart.into())
        );
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(7, Some(paired), OuterScaleSpread::PerRow),
                &decode_setting,
            )
            .err(),
            Some(CubeStagedRegionMatmulRoutine::OUTER_SCALES_BY_COLUMN)
        );
    }

    #[test]
    fn region_float_settings_prepare_compact_decode_boxes_on_tma_and_non_tma() {
        let tma_mma_hw = devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]);
        let tma_cmma_hw =
            devices::offering_mma(offering(devices::h100()), [MmaConfig { n: 8, ..SHAPE }]);
        let non_tma_hw = devices::rdna4();
        for (hw, expected_engine, expected_boxes) in [
            (
                &tma_mma_hw,
                CopyEngine::Tma,
                vec![(16, 32), (16, 64), (16, 128), (32, 32), (32, 64), (32, 128)],
            ),
            (
                &tma_cmma_hw,
                CopyEngine::Tma,
                vec![(16, 64), (16, 128), (32, 64), (32, 128)],
            ),
            (
                &non_tma_hw,
                CopyEngine::Units,
                vec![(16, 64), (16, 128), (32, 64), (32, 128)],
            ),
        ] {
            for m in [7, 29] {
                let problem = CubeStagedRegionProblem {
                    product: col_rhs_of(m, 256, 512),
                    spec: MatmulRegionSpec::default(),
                };
                let boxes: Vec<(usize, usize)> = CubeStagedRegionMatmulRoutine::settings(hw)
                    .iter()
                    .filter_map(|settings| {
                        let (bp, _) =
                            CubeStagedRegionMatmulRoutine::prepare(hw, &problem, settings).ok()?;
                        assert_eq!(bp.microkernel.fill().engine, expected_engine);
                        let cube = bp.partitioning.cube_space().space;
                        Some((cube.extent(M), cube.extent(N)))
                    })
                    .collect();
                for expected in &expected_boxes {
                    assert!(
                        boxes.contains(expected),
                        "expected {expected:?} float region decode box at m={m}: {boxes:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn region_all_settings_contains_no_duplicates() {
        for hw in [
            devices::offering_nvfp4(devices::offering_mma(
                offering(devices::rtx_pro_6000()),
                [MmaConfig { n: 8, ..SHAPE }],
            )),
            offering(devices::h100()),
            devices::rdna4(),
            offering(devices::bare_strix_halo()),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            let listed = CubeStagedRegionMatmulRoutine::all_settings(&hw);
            let unique: std::collections::HashSet<_> = listed.iter().collect();
            assert_eq!(
                unique.len(),
                listed.len(),
                "CubeStagedRegionMatmulRoutine::all_settings contains duplicates"
            );
        }
    }

    #[test]
    fn region_block_scaled_settings_require_unit_async_copy_without_tma() {
        let hw = devices::rdna4();
        assert!(!hw.unit_async_copy());
        assert!(CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw).is_empty());
    }

    #[test]
    fn region_non_tma_paired_declines_untiled_scales_roles_apart_and_column_outer_scales() {
        use cubek_std::layout::ColumnRoles;

        let hw = devices::rdna4();
        let settings = CubeStagedRegionMatmulRoutine::packed_settings(&hw)[0];
        let scheme = tile_order::nvfp4_scheme();
        let words = hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32));
        let make_problem = |order: Option<TileOrder>, outer: OuterScaleSpread| {
            let mut operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 operand");
            let stored = order.map(|order| {
                operand = operand
                    .in_tile_order(order, N, words)
                    .expect("tile order operand");
                let (columns, rows) = order.tile();
                MatmulStoredTile { rows, columns }
            });
            let mut product = MatmulRoutineProblem {
                stored_tiles: MatmulOperands {
                    lhs: None,
                    rhs: stored,
                    out: None,
                },
                ..MatmulRoutineProblem::packed(
                    64,
                    128,
                    256,
                    F16,
                    MatmulOperands {
                        lhs: None,
                        rhs: Some(Packing { operand, scheme }),
                        out: None,
                    },
                )
            }
            .in_roles(ColumnRoles::Pairs);
            product.inputs.rhs.outer_spread = outer;
            CubeStagedRegionProblem {
                product,
                spec: MatmulRegionSpec::default(),
            }
        };

        let untiled = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
            .expect("32 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(Some(untiled), OuterScaleSpread::Whole),
                &settings,
            )
            .err(),
            Some(CubeStagedRegionMatmulRoutine::SCALES_NOT_IN_TILES)
        );

        let single = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8)).expect("128 x 8 tile");
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(Some(single), OuterScaleSpread::Whole),
                &settings,
            )
            .err(),
            Some(CubeStagedTmaDecline::RolesApart.into())
        );

        let paired = single.in_roles(ColumnRoles::Pairs);
        assert_eq!(
            CubeStagedRegionMatmulRoutine::prepare(
                &hw,
                &make_problem(Some(paired), OuterScaleSpread::PerRow),
                &settings,
            )
            .err(),
            Some(CubeStagedRegionMatmulRoutine::OUTER_SCALES_BY_COLUMN)
        );
    }

    /// A weight whose roles lie in pairs, its strips of every role side by side, lands both roles
    /// of a box's columns in one box where the weight is stored in tiles; stored in rows, its
    /// roles lie apart, a gate then an up, and no setting lands them.
    #[test]
    fn a_region_apart_from_whole_strips_is_unsupported() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let laid = |tiled: bool| CubeStagedRegionProblem {
            product: paired_w4a4(&hw, 512, 2 * 4 * 8 * 3, 5120, tiled),
            spec: MatmulRegionSpec::default(),
        };
        let settings = CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw);
        assert!(!settings.is_empty());
        let in_tiles: Vec<_> = settings
            .iter()
            .map(|settings| CubeStagedRegionMatmulRoutine::prepare(&hw, &laid(true), settings))
            .collect();
        assert!(
            in_tiles.iter().any(Result::is_ok),
            "no setting lands a weight in pairs stored in tiles: {in_tiles:?}"
        );
        for settings in &settings {
            assert_eq!(
                CubeStagedRegionMatmulRoutine::prepare(&hw, &laid(false), settings).err(),
                Some(CubeStagedTmaDecline::RolesApart.into()),
                "{settings}"
            );
        }
    }

    /// Planes along the columns that are not a whole number of the roles would put both roles in
    /// one plane: a region of a weight in pairs over planes laid `(2, 1)` or `(1, 1)` is
    /// Unsupported, naming it, before any plane is counted in the roles.
    #[test]
    fn a_region_over_planes_holding_both_roles_is_unsupported() {
        use cubek_microkernel::matmul::cube::{CubeStagedBoxDecline, MatmulPlaneLayout};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let problem = CubeStagedRegionProblem {
            product: paired_w4a4(&hw, 512, 2 * 4 * 8 * 3, 5120, true),
            spec: MatmulRegionSpec::default(),
        };
        let settings = CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw);
        let settings = settings.first().expect("a block-scaled setting");
        for (along_m, along_n) in [(2, 1), (1, 1)] {
            let mut settings = *settings;
            settings.microkernel.planes = MatmulPlaneLayout::new(along_m, along_n);
            let decline = CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect_err("one plane would hold both roles");
            assert_eq!(
                decline,
                CubeStagedBoxDecline::RolesInOnePlane.into(),
                "({along_m}, {along_n})"
            );
        }
    }

    /// The plain product over a weight laid in pairs reads one role's columns a stage, a box
    /// landing them from inside the role they lie in: some setting lands a role of 512 columns,
    /// each cube's columns dividing it, and a role of 24, whose columns most cubes' straddle, is
    /// landed only by a cube whose columns divide it and refused by every other rather than
    /// misread.
    #[test]
    fn a_plain_product_over_a_weight_in_pairs_lands_inside_one_role() {
        use cubek_std::layout::ColumnRoles;
        use cubek_std::matmul_dimensions::N;

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let plain = |role: usize| MatmulRoutineProblem {
            n: 2 * role,
            roles: ColumnRoles::Single,
            ..paired_w4a4(&hw, 512, 2 * role, 5120, true)
        };
        let settings = CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(&hw);
        assert!(!settings.is_empty());
        let prepared = |role: usize| -> Vec<_> {
            settings
                .iter()
                .map(|settings| {
                    CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &plain(role), settings)
                })
                .collect()
        };
        let whole = prepared(512);
        assert!(
            whole.iter().any(Result::is_ok),
            "no setting lands a role of 512 columns: {whole:?}"
        );
        let straddled = prepared(24);
        for (settings, prepared) in settings.iter().zip(&straddled) {
            match prepared {
                Ok((blueprint, _)) => assert!(
                    24usize.is_multiple_of(blueprint.partitioning.cube_space().extent(N)),
                    "{settings} lands a stage straddling two roles"
                ),
                Err(decline) => assert!(!decline.is_broken(), "{settings}: {decline:?}"),
            }
        }
        assert!(
            straddled.iter().any(|prepared| prepared.as_ref().err()
                == Some(&CubeStagedTmaDecline::RolesApart.into())),
            "no setting refuses a stage straddling two roles: {straddled:?}"
        );
    }

    /// A W4A4 product of `rows` against an NVFP4 weight of `columns` in pairs over `k`, both
    /// inputs in tile order, `128 x 8` tiles, the weight stated stored in them where `tiled`.
    fn paired_w4a4(
        hw: &Hardware,
        rows: usize,
        columns: usize,
        k: usize,
        tiled: bool,
    ) -> MatmulRoutineProblem {
        use cubek_std::layout::ColumnRoles;
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;

        let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        let packing = |scheme: cubecl::quant::scheme::QuantScheme,
                       dimensions: [cubecl::tile::Dimension; 2],
                       order: TileOrder,
                       across| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .and_then(|operand| {
                    operand.in_tile_order(
                        order,
                        across,
                        hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32)),
                    )
                })
                .expect("NVFP4 reads in tile order"),
            scheme,
        };
        let tile = Some(MatmulStoredTile {
            rows: 8,
            columns: 128,
        });
        MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: tile,
                rhs: tile.filter(|_| tiled),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                rows,
                columns,
                k,
                ElemType::Float(FloatKind::F16),
                MatmulOperands {
                    lhs: Some(packing(nvfp4_scheme(), [M, K], order, M)),
                    rhs: Some(packing(
                        tile_order::nvfp4_scheme(),
                        [K, N],
                        order.in_roles(ColumnRoles::Pairs),
                        N,
                    )),
                    out: None,
                },
            )
        }
        .in_roles(ColumnRoles::Pairs)
    }

    /// A dense `[k, 1]` rhs, a projection to one output, steps from each one-element row to the
    /// next by one element, and its `[m, 1]` output likewise. A tensor map's strides must be
    /// whole 16-byte lines, so the TMA engine never fills or stores such an operand, whatever the
    /// alignment that leaves its one-element dim out says: a TMA fill is refused, and the cube
    /// staged routine fills it by another engine where it prepares.
    #[test]
    fn rows_one_element_wide_are_never_moved_by_tma() {
        let k = 2048;
        let settings = default_with(|microkernel| microkernel.pipelining = Pipelining::DOUBLE);
        let stored = CubeStagedTmaStoredMatmulRoutineSettings {
            microkernel: settings.microkernel,
            filling_planes: 0,
            cube_order: settings.cube_order,
        };
        // As stated, and as the key reads a dense `[k, 1]` rhs, both strides one: a col one.
        let laid = [MatmulLayout::Row, MatmulLayout::Col];
        for (m, rhs_layout) in [1, 256]
            .into_iter()
            .flat_map(|m| laid.map(|layout| (m, layout)))
        {
            let dense = MatmulRoutineProblem::dense(m, 1, k, F16);
            let dense = MatmulRoutineProblem {
                layouts: dense.layouts.with(MatmulOperand::Rhs, rhs_layout),
                ..dense
            };
            let alignments = MatmulOperands {
                rhs: ElemAlignment::new(&[k, 1], &[1, 1]),
                out: ElemAlignment::new(&[m, 1], &[1, 1]),
                ..dense.elem_alignments
            };
            let problem = MatmulRoutineProblem {
                elem_alignments: alignments,
                buffer_alignments: alignments,
                ..dense
            };
            let hw = devices::h100();
            let by_tma = prepare_filled(
                &hw,
                &problem,
                &settings.microkernel,
                settings.cube_order,
                CubeStagedFill::BY_TMA,
            );
            assert!(by_tma.is_err(), "m = {m}, rhs {rhs_layout:?}");
            let engine = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                .map(|(blueprint, _)| blueprint.microkernel.fill().engine);
            assert_ne!(engine, Ok(CopyEngine::Tma), "m = {m}, rhs {rhs_layout:?}");
            assert!(
                CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &problem, &stored).is_err(),
                "m = {m}, rhs {rhs_layout:?}"
            );
        }
    }

    /// The TMA engine fills a stage where nothing refuses it, and both operands are read one
    /// element wide there. A TMA fill is refused everywhere else, under the decline that names
    /// why, where the routine at the same numbers prepares on another engine.
    #[test]
    fn a_tma_fill_is_delivered_where_nothing_refuses_it() {
        let hw = devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]);
        let settings = default_with(|microkernel| microkernel.pipelining = Pipelining::DOUBLE);
        let aligned = col_rhs_of(256, 512, 64);
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &aligned, &settings)
            .expect("the routine runs here");
        assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::Tma);
        assert_eq!((blueprint.widths.lhs, blueprint.widths.rhs), (1, 1));
        let by_tma = |hw: &Hardware, problem: &MatmulRoutineProblem| {
            prepare_filled(
                hw,
                problem,
                &settings.microkernel,
                settings.cube_order,
                CubeStagedFill::BY_TMA,
            )
            .err()
        };
        let engine = |hw: &Hardware, problem: &MatmulRoutineProblem| {
            CubeStagedMatmulRoutine::prepare(hw, problem, &settings)
                .map(|(blueprint, _)| blueprint.microkernel.fill().engine)
        };
        // A device with no bulk tensor copy refuses the engine, and its units fill the stages.
        let no_engine =
            devices::offering_mma(devices::bare_strix_halo(), [MmaConfig { n: 8, ..SHAPE }]);
        assert_eq!(
            by_tma(&no_engine, &aligned),
            Some(Decline::DeliveryNotOnDevice(CopyEngine::Tma))
        );
        assert_eq!(engine(&no_engine, &aligned), Ok(CopyEngine::Units));
        let batched = MatmulRoutineProblem {
            batches: vec![2],
            ..aligned.clone()
        };
        let unaligned = col_rhs_of(256, 512, 60);
        let sliced = MatmulRoutineProblem {
            start_bytes: MatmulOperands {
                lhs: 8,
                rhs: 0,
                out: 0,
            },
            ..aligned.clone()
        };
        // An rhs stored in tiles no partitioning describes, read one element at a time: no
        // descriptor box addresses a tile, whatever its piece.
        let stored = MatmulRoutineProblem {
            elem_alignments: MatmulOperands {
                rhs: ElemAlignment::stored_piece(1),
                ..aligned.elem_alignments
            },
            buffer_alignments: MatmulOperands {
                rhs: ElemAlignment::stored_piece(1),
                ..aligned.buffer_alignments
            },
            ..aligned.clone()
        };
        // A fragment reads a row rhs's stage in blocks of its tile along `n`, which split the
        // rows a box lands whole.
        let row_rhs = MatmulRoutineProblem::dense(256, 512, 64, F16);
        for (problem, why) in [
            (&batched, CubeStagedTmaDecline::Batched),
            (
                &unaligned,
                CubeStagedTmaDecline::Misaligned(MatmulOperand::Lhs),
            ),
            (
                &sliced,
                CubeStagedTmaDecline::UnalignedStart(MatmulOperand::Lhs),
            ),
            (
                &stored,
                CubeStagedTmaDecline::StoredInTiles(MatmulOperand::Rhs),
            ),
            (&row_rhs, CubeStagedTmaDecline::Unlanded(MatmulOperand::Rhs)),
        ] {
            assert_eq!(by_tma(&hw, problem), Some(why.into()), "{problem:?}");
            let filled = engine(&hw, problem);
            assert!(
                matches!(filled, Ok(engine) if engine != CopyEngine::Tma),
                "{problem:?}: {filled:?}"
            );
        }
    }

    /// A col rhs bound in its buffer's order stages whole rows of `K` under either matrix
    /// transport, so a box lands both operands' stages: in order for `cmma`, which reads a row off
    /// a pointer and a stride, swizzled as the descriptor swizzles them for the tile DSL's `mma`.
    #[test]
    fn a_col_rhs_stages_land_by_tma_under_a_matrix_instruction() {
        let settings = default_with(|microkernel| microkernel.pipelining = Pipelining::DOUBLE);
        let through_mma = devices::offering_mma(devices::bare_h100(), [SHAPE]);
        for (hw, chunks) in [
            (offering(devices::h100()), RowChunks::InOrder),
            (through_mma, RowChunks::Swizzled),
        ] {
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &col_rhs(), &settings)
                .expect("the routine runs here");
            assert_eq!(blueprint.microkernel.fill().engine, CopyEngine::Tma);
            assert_eq!(
                blueprint.microkernel.plane().statement().orders.rhs,
                BindingOrder::InBufferOrder
            );
            let depth = blueprint.partitioning.stage().extent(K);
            assert!(
                matches!(
                    &blueprint.shared_memory.storage,
                    StageStorage::Tiled { block, chunks: held, .. }
                        if *held == chunks && block.contains(&(K, depth))
                ),
                "{:?}",
                blueprint.shared_memory.storage
            );
        }
    }

    /// An NVFP4 rhs stored in tiles, beside a float lhs, lands by TMA where its stage holds it as
    /// it is stored: the lhs through a descriptor over the matrix its blocks split, the rhs's
    /// words through one over its tiles. Where the problem states no tile it is stored in, the
    /// TMA engine's routine refuses it, and the units' routine copies it.
    #[test]
    fn a_packed_rhs_in_tiles_lands_by_tma_where_its_stage_holds_it_as_stored() {
        // The `16 × 8 × 16` instruction a plane decodes the rhs's fragments into.
        let hw = devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]);
        let scheme = tile_order::nvfp4_scheme();
        let rhs = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let in_rows = MatmulRoutineProblem::packed(
            512,
            1024,
            1024,
            F16,
            MatmulOperands {
                rhs: Some(rhs),
                ..MatmulOperands::all(None)
            },
        );
        let in_tiles = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                ..MatmulOperands::all(None)
            },
            ..in_rows.clone()
        };
        let by_tma = CubeStagedFillerMatmulRoutine::packed_settings(&hw);
        assert!(
            !by_tma.is_empty(),
            "the TMA engine's routine lists no packed setting"
        );
        let delivered = |problem: &MatmulRoutineProblem| {
            by_tma
                .iter()
                .filter(|settings| {
                    CubeStagedFillerMatmulRoutine::prepare(&hw, problem, settings).is_ok()
                })
                .count()
        };
        assert!(
            delivered(&in_tiles) > 0,
            "no stored setting lands a tiled rhs by TMA"
        );
        assert_eq!(delivered(&in_rows), 0, "an rhs in rows landed by TMA");
        assert!(
            by_tma.iter().all(|settings| {
                let by_units = CubeStagedMatmulRoutineSettings::on_grid(settings.microkernel);
                CubeStagedMatmulRoutine::prepare(&hw, &in_rows, &by_units).is_ok()
            }),
            "the units copy an rhs in rows"
        );
    }

    /// A cube's filling planes take no tile: launched beside them, its box, stage, leaf and
    /// overhang are its tiling's placement's, and only the planes it holds grow.
    #[test]
    fn filling_planes_widen_the_cube_and_nothing_else() {
        let by_units = default_with(|microkernel| microkernel.pipelining = Pipelining::DOUBLE);
        let settings = CubeStagedFillerMatmulRoutineSettings {
            microkernel: by_units.microkernel,
            filling_planes: NonZeroUsize::MIN,
            cube_order: by_units.cube_order,
        };
        let problem = col_rhs_of(256, 512, 64);
        let (blueprint, _) = CubeStagedFillerMatmulRoutine::prepare(
            &devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
            &problem,
            &settings,
        )
        .expect("the routine runs here");
        assert_eq!(blueprint.microkernel.fill().filling_planes, 1);
        let placed = MatmulView::new(&problem, CubeStagedMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .partitioning(
                blueprint.microkernel.statement().tiling,
                &[M, N],
                settings.cube_order,
                MatmulView::ONE_CUBE_A_BOX,
            );
        let launched = &blueprint.partitioning;
        assert_eq!(launched.cube_space().space, placed.cube_space().space);
        assert_eq!(launched.stage(), placed.stage());
        assert_eq!(launched.leaf(), placed.leaf());
        assert_eq!(launched.overhangs_output(), placed.overhangs_output());
        assert_eq!(
            launched.as_tile().planes_per_cube(),
            placed.as_tile().planes_per_cube() + 1
        );
    }

    /// Filling planes are set aside where the TMA engine fills two stages in flight and no
    /// fragment bounces: the cube is one plane wider. The routine refuses everywhere else.
    #[test]
    fn filling_planes_are_set_aside_only_beside_a_tma_fill() {
        let set_aside = |pipelining: Pipelining, hw: Hardware, problem: &MatmulRoutineProblem| {
            let by_units = default_with(|microkernel| microkernel.pipelining = pipelining);
            let settings = CubeStagedFillerMatmulRoutineSettings {
                microkernel: by_units.microkernel,
                filling_planes: NonZeroUsize::MIN,
                cube_order: by_units.cube_order,
            };
            CubeStagedFillerMatmulRoutine::prepare(&hw, problem, &settings).map(
                |(blueprint, grid)| {
                    (
                        blueprint.microkernel.fill().filling_planes,
                        grid.planes().count,
                    )
                },
            )
        };
        let covered = col_rhs_of(256, 512, 64);
        let computing = CubeStagedMatmulRoutineSettings::DEFAULT
            .microkernel
            .planes
            .count();
        assert_eq!(
            set_aside(
                Pipelining::DOUBLE,
                devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
                &covered
            ),
            Ok((1, computing + 1))
        );
        assert_eq!(
            set_aside(
                Pipelining::SINGLE,
                devices::offering_mma(devices::bare_h100(), [MmaConfig { n: 8, ..SHAPE }]),
                &covered
            ),
            Err(CubeStagedFillingDecline::OneStage.into())
        );
        assert!(set_aside(Pipelining::DOUBLE, devices::strix_halo(), &covered).is_err());
    }

    /// The units hand a stage to the copy engine where the device has one, one stage in flight or
    /// two; on a device without one, or for lines the engine does not copy whole, they fill it
    /// themselves.
    #[test]
    fn a_stage_is_handed_to_the_copy_engine_only_where_it_can_be() {
        let prepared = |pipelining: Pipelining, hw: Hardware, problem: &MatmulRoutineProblem| {
            let settings = default_with(|microkernel| microkernel.pipelining = pipelining);
            CubeStagedMatmulRoutine::prepare(&offering(hw), problem, &settings)
                .map(|(blueprint, _)| blueprint.microkernel.fill().engine)
        };
        let covered = MatmulRoutineProblem::dense(256, 512, 64, F16);
        for pipelining in [Pipelining::DOUBLE, Pipelining::SINGLE] {
            assert_eq!(
                prepared(pipelining, devices::h100(), &covered),
                Ok(CopyEngine::AsyncCopy),
                "{pipelining:?}"
            );
            assert_eq!(
                prepared(pipelining, devices::strix_halo(), &covered),
                Ok(CopyEngine::Units),
                "{pipelining:?}"
            );
        }
        // `k = 19` binds the lhs one `f16` wide: two bytes, which the copy engine does not copy.
        // The fill is chosen before the widths settle, so it still names the copy engine, and the
        // tile moves such lines by the units.
        assert_eq!(
            prepared(Pipelining::DOUBLE, devices::h100(), &problem()),
            Ok(CopyEngine::AsyncCopy)
        );
    }

    /// A strip keeps the width its setting asks for whatever the cubes along its dimension: the
    /// default's cube box is `128 × 256`, so `512 × 768` is four cubes along `m` and three along
    /// `n`, the strips along `n` one ragged strip.
    #[test]
    fn the_cubes_run_in_the_strips_their_setting_names() {
        let hw = offering(devices::bare_strix_halo());
        let order = |cube_order| {
            let settings = CubeStagedMatmulRoutineSettings {
                cube_order,
                ..CubeStagedMatmulRoutineSettings::DEFAULT
            };
            let problem = MatmulRoutineProblem::dense(512, 768, 64, F16);
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the routine runs here");
            assert_eq!(blueprint.partitioning.cubes(), (4, 3));
            blueprint.partitioning.cube_order()
        };
        let [along_m, along_n] = CUBE_STRIPS;
        assert_eq!(order(CubeOrder::RowMajor), CubeOrder::RowMajor);
        assert_eq!(order(along_m), CubeOrder::SwizzleRow(4));
        assert_eq!(order(along_n), CubeOrder::SwizzleCol(4));
    }
    #[test]
    fn declines_a_cube_past_the_shared_memory() {
        let hw = {
            let mut hw = offering(devices::bare_strix_halo());
            devices::topology(&mut hw).max_shared_memory_size = 1024;
            hw
        };
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        let declined = CubeStagedMatmulRoutine::prepare(&hw, &problem(), &settings);
        assert!(
            matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
            "{declined:?}"
        );
    }

    /// An output its tiles cover exactly stores its fragments through their own intrinsic and
    /// holds no scratch; one its tiles overhang bounces through one.
    #[test]
    fn only_an_overhanging_output_drains_through_a_scratch() {
        let hw = offering(devices::bare_strix_halo());
        let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
        let scratch = |m, n, k| {
            let problem = MatmulRoutineProblem::dense(m, n, k, F16);
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the default prepares here");
            blueprint.microkernel.scratch()
        };
        assert_eq!(scratch(256, 512, 64), Scratch::None);
        assert_eq!(scratch(256, 512, 19), Scratch::None);
        assert_eq!(scratch(37, 29, 19), Scratch::OneTile);
    }

    /// An output not laid in rows bounces through a scratch even where its tiles cover it exactly.
    #[test]
    fn an_output_not_laid_in_rows_drains_through_a_scratch() {
        let hw = offering(devices::bare_strix_halo());
        let mut problem = MatmulRoutineProblem::dense(256, 512, 64, F16);
        problem.layouts.out = MatmulLayout::Col;
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(
            &hw,
            &problem,
            &CubeStagedMatmulRoutineSettings::DEFAULT,
        )
        .expect("the default prepares here");
        assert_eq!(blueprint.microkernel.scratch(), Scratch::OneTile);
    }

    /// A sink has no address for a fragment's store intrinsic, so an output its tiles cover
    /// exactly still bounces through a scratch when it is one.
    #[test]
    fn a_sink_drains_every_fragment_through_a_scratch() {
        let hw = offering(devices::bare_strix_halo());
        let problem = MatmulRoutineProblem {
            destination: MatmulDestination::Sink,
            ..MatmulRoutineProblem::dense(256, 512, 64, F16)
        };
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(
            &hw,
            &problem,
            &CubeStagedMatmulRoutineSettings::DEFAULT,
        )
        .expect("the default prepares here");
        assert!(matches!(
            blueprint.microkernel.plane().instruction(),
            PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. }
        ));
        assert_eq!(blueprint.microkernel.scratch(), Scratch::OneTile);
    }

    /// Every width is the widest the device reads `f16` in, until an access's stretch or the
    /// buffer narrows it: the stages's stage and the fragments' tiles are sixteen deep, and a mask
    /// takes any width dividing the extent it masks, so only a row no wide line divides does
    /// here.
    #[test]
    fn the_widths_are_what_the_accesses_and_the_binding_admit() {
        let hw = offering(devices::bare_strix_halo());
        let widest = hw.vector_ceiling(F16);
        let widths = |m, n, k| {
            let problem = MatmulRoutineProblem::dense(m, n, k, F16);
            let settings = CubeStagedMatmulRoutineSettings::DEFAULT;
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the default prepares here");
            let widths = blueprint.widths;
            (widths.lhs, widths.rhs, widths.out)
        };
        assert_eq!(widths(256, 512, 64), (widest, widest, widest));
        // A `k` the stages overhang masks the lhs, whose contiguous dimension it is, at a width
        // that divides it.
        assert_eq!(widths(256, 512, 24), (widest, widest, widest));
        assert_eq!(widths(256, 512, 20), (4, widest, widest));
        // An `n` the cubes overhang masks the rhs and the output, likewise.
        assert_eq!(widths(256, 520, 64), (widest, widest, widest));
        assert_eq!(widths(256, 516, 64), (widest, 4, 4));
    }

    /// A padded stage holds its cells and one 16-byte chunk after every block row, a line of
    /// `f16` on this device being 16 bytes too: the default's stage, a `128 × 16` lhs and a
    /// `16 × 256` rhs, is 12 KB of cells and 128 + 256 rows of 16-byte blocks, whichever order the
    /// rhs binds in. In order or swizzled, the same stage holds its cells alone. The default's own,
    /// staged for `cmma` here, is the padded one.
    #[test]
    fn a_stage_counts_a_chunk_after_every_block_row_only_when_padded() {
        let hw = offering(devices::bare_strix_halo());
        for problem in [problem(), col_rhs()] {
            let (blueprint, _) = CubeStagedMatmulRoutine::prepare(
                &hw,
                &problem,
                &CubeStagedMatmulRoutineSettings::DEFAULT,
            )
            .expect("the default prepares");
            let StageStorage::Tiled { block, .. } = blueprint.shared_memory.storage.clone() else {
                panic!("a matrix instruction stages in tiles");
            };
            let tiled = |chunks| StageStorage::Tiled {
                block: block.clone(),
                chunks,
                order: StageOrder::AsSource,
            };
            let bytes = |storage: &StageStorage| {
                blueprint.partitioning.stage().bytes(
                    &hw,
                    StagedOperands::Both,
                    &work_item_of(&problem),
                    storage,
                    blueprint.microkernel.plane().statement().orders,
                    blueprint.microkernel.reads(),
                    MatmulOperands::all(None),
                    |fill| blueprint.microkernel.fill().engine_of(fill),
                )
            };
            assert_eq!(bytes(&tiled(RowChunks::Padded)), 12288 + (128 + 256) * 16);
            assert_eq!(bytes(&tiled(RowChunks::InOrder)), 12288);
            assert_eq!(bytes(&tiled(RowChunks::Swizzled)), 12288);
            assert_eq!(
                bytes(&blueprint.shared_memory.storage),
                bytes(&tiled(RowChunks::Padded))
            );
        }
    }

    /// The setting reaches the stage: rows in order resolve to an in-order stage under a matrix
    /// instruction, which holds its cells alone.
    #[test]
    fn rows_in_order_lay_a_matrix_instructions_stage() {
        let in_order = CubeStagedMatmulRoutineSettings {
            microkernel: CubeStagedMatmulMicrokernelSettings {
                stage_layout: StageLayout::Blocks,
                ..CubeStagedMatmulRoutineSettings::DEFAULT.microkernel
            },
            ..CubeStagedMatmulRoutineSettings::DEFAULT
        };
        let prepared = |hw: &Hardware, problem: &MatmulRoutineProblem, settings| {
            CubeStagedMatmulRoutine::prepare(hw, problem, settings)
                .expect("the default's box prepares")
                .0
        };
        let hw = offering(devices::bare_strix_halo());
        let blueprint = prepared(&hw, &problem(), &in_order);
        assert!(matches!(
            blueprint.shared_memory.storage,
            StageStorage::Tiled {
                chunks: RowChunks::InOrder,
                ..
            }
        ));
        let bytes = blueprint.partitioning.stage().bytes(
            &hw,
            StagedOperands::Both,
            &work_item_of(&problem()),
            &blueprint.shared_memory.storage,
            blueprint.microkernel.plane().statement().orders,
            blueprint.microkernel.reads(),
            MatmulOperands::all(None),
            |fill| blueprint.microkernel.fill().engine_of(fill),
        );
        assert_eq!(bytes, 12288);
    }

    /// A swizzled stage is one `cmma` cannot read, which takes its tiles off a pointer and a
    /// stride: the tile pads its rows instead, the other arrangement that keeps them on distinct
    /// banks, so the setting prepares and lays the default's stage rather than declining.
    #[test]
    fn a_swizzled_stage_is_padded_under_cmma() {
        let swizzled = CubeStagedMatmulRoutineSettings {
            microkernel: CubeStagedMatmulMicrokernelSettings {
                stage_layout: StageLayout::SwizzledBlocks,
                ..CubeStagedMatmulRoutineSettings::DEFAULT.microkernel
            },
            ..CubeStagedMatmulRoutineSettings::DEFAULT
        };
        let hw = offering(devices::bare_strix_halo());
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem(), &swizzled)
            .expect("a swizzled stage prepares under cmma");
        assert!(matches!(
            blueprint.microkernel.plane().instruction(),
            PlaneFragmentInstruction::Cmma { .. }
        ));
        assert!(matches!(
            blueprint.shared_memory.storage,
            StageStorage::Tiled {
                chunks: RowChunks::Padded,
                ..
            }
        ));
    }

    /// The planes meet in slots of shared memory they each replace, so a device that cannot add
    /// an `f32` there still prepares them.
    #[test]
    fn a_split_along_k_prepares_without_an_atomic_add_in_shared_memory() {
        let mut hw = offering(devices::bare_strix_halo());
        devices::features(&mut hw).types.shared_atomic.clear();
        let settings = CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K;
        assert!(CubeStagedMatmulRoutine::prepare(&hw, &problem(), &settings).is_ok());
    }

    /// A fragment cannot add into the accumulator through its own store, so a setting asking for
    /// no scratch runs with one fragment's window.
    #[test]
    fn a_fragment_always_bounces_into_the_accumulator() {
        let hw = offering(devices::bare_strix_halo());
        let settings = split_with(|microkernel| microkernel.scratch = Scratch::None);
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem(), &settings)
            .expect("the routine runs here");
        assert_eq!(blueprint.microkernel.scratch(), Scratch::OneTile);
    }
    /// The widths of the lhs, rhs and output `settings` bind for a dense `f16` product of `m`,
    /// `n` and `k` on `hw`.
    fn widths(
        hw: &Hardware,
        settings: CubeStagedMatmulRoutineSettings,
        (m, n, k): (usize, usize, usize),
    ) -> (usize, usize, usize) {
        let problem = MatmulRoutineProblem::dense(m, n, k, F16);
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(hw, &problem, &settings)
            .expect("the settings prepare here");
        let widths = blueprint.widths;
        (widths.lhs, widths.rhs, widths.out)
    }

    /// The output is copied out of the planes' slots as wide as an unsplit box writes it.
    #[test]
    fn a_split_along_k_writes_its_output_as_wide_as_an_unsplit_box() {
        let hw = offering(devices::bare_strix_halo());
        let shape = (256, 512, 64);
        let split = CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K;
        let unsplit = CubeStagedMatmulRoutineSettings::DEFAULT;
        assert_eq!(widths(&hw, split, shape).2, widths(&hw, unsplit, shape).2);
    }

    /// Planes split along `K` read their stages as wide as the device reads `f16`, even where a
    /// `k` the stages overhang masks the lhs, whose contiguous dimension it is.
    #[test]
    fn a_split_along_k_reads_its_inputs_as_wide_as_the_device_reads_f16() {
        let hw = offering(devices::bare_strix_halo());
        let widest = hw.vector_ceiling(F16);
        let split = CubeStagedMatmulRoutineSettings::SPLIT_ALONG_K;
        let (lhs, rhs, _) = widths(&hw, split, (256, 512, 64));
        assert_eq!((lhs, rhs), (widest, widest));
        assert_eq!(widths(&hw, split, (256, 512, 72)).0, widest);
    }

    /// Two NVFP4 inputs the block-scaled instruction reads as stored are estimated like any staged
    /// product. An estimate is what a table ranks a routine's candidates by, and one that took
    /// them for a packed input its stages decode would ask for the scale blocks a stage of steps
    /// never holds.
    #[test]
    fn an_nvfp4_product_read_as_stored_is_estimated() {
        use cubek_microkernel::matmul::cube::CubeStagedDepth;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
        use cubek_std::microkernel::KernelEstimate;

        let hw = devices::offering_nvfp4(devices::bare_h100());
        let packing = |scheme: cubecl::quant::scheme::QuantScheme, dimensions| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            128,
            256,
            256,
            ElemType::Float(FloatKind::F16),
            MatmulOperands {
                lhs: Some(packing(nvfp4_scheme(), [M, K])),
                rhs: Some(packing(tile_order::nvfp4_scheme(), [K, N])),
                out: None,
            },
        );
        let (blueprint, grid) = CubeStagedMatmulRoutine::block_scaled_settings(&hw)
            .iter()
            .find_map(|settings| CubeStagedMatmulRoutine::prepare(&hw, &problem, settings).ok())
            .expect("a block-scaled box prepares an NVFP4 product read as stored");
        assert!(matches!(
            blueprint.microkernel.depth(),
            CubeStagedDepth::Steps
        ));
        let mut estimate = KernelEstimate::from(&grid);
        CubeStagedMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        assert!(estimate.work.is_some());
    }

    /// On a GPU with every block-scaled instruction `sm_120` has, each format's product read as
    /// stored prepares on that format's instruction with `BlockScales::Words`, because one 32-bit
    /// scale word covers one or more whole instruction steps (NVFP4: 64, MXFP4: 64, MXFP8: 32).
    #[test]
    fn each_format_read_as_stored_prepares_on_its_instruction() {
        use cubecl::tile::BlockScaledOperands;
        use cubek_microkernel::matmul::MatmulMicrokernel;
        use cubek_std::NVFP4_FORM;
        use cubek_std::layout::stored::BlockScales;

        let hw = devices::offering_block_scaled(devices::bare_h100());
        let ue8m0 = |code, k| {
            (
                BlockScaledOperands {
                    lhs: code,
                    rhs: code,
                    scales: FloatKind::UE8M0,
                    block_value_count: 32,
                },
                k,
            )
        };
        let formats = [
            (NVFP4_FORM, 64),
            ue8m0(FloatKind::E2M1x2, 64),
            ue8m0(FloatKind::E4M3, 32),
        ];
        for (form, k) in formats {
            let inputs = CubeStagedMatmulRoutine::block_scaled_inputs(&form)
                .expect("every format here is a packed input");
            let problem = MatmulRoutineProblem::packed(
                128,
                256,
                512,
                ElemType::Float(FloatKind::F16),
                inputs,
            );
            let prepared: Vec<_> = block_scaled_prepared(&hw, &problem)
                .into_iter()
                .filter_map(|(_, prepared)| prepared.ok())
                .collect();
            assert!(!prepared.is_empty(), "{form:?}");
            for (blueprint, _) in prepared {
                let instruction = blueprint.microkernel.plane().instruction();
                assert_eq!(instruction.form(), Some(form), "{form:?}");
                assert_eq!(instruction.shape()[2].1, k, "{form:?}");
                assert_eq!(
                    blueprint.microkernel.statement().block_scales,
                    BlockScales::Words,
                    "{form:?}"
                );
            }
        }
    }

    /// MXFP4 and MXFP8 read fewer scales per step than one 32-bit word holds, so inputs whose
    /// scales live in tile order must decline off TMA (where direct `BlockScales::Fields` binding
    /// vectorizes by a full word) and prepare only through TMA's rational scale-word descriptor.
    #[test]
    fn subword_tiled_scales_decline_off_tma_and_prepare_on_tma() {
        use cubecl::ir::UIntKind;
        use cubecl::tile::BlockScaledOperands;
        use cubecl::tile::launch::CopyEngine;
        use cubek_microkernel::matmul::MatmulStoredTile;
        use cubek_std::layout::tile_order::{TileOrder, TileWords};

        let hw = devices::offering_block_scaled(devices::without_matrix_instructions(
            devices::rtx_pro_6000(),
        ));
        let read = hw.load_values(ElemType::UInt(UIntKind::U32));
        for kind in [FloatKind::E2M1x2, FloatKind::E4M3] {
            let form = BlockScaledOperands {
                lhs: kind,
                rhs: kind,
                scales: FloatKind::UE8M0,
                block_value_count: 32,
            };
            let mut inputs =
                CubeStagedMatmulRoutine::block_scaled_inputs(&form).expect("packed input");
            let mut lhs = inputs.lhs.expect("lhs packed");
            let mut rhs = inputs.rhs.expect("rhs packed");
            let rhs_order =
                TileOrder::laid(&rhs.scheme, TileWords::RowByRow, (128, 8)).expect("rhs order");
            let lhs_order =
                TileOrder::laid(&rhs.scheme, TileWords::RowByRow, (128, 16)).expect("lhs order");
            lhs.operand = lhs
                .operand
                .in_tile_order(lhs_order, M, read)
                .expect("lhs tiled");
            rhs.operand = rhs
                .operand
                .in_tile_order(rhs_order, N, read)
                .expect("rhs tiled");
            inputs.lhs = Some(lhs);
            inputs.rhs = Some(rhs);
            let mut problem = MatmulRoutineProblem::packed(
                1024,
                1536,
                2560,
                ElemType::Float(FloatKind::BF16),
                inputs,
            );
            problem.stored_tiles.lhs = Some(MatmulStoredTile {
                rows: 16,
                columns: 128,
            });
            problem.stored_tiles.rhs = Some(MatmulStoredTile {
                rows: 8,
                columns: 128,
            });
            let ok: Vec<_> = block_scaled_prepared(&hw, &problem)
                .into_iter()
                .filter_map(|(_, res)| res.ok())
                .collect();
            assert!(!ok.is_empty(), "{kind:?}: expected TMA candidates");
            assert!(
                ok.iter()
                    .all(|(bp, _)| bp.microkernel.fill().engine == CopyEngine::Tma),
                "{kind:?}: non-TMA candidate prepared with sub-word tiled scales"
            );
        }
    }

    /// `MatmulRoutineProblem::block_scales_for` declines multi-row tiled scales (`BlockByBlock`)
    /// off TMA so copy-engine / unit staging never corrupts scales.
    #[test]
    fn scale_words_are_declined_over_block_by_block_scales_in_tiles() {
        use crate::kernels::MATMUL_SCALE_WORDS_IN_TILES;
        use cubek_std::NVFP4_FORM;
        use cubek_std::layout::stored::BlockScales;
        use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

        let hw = devices::offering_block_scaled(devices::bare_h100());
        let mut inputs = CubeStagedMatmulRoutine::block_scaled_inputs(&NVFP4_FORM)
            .expect("NVFP4 is a packed input");
        let mut rhs = inputs.rhs.expect("the weight is packed");
        let order = TileOrder::laid(
            &tile_order::nvfp4_scheme(),
            TileWords::BlockByBlock,
            (128, 8),
        )
        .expect("NVFP4 is tile order");
        assert_eq!(order.words(), TileWords::BlockByBlock);
        rhs.operand = rhs
            .operand
            .in_tile_order(order, N, 4)
            .expect("tile order block by block is read");
        inputs.rhs = Some(rhs);
        let problem =
            MatmulRoutineProblem::packed(128, 256, 512, ElemType::Float(FloatKind::F16), inputs);
        assert_eq!(
            problem.block_scales_for(BlockScales::Words, false),
            Err(MATMUL_SCALE_WORDS_IN_TILES)
        );
        assert!(problem.block_scales_for(BlockScales::Fields, false).is_ok());
        assert!(problem.block_scales_for(BlockScales::Words, true).is_ok());
        let mut no_tma = hw.clone();
        std::sync::Arc::make_mut(&mut no_tma.properties)
            .features
            .tma
            .clear();
        assert!(
            CubeStagedMatmulRoutine::block_scaled_settings(&hw)
                .into_iter()
                .all(|settings| {
                    CubeStagedMatmulRoutine::prepare(&no_tma, &problem, &settings).err()
                        == Some(MATMUL_SCALE_WORDS_IN_TILES)
                }),
            "BlockByBlock tiled scales off TMA must decline with MATMUL_SCALE_WORDS_IN_TILES"
        );
    }

    /// Single-row tiled scales (`RowByRow`) bind as `BlockScales::Fields` off TMA so
    /// `planes_along_k > 1` settings prepare cleanly.
    #[test]
    fn row_by_row_tiled_scales_prepare_off_tma_as_fields() {
        use cubek_std::NVFP4_FORM;
        use cubek_std::layout::stored::BlockScales;
        use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

        let rtx =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let mut row_inputs = CubeStagedMatmulRoutine::block_scaled_inputs(&NVFP4_FORM)
            .expect("NVFP4 is a packed input");
        let row_order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 row-by-row tile order");
        let mut row_rhs = row_inputs.rhs.expect("the weight is packed");
        row_rhs.operand = row_rhs
            .operand
            .in_tile_order(row_order, N, 4)
            .expect("row-by-row tile order is read");
        row_inputs.rhs = Some(row_rhs);
        let row_problem = MatmulRoutineProblem::packed(
            8,
            5120,
            4096,
            ElemType::Float(FloatKind::BF16),
            row_inputs,
        );
        assert_eq!(
            row_problem
                .block_scales_for(BlockScales::Words, false)
                .map(|s| (s.lhs, s.rhs)),
            Ok((BlockScales::Words, BlockScales::Fields))
        );
        let planes_k_prepared: Vec<_> = block_scaled_prepared(&rtx, &row_problem)
            .into_iter()
            .filter(|(_, prepared)| {
                prepared
                    .as_ref()
                    .is_ok_and(|(bp, _)| bp.microkernel.planes_along_k().get() > 1)
            })
            .collect();
        assert!(
            !planes_k_prepared.is_empty(),
            "RowByRow tiled NVFP4 should prepare planes_along_k > 1 settings via copy-engine fields"
        );
    }

    /// A packed input its stages decode is estimated a stage of scale blocks at a time: as many
    /// stages as `K` holds stages of the microkernel's blocks, split between the planes sharing
    /// `K`.
    #[test]
    fn a_decoded_input_is_estimated_in_stages_of_its_blocks() {
        use cubek_microkernel::matmul::cube::CubeStagedDepth;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;
        use cubek_std::matmul_dimensions::KI;
        use cubek_std::microkernel::KernelEstimate;

        // The M2 as Metal reports it: its simdgroup matrix, `8 × 8 × 8` over `f16` into `f32`.
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::m2_pro()),
            [MmaConfig {
                a_type: ElemType::Float(FloatKind::F16),
                b_type: ElemType::Float(FloatKind::F16),
                cd_type: ElemType::Float(FloatKind::F32),
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let k = 1024;
        let problem = MatmulRoutineProblem::packed(
            128,
            256,
            k,
            ElemType::Float(FloatKind::F16),
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        );
        let mut estimated = 0;
        for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
            let Ok((blueprint, grid)) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
            else {
                continue;
            };
            let CubeStagedDepth::ScaleBlocks(blocks) = blueprint.microkernel.depth() else {
                panic!("{settings}: a decoded input is staged in scale blocks");
            };
            let block = blueprint.partitioning.cube_space().extent(KI);
            let planes_along_k = blueprint.microkernel.planes_along_k().get();
            let mut estimate = KernelEstimate::from(&grid);
            CubeStagedMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
            let staging = estimate.staging.expect("a staged estimate");
            assert_eq!(
                staging.stages,
                k.div_ceil(block * blocks.get() * planes_along_k) as u64,
                "{settings}"
            );
            estimated += 1;
        }
        assert!(estimated > 0, "no packed setting prepared");
    }

    /// A packed input its stages decode moves through shared memory as its stages hold it: an
    /// NVFP4 weight beside an `f16` activation is written into its stages at two bytes a value,
    /// not as its words and scales.
    #[test]
    fn a_decoded_input_is_written_into_its_stages_decoded() {
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;
        use cubek_std::matmul_dimensions::{MI, NI};
        use cubek_std::microkernel::KernelEstimate;

        let f16 = ElemType::Float(FloatKind::F16);
        // The M2 as Metal reports it: its simdgroup matrix, `8 × 8 × 8` over `f16` into `f32`.
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::m2_pro()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let k = 1024;
        let problem = MatmulRoutineProblem::packed(
            128,
            256,
            k,
            f16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        );
        let mut estimated = 0;
        for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
            let Ok((blueprint, grid)) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
            else {
                continue;
            };
            let cube = blueprint.partitioning.cube_space();
            let microkernel = blueprint.microkernel;
            let staged = |input, extent: usize| match microkernel.stages(input) {
                true => (extent * k * f16.size()) as u64,
                false => 0,
            };
            let mut estimate = KernelEstimate::from(&grid);
            CubeStagedMatmulRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
            let staging = estimate.staging.expect("a staged estimate");
            assert_eq!(
                staging.shared_writes,
                staged(MatmulOperand::Lhs, cube.extent(MI))
                    + staged(MatmulOperand::Rhs, cube.extent(NI)),
                "{settings}"
            );
            estimated += 1;
        }
        assert!(estimated > 0, "no packed setting prepared");
    }

    /// A stage decoding an MXFP4 weight holds the steps its settings count, each one 32-wide
    /// block of `K`, the weight's finest read: four are a word of its scales, 128 of `K`, which
    /// on an RTX PRO 6000 the box with a second stage in flight that leads NVFP4 at a prompt's
    /// rows outgrows; two fit, 64 of `K` as four of NVFP4's 16-wide blocks hold.
    #[test]
    fn a_decoded_stage_holds_the_steps_its_settings_count() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubek_microkernel::matmul::cube::CubeStagedDepth;

        let mut hw = offering(devices::rtx_pro_6000());
        // Decoded MXFP4 padded stages budget row padding for full packed `u32` vector loads, so a
        // 4-block single-buffered stage takes 112 KiB; give the device 128 KiB so one 4-block
        // stage (and two 2-block stages) fit while two 4-block stages outgrow it.
        devices::topology(&mut hw).max_shared_memory_size = 128 * 1024;
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(1));
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("MXFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            512,
            1024,
            5120,
            ElemType::Float(FloatKind::F16),
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        );
        let depth = |settings: CubeStagedMatmulMicrokernelSettings| {
            CubeStagedMatmulRoutine::prepare(
                &hw,
                &problem,
                &CubeStagedMatmulRoutineSettings::on_grid(settings),
            )
            .map(|(blueprint, _)| blueprint.microkernel.depth())
        };
        let blocks = |count| {
            Ok(CubeStagedDepth::ScaleBlocks(
                NonZeroUsize::new(count).unwrap(),
            ))
        };
        let single =
            CubeStagedMatmulMicrokernelSettings::in_steps((4, 2), (2, 4), Pipelining::SINGLE);
        let double = single.pipelined(Pipelining::DOUBLE);

        assert_eq!(depth(single.stage_steps(4)), blocks(4));
        assert_eq!(depth(single), blocks(1));
        assert!(
            depth(double.stage_steps(4)).is_err(),
            "two stages of four blocks fit"
        );
        assert_eq!(depth(double.stage_steps(2)), blocks(2));
    }

    /// Against an NVFP4 weight the units decode into its stages, the float input of a box two
    /// stages in flight rides the copy engine on a device that has one, while the weight's words
    /// still pass through the units' registers.
    #[test]
    fn a_packed_products_float_input_rides_the_copy_engine() {
        use cubek_microkernel::matmul::MatmulMicrokernel;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;

        let f16 = ElemType::Float(FloatKind::F16);
        let mma = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        };
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            512,
            4096,
            4096,
            f16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        );
        // Four by two steps on two by four planes, two stages in flight, four steps a stage.
        let settings = CubeStagedMatmulRoutineSettings::on_grid(
            CubeStagedMatmulMicrokernelSettings::in_steps((4, 2), (2, 4), Pipelining::DOUBLE)
                .stage_steps(CubeStagedMatmulRoutine::PACKED_STAGE_STEPS[0]),
        );
        let hw = devices::offering_mma(devices::bare_h100(), [mma]);
        assert!(CubeStagedMatmulRoutine::packed_settings(&hw).contains(&settings));
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
            .expect("the setting prepares against an NVFP4 weight");
        let fill = blueprint.microkernel.fill();
        assert!(
            blueprint.microkernel.statement().decoded_stage.is_some(),
            "the fill decodes the weight"
        );
        assert_eq!(fill.engine_of(MoveFill::AsStored), CopyEngine::AsyncCopy);
        assert_eq!(
            fill.engine_of(MoveFill::Decoded { value_bits: 16 }),
            CopyEngine::Units
        );
    }

    /// A packed input is bound a whole read wide along `K`, which no mask checks, so a setting
    /// whose levels reach past the end of `K` declines rather than prepare a launch its binding
    /// refuses: a float activation against a q4 weight, one row, where a deep stage holds more
    /// blocks of `K` than the problem has, and at a `K` every stage closes.
    #[test]
    fn a_packed_input_prepares_no_walk_past_k() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::matmul_dimensions::{KB, KI};

        let f16 = ElemType::Float(FloatKind::F16);
        // An L4's instruction: `16 × 8 × 16` over `f16` into `f32`, on 32-unit planes.
        let hw = devices::offering_mma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        let packings = MatmulOperands {
            rhs: Some(Packing {
                operand: Operand::of_scheme(&scheme, K, [K, N]).expect("q4 is one block along k"),
                scheme,
            }),
            ..MatmulOperands::all(None)
        };
        let mut past_k = 0;
        for k in [256, 8192] {
            for element in [f16, ElemType::Float(FloatKind::F32)] {
                let problem = MatmulRoutineProblem::packed(1, 64, k, element, packings);
                for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
                    match CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings) {
                        Ok((blueprint, _)) => {
                            let reaches_past = [KB, KI].into_iter().any(|dimension| {
                                blueprint.partitioning.as_tile().overhangs(dimension)
                            });
                            assert!(!reaches_past, "{settings} at k = {k} walks past k");
                        }
                        Err(decline) if decline == MATMUL_PACKED_WALK_PAST_K => {
                            assert_eq!(k, 256, "{settings}: no stage reaches past a k of {k}");
                            past_k += 1;
                        }
                        Err(_) => {}
                    }
                }
            }
        }
        assert!(past_k > 0, "no setting's stage reaches past a k of 256");
    }

    /// A product of NVFP4 activations against an NVFP4 weight, Qwen3.8-27B's gate and up
    /// projections at a prompt's rows, prepares under every setting the staged routine races on
    /// a GPU with `sm_120`'s block-scaled instructions, and every plan admitted on the
    /// block-scaled instruction holds fragments one instruction step deep: it contracts a
    /// fragment of its own depth alone. A setting whose fragments span a stage, as the boxes
    /// decoding a packed weight against a float activation have, declines rather than asking for a
    /// `16 × 8 × 256` instruction no device offers, which on an RTX PRO 6000 failed to expand.
    #[test]
    fn a_w4a4_product_contracts_block_scaled_fragments_one_step_deep() {
        use cubek_microkernel::matmul::MatmulDim;
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let packing = |scheme: cubecl::quant::scheme::QuantScheme, dimensions| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            512,
            17408,
            5120,
            ElemType::Float(FloatKind::F16),
            MatmulOperands {
                lhs: Some(packing(nvfp4_scheme(), [M, K])),
                rhs: Some(packing(tile_order::nvfp4_scheme(), [K, N])),
                out: None,
            },
        );
        let mut block_scaled = 0;
        for (settings, prepared) in packed_prepared(&hw, &problem) {
            let Ok((blueprint, _)) = prepared else {
                continue;
            };
            let plane = blueprint.microkernel.plane();
            if !plane.instruction().block_scaled() {
                continue;
            }
            assert_eq!(
                plane.leaf_extent(MatmulDim::K),
                plane.instruction().shape()[2].1,
                "{settings}"
            );
            block_scaled += 1;
        }
        assert!(
            block_scaled > 0,
            "no setting prepared on the block-scaled instruction"
        );
    }

    /// Two NVFP4 inputs read as stored are staged in whole steps of their block-scaled product,
    /// two of the instruction's calls deep: the default, one call deep, declines them rather than
    /// stage half a load of each, while a setting the block-scaled list counts in those steps
    /// prepares.
    #[test]
    fn a_step_short_of_the_block_scaled_step_is_declined() {
        use crate::kernels::MATMUL_BLOCK_SCALED_STEP_UNWHOLE;
        use cubek_std::NVFP4_FORM;

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let inputs = CubeStagedMatmulRoutine::block_scaled_inputs(&NVFP4_FORM)
            .expect("NVFP4 is a packed input");
        let problem = MatmulRoutineProblem::packed(128, 6144, 5120, F16, inputs);
        assert_eq!(
            CubeStagedMatmulRoutine::prepare(
                &hw,
                &problem,
                &CubeStagedMatmulRoutineSettings::DEFAULT
            )
            .err(),
            Some(MATMUL_BLOCK_SCALED_STEP_UNWHOLE)
        );
        assert!(
            CubeStagedMatmulRoutine::block_scaled_settings(&hw)
                .iter()
                .any(|settings| CubeStagedMatmulRoutine::prepare(&hw, &problem, settings).is_ok())
        );
    }

    /// A W4A4 product, both inputs NVFP4 and the weight in tile order, lands by TMA on a GPU with
    /// `sm_120`'s block-scaled instruction: the activation's words through a descriptor over its
    /// rows, the weight's through one over its tiles, each one's scales by the copy engine. A
    /// stage it lands one tile deep made two tiles deep is refused: a tile's rows are 64 bytes and
    /// the stage's 128, so the engine would pad each to the swizzle's span and land the box twice
    /// its bytes, past the stage, as it did on an RTX PRO 6000 from the third stage of the walk.
    #[test]
    fn a_w4a4_product_lands_by_tma_at_most_one_tile_deep() {
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
        use cubek_std::matmul_dimensions::{KB, KI};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let packing = |scheme: cubecl::quant::scheme::QuantScheme, dimensions| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .expect("NVFP4 is one block along k"),
            scheme,
        };
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                ..MatmulOperands::all(None)
            },
            ..MatmulRoutineProblem::packed(
                512,
                5120,
                5120,
                ElemType::Float(FloatKind::F16),
                MatmulOperands {
                    lhs: Some(packing(nvfp4_scheme(), [M, K])),
                    rhs: Some(packing(tile_order::nvfp4_scheme(), [K, N])),
                    out: None,
                },
            )
        };
        let by_tma = |settings: &CubeStagedMatmulRoutineSettings| {
            prepare_filled(
                &hw,
                &problem,
                &settings.microkernel,
                settings.cube_order,
                CubeStagedFill::BY_TMA,
            )
        };
        // The settings whose stage the TMA engine lands, each with the depth of `K` it lands.
        let landed: Vec<_> = CubeStagedMatmulRoutine::block_scaled_settings(&hw)
            .into_iter()
            .filter_map(|settings| {
                let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                    .ok()
                    .filter(|(blueprint, _)| {
                        blueprint.microkernel.fill().engine == CopyEngine::Tma
                    })?;
                let stage = blueprint.partitioning.stage();
                Some((settings, stage.extent(KB) * stage.extent(KI)))
            })
            .collect();
        assert!(
            !landed.is_empty(),
            "no block-scaled setting lands a W4A4 product by TMA"
        );
        let tile = problem.stored_tiles.rhs.expect("the weight is in tiles");
        const TWO: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        let deeper = |settings: &CubeStagedMatmulRoutineSettings| {
            let mut microkernel = settings.microkernel;
            microkernel.plane.depth = microkernel.plane.depth.saturating_mul(TWO);
            CubeStagedMatmulRoutineSettings {
                microkernel,
                ..*settings
            }
        };
        // A stage one tile deep, doubled: two tiles, whose 128-byte rows take the 128-byte
        // swizzle. Planes splitting `K` would make it four tiles, whose rows no swizzle spans.
        for (settings, _) in landed.iter().filter(|(settings, depth)| {
            settings.microkernel.planes_along_k == NonZeroUsize::MIN && *depth == tile.columns
        }) {
            let two_tiles = deeper(settings);
            if let Err(decline) = by_tma(&two_tiles) {
                assert_eq!(
                    decline,
                    CubeStagedTmaDecline::TileRowsUnderSwizzle(MatmulOperand::Rhs).into(),
                    "{two_tiles}"
                );
            } else {
                panic!("{two_tiles} lands a stage two tiles deep by TMA");
            }
        }
    }

    /// A W4A4 product whose activation is in tile order too, as a prompt's quantizer writes it,
    /// lands by TMA on a GPU with `sm_120`'s block-scaled instruction: both inputs' words through
    /// descriptors over their tiles and both inputs' scales landed beside them, so no unit copies
    /// any. A stage two tiles deep is refused for the activation, the first input whose tiles'
    /// 64-byte rows the 128-byte swizzle would pad.
    #[test]
    fn a_w4a4_product_with_both_inputs_in_tile_order_lands_by_tma() {
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        // Each input read in tile order across its rows' dimension, as a reader reads it off the
        // matrix, under its scheme as stated over its own dimensions: the activation packed down
        // its last, the weight down its first.
        let packing = |scheme: cubecl::quant::scheme::QuantScheme,
                       dimensions: [cubecl::tile::Dimension; 2],
                       across| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .and_then(|operand| {
                    operand.in_tile_order(
                        order,
                        across,
                        hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32)),
                    )
                })
                .expect("NVFP4 reads in tile order"),
            scheme,
        };
        let tile = Some(MatmulStoredTile {
            rows: 8,
            columns: 128,
        });
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: tile,
                rhs: tile,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                512,
                5120,
                5120,
                ElemType::Float(FloatKind::F16),
                MatmulOperands {
                    lhs: Some(packing(nvfp4_scheme(), [M, K], M)),
                    rhs: Some(packing(tile_order::nvfp4_scheme(), [K, N], N)),
                    out: None,
                },
            )
        };
        let by_tma = CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(&hw);
        let landed: Vec<_> = by_tma
            .iter()
            .filter(|settings| {
                CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &problem, settings).is_ok()
            })
            .collect();
        assert!(
            landed.iter().any(|settings| settings.filling_planes > 0),
            "the box beside filling planes does not land a W4A4 product in tile order by TMA"
        );
        const TWO: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        for settings in landed {
            let mut two_tiles = *settings;
            two_tiles.microkernel.plane.depth =
                two_tiles.microkernel.plane.depth.saturating_mul(TWO);
            match CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &problem, &two_tiles) {
                Err(decline) => assert_eq!(
                    decline,
                    CubeStagedTmaDecline::TileRowsUnderSwizzle(MatmulOperand::Lhs).into(),
                    "{two_tiles}"
                ),
                Ok(_) => panic!("{two_tiles} lands a stage two tiles deep by TMA"),
            }
        }
    }

    /// Qwen3.8-27B's 48-wide gated-delta projection under W4A4: its NVFP4 activations against a
    /// weight left in `bf16`, at a prompt's rows, and the same 44 columns wide. Over the
    /// block-split space the float weight lies along `NI`, its columns, so every setting the staged
    /// routine races binds it at a width dividing them wherever its box reaches past them, as a
    /// box 32 columns wide does at 44 and at 48: the tile engine masks no wider line at an edge a
    /// tile overhangs. On an RTX PRO 6000 a box bound eight wide past 48 columns, which no mask
    /// stated, refused to bind and the model did not load.
    #[test]
    fn a_float_weight_beside_a_packed_activation_binds_past_its_columns_at_a_dividing_width() {
        use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
        use cubek_std::matmul_dimensions::NI;

        let bf16 = ElemType::Float(FloatKind::BF16);
        let hw = devices::offering_nvfp4(devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: bf16,
                b_type: bf16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        ));
        let scheme = nvfp4_scheme();
        let activation = Packing {
            operand: Operand::of_scheme(&scheme, K, [M, K]).expect("NVFP4 is one block along k"),
            scheme,
        };
        for n in [48, 44] {
            let problem = MatmulRoutineProblem::packed(
                512,
                n,
                5120,
                bf16,
                MatmulOperands {
                    lhs: Some(activation),
                    rhs: None,
                    out: None,
                },
            );
            let mut past_columns = 0;
            for settings in CubeStagedMatmulRoutine::packed_settings(&hw)
                .into_iter()
                .chain(CubeStagedMatmulRoutine::packed_one_step_settings())
            {
                let Ok((blueprint, _)) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                else {
                    continue;
                };
                if blueprint.partitioning.overhangs(NI) {
                    assert!(
                        n.is_multiple_of(blueprint.widths.rhs),
                        "{settings}: {} wide across {n} columns",
                        blueprint.widths.rhs
                    );
                    past_columns += 1;
                }
            }
            assert!(past_columns > 0, "no box reaches past {n} columns");
        }
    }

    /// An NVFP4 weight of `n` columns and `k` rows against an `f16` activation of `m` rows.
    fn nvfp4_weight(m: usize, n: usize, k: usize) -> MatmulRoutineProblem {
        let scheme = tile_order::nvfp4_scheme();
        let weight = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
            scheme,
        };
        MatmulRoutineProblem::packed(
            m,
            n,
            k,
            F16,
            MatmulOperands {
                lhs: None,
                rhs: Some(weight),
                out: None,
            },
        )
    }

    /// Against an NVFP4 weight it decodes into its stages, the four by four box on two by two
    /// planes, two stages in flight on a device of 64 KiB, waits in two slots of 24 KiB at two
    /// steps a stage, and in registers behind one slot of 48 KiB at four, whose two slots do not
    /// fit: the ring its estimate counts, laid out in the room its prepare counted the cube's
    /// shared memory in, which is every byte of it.
    #[test]
    fn a_decoding_ring_waits_in_slots_where_they_fit_and_in_registers_where_not() {
        let hw = offering(devices::bare_strix_halo());
        let problem = nvfp4_weight(512, 256, 4096);
        let item = work_item_of(&problem);
        let listed = CubeStagedMatmulRoutine::packed_settings(&hw);
        let ring = |steps: usize| {
            let name = format!(
                "cube-staged-matmul units=4x4x1 planes=2x2 scratch=none stages_in_flight=2 \
                 stage_steps={steps}"
            );
            let settings = listed
                .iter()
                .find(|settings| settings.to_string() == name)
                .unwrap_or_else(|| panic!("{name} should be listed"));
            let (blueprint, grid) = CubeStagedMatmulRoutine::prepare(&hw, &problem, settings)
                .unwrap_or_else(|decline| panic!("{name} should prepare: {decline:?}"));
            let microkernel = &blueprint.microkernel;
            let room = microkernel
                .room()
                .expect("a prepared microkernel is resolved");
            let ring = microkernel.estimated_ring(&item, &blueprint.partitioning.stage());
            assert_eq!(
                grid.shared_memory,
                ring.slot_count * room.stage_bytes,
                "{name}"
            );
            (ring.slot_count, ring.held, room.stage_bytes)
        };
        assert_eq!(ring(2), (2, false, 24 * 1024));
        assert_eq!(ring(4), (1, true, 48 * 1024));
    }

    /// Packed settings race both strip orders (`m-strips-4` and `n-strips-4`) on the wide prompt
    /// boxes so large-`M` waves stay cache-resident, with no duplicate settings in either
    /// `CubeStagedMatmulRoutine::packed_settings` or `HypercubeLastArrivalMatmulRoutine::packed_settings`.
    #[test]
    fn packed_settings_list_cube_strips_on_wide_boxes_without_duplicates() {
        use crate::kernels::{CUBE_STRIPS, HypercubeLastArrivalMatmulRoutine};
        use cubecl::ir::amd::AmdWmma;

        let problem = nvfp4_weight(4096, 2048, 4096);
        for hw in [
            offering(devices::bare_strix_halo()),
            rocm_rdna(AmdWmma::Rdna4),
            offering(devices::h100()),
        ] {
            let staged = CubeStagedMatmulRoutine::packed_settings(&hw);
            let unique_staged: std::collections::HashSet<_> = staged.iter().collect();
            assert_eq!(
                unique_staged.len(),
                staged.len(),
                "CubeStagedMatmulRoutine::packed_settings contains duplicate entries"
            );

            for (steps, planes) in [((4, 4), (2, 4)), ((4, 2), (2, 4))] {
                let microkernel = CubeStagedMatmulMicrokernelSettings::in_steps(
                    steps,
                    planes,
                    Pipelining::DOUBLE,
                )
                .stage_steps(2);
                for cube_order in CUBE_STRIPS {
                    let setting = CubeStagedMatmulRoutineSettings {
                        microkernel,
                        cube_order,
                    };
                    assert!(
                        staged.contains(&setting),
                        "expected strip setting {setting} to be listed"
                    );
                    CubeStagedMatmulRoutine::prepare(&hw, &problem, &setting)
                        .unwrap_or_else(|decline| panic!("{setting} should prepare: {decline:?}"));
                }
            }

            let hypercube = HypercubeLastArrivalMatmulRoutine::packed_settings(&hw);
            let unique_hypercube: std::collections::HashSet<_> = hypercube.iter().collect();
            assert_eq!(
                unique_hypercube.len(),
                hypercube.len(),
                "HypercubeLastArrivalMatmulRoutine::packed_settings contains duplicate entries"
            );
        }
    }

    fn rdna4_mxfp8_64x16_problem(
        hw: &Hardware,
        m: usize,
        k: usize,
        lhs_elem: ElemType,
    ) -> MatmulRoutineProblem {
        use cubecl::ir::UIntKind;
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

        let mxfp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);
        let order = TileOrder::laid(&mxfp8, TileWords::RowByRow, (64, 16))
            .expect("MXFP8 lays a 64 x 16 RowByRow tile");
        assert!(!order.scales_in_tiles());
        let rhs_operand = Operand::of_scheme(&mxfp8, K, [K, N])
            .and_then(|operand| {
                operand.in_tile_order(order, N, hw.load_values(ElemType::UInt(UIntKind::U32)))
            })
            .expect("MXFP8 reads in 64 x 16 RowByRow tile order");
        MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 16,
                    columns: 64,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                m,
                2816,
                k,
                lhs_elem,
                MatmulOperands {
                    lhs: None,
                    rhs: Some(Packing {
                        operand: rhs_operand,
                        scheme: mxfp8,
                    }),
                    out: None,
                },
            )
        }
    }

    /// An MXFP8 weight laid in `64 × 16` `RowByRow` tiles at `K = 704` and `K = 2112` prepares
    /// `PlaneShuffle` `one_tile_by_block` on RDNA4 with `units_along_k = 2, groups_along_n = 16`.
    #[test]
    fn mxfp8_64x16_row_by_row_prepares_plane_shuffle_one_tile_by_block_on_rdna4() {
        use crate::kernels::PlaneShuffleMatmulRoutine;

        let hw = devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);

        for k in [704usize, 2112] {
            let decode = rdna4_mxfp8_64x16_problem(&hw, 1, k, bf16);
            let one_tile_by_block: Vec<_> = PlaneShuffleMatmulRoutine::packed_settings(&hw)
                .into_iter()
                .filter(|setting| {
                    setting.microkernel.by_block
                        && setting.microkernel.k_split
                            == cubek_microkernel::matmul::plane::PlaneShuffleKSplit::Run(
                                cubecl::tile::layout::Run::StoredTile,
                            )
                })
                .filter_map(|setting| {
                    PlaneShuffleMatmulRoutine::prepare(&hw, &decode, &setting)
                        .ok()
                        .map(|(bp, _)| bp)
                })
                .collect();
            assert!(
                !one_tile_by_block.is_empty(),
                "expected PlaneShuffle one_tile_by_block to prepare on RDNA4 for K={k}"
            );
            for bp in &one_tile_by_block {
                assert_eq!(bp.microkernel.units_along_k(), 2);
                assert_eq!(bp.microkernel.groups_along_n(), 16);
            }
        }
    }

    /// An MXFP8 weight laid in `64 × 16` `RowByRow` tiles at `K = 704` and `K = 2112` prepares
    /// `CubeStaged` with `stage_steps = 2` on RDNA4 for both `bf16` and `fp8_per_row` activations.
    #[test]
    fn mxfp8_64x16_row_by_row_prepares_cube_staged_two_steps_on_rdna4() {
        let hw = devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);

        for k in [704usize, 2112] {
            for m in [16usize, 64, 512] {
                let bf16_prefill = rdna4_mxfp8_64x16_problem(&hw, m, k, bf16);
                let fp8_prefill = rdna4_mxfp8_64x16_problem(&hw, m, k, bf16).with_lhs_in(e4m3);

                for (label, problem) in [("bf16", bf16_prefill), ("fp8_per_row", fp8_prefill)] {
                    let has_two_step = CubeStagedMatmulRoutine::packed_settings(&hw)
                        .into_iter()
                        .filter(|setting| {
                            CubeStagedMatmulRoutine::prepare(&hw, &problem, setting).is_ok()
                        })
                        .any(|setting| setting.microkernel.stage_steps.get() == 2);
                    assert!(
                        has_two_step,
                        "expected stage_steps=2 CubeStaged setting to prepare on RDNA4 for \
                         M={m}, K={k}, lhs={label}"
                    );
                }
            }
        }
    }

    /// An MXFP8 weight laid in `64 × 16` `RowByRow` tiles at `K = 704` and `K = 2112` prepares
    /// `HypercubeLastArrival` on RDNA4 at `M = 512` for both `bf16` and `fp8_per_row` activations.
    #[test]
    fn mxfp8_64x16_row_by_row_prepares_hypercube_last_arrival_on_rdna4() {
        use crate::kernels::{HypercubeLastArrivalMatmulRoutine, MatmulWorkspaceCapacity};

        let hw = devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);

        for k in [704usize, 2112] {
            let bf16_prefill = rdna4_mxfp8_64x16_problem(&hw, 512, k, bf16)
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let fp8_prefill = rdna4_mxfp8_64x16_problem(&hw, 512, k, bf16)
                .with_lhs_in(e4m3)
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);

            for (label, problem) in [("bf16", bf16_prefill), ("fp8_per_row", fp8_prefill)] {
                let hc_ok = HypercubeLastArrivalMatmulRoutine::packed_settings(&hw)
                    .into_iter()
                    .any(|setting| {
                        HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &setting).is_ok()
                    });
                assert!(
                    hc_ok,
                    "expected HypercubeLastArrival to prepare on RDNA4 for M=512, K={k}, lhs={label}"
                );
            }
        }
    }

    /// On Blackwell (`CopyEngine::Tma`), a paired region launch declines a weight laid in paired
    /// roles whose tiles keep block scales in rows (`scales_in_tiles() == false`), both with and
    /// without dedicated filling planes.
    #[test]
    fn region_tma_paired_declines_untiled_scales_on_blackwell() {
        use cubecl::ir::UIntKind;
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubek_std::layout::ColumnRoles;

        let hw = devices::offering_block_scaled(devices::rtx_pro_6000());
        let mxfp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);
        let order = TileOrder::laid(&mxfp8, TileWords::RowByRow, (64, 8))
            .expect("MXFP8 lays a 64 x 8 RowByRow tile")
            .in_roles(ColumnRoles::Pairs);
        assert!(!order.scales_in_tiles());
        let words = hw.load_values(ElemType::UInt(UIntKind::U32));
        let rhs_operand = Operand::of_scheme(&mxfp8, K, [K, N])
            .and_then(|op| op.in_tile_order(order, N, words))
            .expect("MXFP8 64x8 paired operand");
        let lhs_scheme = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)]);
        let lhs_operand = Operand::of_scheme(&lhs_scheme, K, [M, K]).expect("MXFP8 lhs");
        let product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 64,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                64,
                256,
                704,
                F16,
                MatmulOperands {
                    lhs: Some(Packing {
                        operand: lhs_operand,
                        scheme: lhs_scheme,
                    }),
                    rhs: Some(Packing {
                        operand: rhs_operand,
                        scheme: mxfp8,
                    }),
                    out: None,
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        let problem = CubeStagedRegionProblem {
            product,
            spec: MatmulRegionSpec::default(),
        };
        let settings = CubeStagedRegionMatmulRoutine::block_scaled_settings(&hw);
        assert!(settings.iter().any(|s| s.filling_planes > 0));
        assert!(settings.iter().any(|s| s.filling_planes == 0));
        for setting in &settings {
            assert_eq!(
                CubeStagedRegionMatmulRoutine::prepare(&hw, &problem, setting).err(),
                Some(CubeStagedRegionMatmulRoutine::SCALES_NOT_IN_TILES),
                "{setting}"
            );
        }
    }

    /// `CubeStagedTmaDecline` refuses TMA fill when a packed weight is laid in paired roles
    /// without tiled block scales.
    #[test]
    fn tma_fill_declines_paired_roles_without_tiled_scales() {
        use cubecl::ir::UIntKind;
        use cubek_std::layout::ColumnRoles;
        use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let nvfp4 = nvfp4_scheme();
        let order = TileOrder::laid(&nvfp4, TileWords::RowByRow, (32, 8))
            .expect("NVFP4 lays a 32 x 8 RowByRow tile")
            .in_roles(ColumnRoles::Pairs);
        assert!(!order.scales_in_tiles());
        let words = hw.load_values(ElemType::UInt(UIntKind::U32));
        let rhs_operand = Operand::of_scheme(&nvfp4, K, [K, N])
            .and_then(|op| op.in_tile_order(order, N, words))
            .expect("NVFP4 32x8 paired operand");
        let lhs_scheme = nvfp4_row_scheme();
        let lhs_operand = Operand::of_scheme(&lhs_scheme, K, [M, K]).expect("NVFP4 lhs");
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 32,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                64,
                256,
                256,
                F16,
                MatmulOperands {
                    lhs: Some(Packing {
                        operand: lhs_operand,
                        scheme: lhs_scheme,
                    }),
                    rhs: Some(Packing {
                        operand: rhs_operand,
                        scheme: nvfp4,
                    }),
                    out: None,
                },
            )
        };
        let settings = CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(&hw);
        let setting = settings
            .iter()
            .find(|s| s.filling_planes == 0)
            .expect("a block-scaled TMA stored setting");
        assert_eq!(
            CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &problem, setting).err(),
            Some(CubeStagedTmaDecline::PairedScalesNotInTiles.into())
        );
    }
}
