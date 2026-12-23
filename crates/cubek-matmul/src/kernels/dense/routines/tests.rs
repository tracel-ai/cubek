//! Every box a packed routine cuts is a whole number of the rule's step
//! ([`VectorRegion`]), for each scheme the routines serve, in rows and stored in tiles.

use crate::kernels::MatmulRoutineProblem;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::{BaseRegion, Dimension, Space, VectorRegion};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperands};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, KI, M, N, blocked};
use cubek_std::{Hardware, devices};

const F16: ElemType = ElemType::Float(FloatKind::F16);

/// `value` packed along `dimension` of a `[k, n]` rhs, `block` values a scale of `scale`.
fn scheme(value: QuantValue, dimension: Dimension, block: u8, scale: ScaleDtype) -> QuantScheme {
    let (block, store) = match dimension {
        K => (vec![block, 1], QuantStore::PackedU32(1)),
        _ => (vec![1, block], QuantStore::PackedU32(0)),
    };
    QuantScheme::default()
        .with_value(value)
        .with_levels([BlockScale::per_block(block, scale)])
        .with_store(store)
}

/// `m` rows against a `4096 × 2048` rhs under `scheme`, read as `operand` states.
fn problem(m: usize, scheme: QuantScheme, operand: Operand) -> MatmulRoutineProblem {
    let packing = Packing { operand, scheme };
    MatmulRoutineProblem::packed(
        m,
        2048,
        4096,
        F16,
        MatmulOperands {
            rhs: Some(packing),
            ..MatmulOperands::all(None)
        },
    )
}

/// Every scheme the packed routines serve at `m` rows, named: NVFP4 in rows and in tile order,
/// MXFP4, MXFP8, and `q4` and `q8` along either dimension.
fn problems(m: usize) -> Vec<(&'static str, MatmulRoutineProblem)> {
    let in_rows = |scheme: QuantScheme, dimension: Dimension| {
        let operand =
            Operand::of_scheme(&scheme, dimension, [K, N]).expect("one dimension a block");
        problem(m, scheme, operand)
    };
    let nvfp4 = tile_order::nvfp4_scheme();
    let words = devices::m2_pro().load_values(ElemType::UInt(UIntKind::U32));
    let in_tiles = |words_laid: TileWords| {
        let order = TileOrder::laid(&nvfp4, words_laid, (128, 8)).expect("NVFP4 is tile order");
        let operand = Operand::of_scheme(&nvfp4, K, [K, N])
            .expect("one dimension a block")
            .in_tile_order(order, N, words)
            .expect("tile order is read");
        problem(m, nvfp4, operand)
    };
    vec![
        ("nvfp4 rows", in_rows(nvfp4, K)),
        ("nvfp4 tile order", in_tiles(TileWords::RowByRow)),
        (
            "nvfp4 tile order block by block",
            in_tiles(TileWords::BlockByBlock),
        ),
        (
            "mxfp4",
            in_rows(scheme(QuantValue::E2M1, K, 32, ScaleDtype::UE8M0), K),
        ),
        (
            "mxfp8",
            in_rows(scheme(QuantValue::E4M3, K, 32, ScaleDtype::UE8M0), K),
        ),
        (
            "q4 along k",
            in_rows(scheme(QuantValue::Q4S, K, 32, ScaleDtype::F16), K),
        ),
        (
            "q4 along n",
            in_rows(scheme(QuantValue::Q4S, N, 32, ScaleDtype::F16), N),
        ),
        (
            "q8 along k",
            in_rows(scheme(QuantValue::Q8S, K, 32, ScaleDtype::F16), K),
        ),
        (
            "q8 along n",
            in_rows(scheme(QuantValue::Q8S, N, 32, ScaleDtype::F16), N),
        ),
    ]
}

/// `problem`'s vector region on `hw`.
fn vector_region(hw: &Hardware, problem: &MatmulRoutineProblem) -> VectorRegion {
    let operands = problem.inputs.map(|_, input| input.operand);
    operands.vector_region(hw, &problem.elements)
}

/// Whether `space` covers a whole number of `region`s along `M`, `N` and `K`, each over the block
/// dimension and the inside dimension it is split into.
fn whole_regions(region: &Space, space: &Space) -> bool {
    [M, N, K].into_iter().all(|dimension| {
        let (blocks, inside) = blocked(dimension);
        let extent = [blocks, inside]
            .into_iter()
            .filter(|&part| space.contains(part))
            .map(|part| space.extent(part))
            .product::<usize>();
        extent.is_multiple_of(region.along(dimension))
    })
}

mod plane_shuffle {
    use super::*;
    use crate::kernels::{PlaneShuffleMatmulRoutine, PlaneShuffleMatmulRoutineSettings};
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// Whether `settings` read the problem `name` along `N` in more values than a device writing
    /// four in one vector takes: a q4 word of eight, or a block of 32.
    fn reads_past_output(name: &str, settings: &PlaneShuffleMatmulRoutineSettings) -> bool {
        name == "q4 along n" || (name == "q8 along n" && settings.microkernel.by_block)
    }

    #[test]
    fn a_read_along_n_wider_than_the_output_is_declined() {
        let hw = devices::m2_pro();
        for (name, problem) in problems(1) {
            for settings in PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw)
                .into_iter()
                .filter(|settings| PlaneShuffleMatmulRoutine::sizes_packed(settings, &problem))
            {
                let prepared = PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings);
                assert_eq!(
                    prepared.err()
                        == Some(PlaneShuffleMatmulRoutine::PACKED_ROWS_WIDER_THAN_OUTPUT),
                    reads_past_output(name, &settings),
                    "{name} at {settings}"
                );
            }
        }
    }

    /// Every setting's unit box and cube box are whole steps, at one row and at eight.
    #[test]
    fn every_box_is_whole_regions() {
        let hw = devices::m2_pro();
        for m in [1, 8] {
            for (name, problem) in problems(m) {
                for settings in PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw)
                    .into_iter()
                    .filter(|settings| !reads_past_output(name, settings))
                {
                    let prepared = PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings);
                    if !PlaneShuffleMatmulRoutine::sizes_packed(&settings, &problem) {
                        assert!(prepared.is_err(), "{name} at {settings} sized a plane");
                        continue;
                    }
                    let (blueprint, _) =
                        prepared.unwrap_or_else(|error| panic!("{name} at {settings}: {error:?}"));
                    let read = problem.read_as(blueprint.microkernel.statement().planned_space);
                    let partitioning = &blueprint.partitioning;
                    for space in [partitioning.leaf(), partitioning.cube_space().space] {
                        assert!(
                            whole_regions(vector_region(&hw, &read).space(), &space),
                            "{name} at {settings}: {space:?}"
                        );
                    }
                }
            }
        }
    }
}

mod cube_shuffle {
    use super::*;
    use crate::kernels::CubeShuffleMatmulRoutine;
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// Every setting that prepares cuts whole steps, at one row and at eight, of the rhs as it
    /// reads it: as stored, or a scale block at a time. It declines what leaves its planes fewer
    /// than two turns of `K` each, so only some prepare.
    #[test]
    fn every_box_is_whole_regions() {
        let hw = devices::m2_pro();
        let mut prepared = 0;
        for m in [1, 8] {
            for (name, problem) in problems(m) {
                for settings in CubeShuffleMatmulRoutine::packed_settings(&hw) {
                    let Ok((blueprint, _)) =
                        CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings)
                    else {
                        continue;
                    };
                    prepared += 1;
                    let read = problem.read_as(blueprint.microkernel.statement().planned_space);
                    let partitioning = &blueprint.partitioning;
                    for space in [partitioning.leaf(), partitioning.cube_space().space] {
                        assert!(
                            whole_regions(vector_region(&hw, &read).space(), &space),
                            "{name} at {settings}: {space:?}"
                        );
                    }
                }
            }
        }
        assert!(prepared > 0);
    }

    /// The by-block split of `K` reads every format whose scales group `K`, each scale loaded
    /// alone whatever its type: NVFP4's `ue4m3` in rows and in tile order in either word order, a
    /// block of one row lying together in each, MXFP4's and MXFP8's `ue8m0`, and q4's and q8's
    /// `f16`. A format packed along `N` has no block of `K` to read.
    #[test]
    fn the_split_k_reads_every_scale_alone() {
        let hw = devices::m2_pro();
        let settings = crate::kernels::LoadingSchedule::SPLIT_K.settings();
        for (name, problem) in problems(1) {
            let prepared = CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings);
            assert_eq!(
                prepared.is_ok(),
                !name.ends_with("along n"),
                "{name}: {prepared:?}"
            );
        }
    }
}

mod cube_staged {
    use super::*;
    use crate::kernels::CubeStagedMatmulRoutine;
    use cubecl::features::MmaConfig;
    use cubecl::tile::StageStorage;
    use cubecl::tile::launch::Decline;
    use cubecl::tile::stage::RowChunks;
    use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
    use cubek_microkernel::matmul::{MatmulDim, MatmulMicrokernel};
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// Every setting's cube box is whole steps under the instruction its planes run, at a
    /// prompt's rows, where its stages fit the device's shared memory: a stage is whole scale
    /// blocks of `K`, as many as the step covers. An rhs whose scales do not group `K` is
    /// declined by name, and tile order prepares.
    #[test]
    fn every_box_is_whole_regions() {
        // The M2 as Metal reports it: its simdgroup matrix, `8 × 8 × 8` over `f16` into `f32`.
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::m2_pro()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        let mut tile_order_prepared = 0;
        for (name, problem) in problems(512) {
            for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
                let prepared = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings);
                let blueprint = match prepared {
                    Ok((blueprint, _)) => blueprint,
                    Err(Decline::SharedMemoryPastDevice { .. }) => continue,
                    Err(error) if name.ends_with("along n") => {
                        assert_eq!(error, CubeStagedMatmulMicrokernel::UNGROUPED_K, "{name}");
                        continue;
                    }
                    Err(error) => panic!("{name} at {settings}: {error:?}"),
                };
                if name.starts_with("nvfp4 tile order") {
                    tile_order_prepared += 1;
                }
                let [(_, m), (_, n), (_, k)] = blueprint.microkernel.plane().instruction().shape();
                let read = problem.read_as(blueprint.microkernel.statement().planned_space);
                let region = BaseRegion::new(
                    &vector_region(&hw, &read),
                    Space::new(&[(M, m), (N, n), (K, k)]),
                );
                let cube_space = blueprint.partitioning.cube_space();
                assert!(
                    whole_regions(&region.space(), &cube_space.space),
                    "{name} at {settings}: {cube_space:?}"
                );
                assert_eq!(
                    blueprint.microkernel.stage(&cube_space),
                    blueprint.partitioning.stage(),
                    "{name} at {settings}"
                );
            }
        }
        assert!(tile_order_prepared > 0, "no setting prepared tile order");
    }

    /// A packed rhs decoded into a swizzled stage binds at a multiple of a swizzle chunk that
    /// divides its scale block, widening past a single chunk up to the scale block where the
    /// stage keeps every filling unit busy; a padded stage binds a whole instruction step of `K`
    /// a line. Every packed box under each transport: on a device offering `f16` to `cmma` and to
    /// `mma`, where the tile layer picks `cmma`, and on one offering it to `mma` alone.
    #[test]
    fn a_packed_rhs_decoding_into_a_swizzled_stage_widens_within_its_scale_block() {
        let f16_into_f32 = |m, n, k| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: ElemType::Float(FloatKind::F32),
            m,
            n,
            k,
        };
        let mma_alone =
            devices::offering_mma(devices::bare_strix_halo(), [f16_into_f32(16, 8, 16)]);
        let both = devices::offering_cmma(mma_alone.clone(), [f16_into_f32(16, 16, 16)]);
        let (_, problem) = problems(512)
            .into_iter()
            .find(|(name, _)| *name == "nvfp4 tile order")
            .expect("the problems hold tile order");
        let mut laid = Vec::new();
        let mut widened_swizzled = false;
        for hw in [both, mma_alone] {
            for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
                let Ok((blueprint, _)) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
                else {
                    continue;
                };
                // A stage holding the rhs as it is stored decodes nothing into it.
                if blueprint.microkernel.statement().decoded_stage.is_none() {
                    continue;
                }
                let StageStorage::Tiled { chunks, .. } = blueprint.shared_memory.storage else {
                    panic!("{settings}: a matrix instruction's stage is tiled");
                };
                let step = blueprint.microkernel.plane().leaf_extent(MatmulDim::K);
                let block = blueprint.partitioning.cube_space().extent(KI);
                let chunk = step.min(RowChunks::CHUNK_BYTES / F16.size());
                let rhs = blueprint.widths.rhs;
                match chunks {
                    RowChunks::Swizzled => assert!(
                        rhs.is_multiple_of(chunk) && block.is_multiple_of(rhs),
                        "{settings}: rhs={rhs}, chunk={chunk}, block={block}"
                    ),
                    RowChunks::Padded | RowChunks::InOrder => assert_eq!(rhs, step, "{settings}"),
                }
                widened_swizzled |= matches!(chunks, RowChunks::Swizzled) && rhs > chunk;
                laid.push(chunks);
            }
        }
        assert!(laid.contains(&RowChunks::Swizzled), "no setting swizzled");
        assert!(laid.contains(&RowChunks::Padded), "no setting padded");
        assert!(
            widened_swizzled,
            "no swizzled setting widened past a swizzle chunk"
        );
    }

    /// On Apple Silicon (`8x8x8` MMA) with MXFP4 (`block = 32`, `8` values/word), a decoded stage
    /// widens its global packed `rhs` load up to a full 32-weight (`4 x u32`) scale block whenever
    /// the stage has enough loads to keep every filling unit busy, hoisting the block-scale load
    /// and decode across all four `bf16` stage lines.
    #[test]
    fn an_mxfp4_rhs_decoding_into_a_stage_widens_to_a_full_block_when_stage_feeds_every_unit() {
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::m2_pro()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        let (_, mxfp4) = problems(512)
            .into_iter()
            .find(|(name, _)| *name == "mxfp4")
            .expect("the problems hold mxfp4");
        let mut saw_full_block = false;
        for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
            let Ok((blueprint, _)) = CubeStagedMatmulRoutine::prepare(&hw, &mxfp4, &settings)
            else {
                continue;
            };
            if blueprint.microkernel.statement().decoded_stage.is_none() {
                continue;
            }
            let rhs = blueprint.widths.rhs;
            assert!(
                rhs.is_multiple_of(8) && 32usize.is_multiple_of(rhs),
                "{settings}: rhs={rhs}"
            );
            if rhs == 32 {
                saw_full_block = true;
            }
        }
        assert!(
            saw_full_block,
            "expected at least one MXFP4 stage to bind a full 32-weight block load on M2 Pro"
        );
    }
}

mod packed_lhs {
    use super::*;
    use crate::kernels::{
        CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, PlaneDequantizeMatmulRoutine,
        PlaneShuffleMatmulRoutine,
    };
    use cubecl::features::MmaConfig;
    use cubek_std::devices;
    use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
    use cubek_std::routine::Routine;

    /// `m` rows of an `[m, k]` input packed in NVFP4 along `k`, against a float `[k, n]` one.
    fn packed_lhs(m: usize) -> MatmulRoutineProblem {
        let scheme = nvfp4_scheme();
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [M, K]).expect("one dimension a block"),
            scheme,
        };
        MatmulRoutineProblem::packed(
            m,
            2048,
            4096,
            F16,
            MatmulOperands {
                lhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        )
    }

    /// A packed `[m, k]` input against a float `[k, n]` one is declined by the routines that
    /// stream the `[k, n]` input, and served by the decode of the packed input then a float
    /// routine ([`PlaneDequantizeMatmulRoutine`](crate::kernels::PlaneDequantizeMatmulRoutine)): the default a product with nothing
    /// chosen falls back to.
    #[test]
    fn a_packed_lhs_is_decoded_where_the_streaming_routines_decline_it() {
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::m2_pro()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        for m in [1, 8] {
            let problem = packed_lhs(m);
            for settings in PlaneShuffleMatmulRoutine::settings(&hw)
                .into_iter()
                .chain(PlaneShuffleMatmulRoutine::packed_settings(&hw))
            {
                assert!(
                    PlaneShuffleMatmulRoutine::prepare(&hw, &problem, &settings).is_err(),
                    "plane shuffle at {settings}, {m} rows"
                );
            }
            for settings in CubeShuffleMatmulRoutine::packed_settings(&hw) {
                assert!(
                    CubeShuffleMatmulRoutine::prepare(&hw, &problem, &settings).is_err(),
                    "cube shuffle at {settings}, {m} rows"
                );
            }
        }
        // The decode names a packed matrix's dimensions `K` and `N`: the `[m, k]` input's `m` is
        // its `N`, in a product whose own `m` is one.
        let m = 512;
        let decode = MatmulRoutineProblem::packed(
            1,
            m,
            4096,
            F16,
            MatmulOperands {
                rhs: packed_lhs(m).packings().lhs,
                ..MatmulOperands::all(None)
            },
        );
        assert!(
            PlaneDequantizeMatmulRoutine::prepare(
                &hw,
                &decode,
                &PlaneDequantizeMatmulRoutine::SETTINGS
            )
            .is_ok(),
            "the decode declines the packed lhs"
        );
        let dense = MatmulRoutineProblem::dense(m, 2048, 4096, F16);
        assert!(
            CubeStagedMatmulRoutine::settings(&hw)
                .iter()
                .any(|settings| CubeStagedMatmulRoutine::prepare(&hw, &dense, settings).is_ok()),
            "no setting of the float product runs on the decoded lhs"
        );
    }
}

mod hypercube_last_arrival {
    use super::*;
    use crate::kernels::{HypercubeLastArrivalMatmulRoutine, MatmulRoutine, MatmulView};
    use cubecl::features::MmaConfig;
    use cubek_std::devices;
    use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
    use cubek_std::microkernel::{GlobalStream, KernelEstimate};
    use cubek_std::routine::{Grid, Routine};

    fn two_nvfp4_problem() -> MatmulRoutineProblem {
        let lhs = Packing {
            operand: Operand::of_scheme(&nvfp4_scheme(), K, [M, K]).expect("one dimension a block"),
            scheme: nvfp4_scheme(),
        };
        let rhs = Packing {
            operand: Operand::of_scheme(&tile_order::nvfp4_scheme(), K, [K, N])
                .expect("one dimension a block"),
            scheme: tile_order::nvfp4_scheme(),
        };
        MatmulRoutineProblem::packed(
            512,
            2048,
            4096,
            F16,
            MatmulOperands {
                lhs: Some(lhs),
                rhs: Some(rhs),
                out: None,
            },
        )
        .with_workspace(crate::kernels::MatmulWorkspaceCapacity::UNBOUNDED)
    }

    /// Two NVFP4 inputs decline cleanly on a device without the block-scaled instruction.
    #[test]
    fn two_packed_inputs_decline_without_block_scaled_instruction() {
        let h100 = devices::offering_mma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let problem = two_nvfp4_problem();
        let last_arrival = HypercubeLastArrivalMatmulRoutine::settings(&h100);
        assert!(
            !last_arrival.is_empty(),
            "a device whose cubes meet lists hypercube settings"
        );
        for settings in last_arrival {
            let err = HypercubeLastArrivalMatmulRoutine::prepare(&h100, &problem, &settings)
                .expect_err("H100 has no block-scaled instruction for two NVFP4 inputs");
            assert!(!err.is_broken(), "last arrival at {settings}: {err:?}");
        }
    }

    /// Two NVFP4 inputs prepare via `HypercubeLastArrivalMatmulRoutine::block_scaled_settings` on a
    /// device offering the block-scaled instruction.
    #[test]
    fn two_packed_inputs_prepare_with_block_scaled_instruction() {
        let blackwell =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let problem = two_nvfp4_problem();
        let block_scaled = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&blackwell);
        assert!(
            !block_scaled.is_empty(),
            "Blackwell lists block-scaled hypercube settings"
        );
        assert!(
            block_scaled.iter().any(|settings| {
                HypercubeLastArrivalMatmulRoutine::prepare(&blackwell, &problem, settings).is_ok()
            }),
            "at least one block-scaled hypercube setting prepares two NVFP4 inputs on Blackwell"
        );
    }

    /// A device whose cubes meet, offering the `f16` instruction the packed settings contract on.
    fn meeting_device() -> Hardware {
        devices::offering_mma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        )
    }

    /// Every packed setting of last arrival that prepares `problem` on `hw`, with what it
    /// prepares.
    fn prepared(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Vec<(
        <HypercubeLastArrivalMatmulRoutine as Routine>::Settings,
        <HypercubeLastArrivalMatmulRoutine as Routine>::Blueprint,
        Grid,
    )> {
        let problem = problem
            .clone()
            .with_workspace(crate::kernels::MatmulWorkspaceCapacity::UNBOUNDED);
        HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
            .into_iter()
            .filter_map(|settings| {
                let (blueprint, grid) =
                    HypercubeLastArrivalMatmulRoutine::prepare(hw, &problem, &settings).ok()?;
                Some((settings, blueprint, grid))
            })
            .collect()
    }

    /// Against a packed rhs the cubes sharing a box each walk whole blocks of `K`: every setting
    /// that prepares cuts whole steps, its cube box spans whole blocks along `KI`, and a cube's
    /// run of the walk keeps those blocks whole, steps whole stages along `KB`, and the runs
    /// cover every tile's blocks. At a prompt's rows some setting prepares on every scheme whose
    /// scales group `K`, and none on one whose scales group `n`.
    #[test]
    fn cubes_sharing_a_box_walk_whole_blocks() {
        let hw = meeting_device();
        assert!(
            !HypercubeLastArrivalMatmulRoutine::packed_settings(&hw).is_empty(),
            "a device whose cubes meet lists packed settings"
        );
        let (kb, ki) = blocked(K);
        for m in [128, 300] {
            for (name, problem) in problems(m) {
                let block = problem.inputs.rhs.operand.grouping(K, problem.k);
                let prepared = prepared(&hw, &problem);
                for (settings, blueprint, grid) in &prepared {
                    let partitioning = &blueprint.partitioning;
                    let cube_space = partitioning.cube_space();
                    let cube = &cube_space.space;
                    assert!(
                        whole_regions(vector_region(&hw, &problem).space(), cube),
                        "{name} at {settings}: {cube_space:?}"
                    );
                    assert_eq!(
                        blueprint.microkernel.cube().stage(&cube_space),
                        partitioning.stage(),
                        "{name} at {settings}"
                    );
                    assert_eq!(
                        Some(cube.extent(ki)),
                        block,
                        "{name} at {settings}: a cube's share cuts a block"
                    );
                    let cubes = grid.cubes().expect("a static grid") as usize;
                    let run = HypercubeLastArrivalMatmulRoutine::one_run(partitioning, cubes)
                        .cube_space()
                        .space;
                    let (boxes_m, boxes_n) = partitioning.cubes();
                    assert_eq!(
                        run.extent(ki),
                        cube.extent(ki),
                        "{name} at {settings}: a run keeps whole blocks"
                    );
                    assert!(
                        run.extent(kb)
                            .is_multiple_of(partitioning.stage().extent(kb)),
                        "{name} at {settings}: a run steps whole stages"
                    );
                    assert!(
                        run.extent(kb) * cubes >= boxes_m * boxes_n * cube.extent(kb),
                        "{name} at {settings}: the runs cover every tile's blocks"
                    );
                }
                // Scales grouping `n` are not staged a block of `K` at a time, by any cube.
                assert_eq!(
                    !prepared.is_empty(),
                    block.is_some(),
                    "{name}, {m} rows: {} settings prepared",
                    prepared.len()
                );
            }
        }
    }

    /// Against a packed rhs every setting that prepares estimates each cube reading its box of
    /// the carry the cubes meet at and writing it back, in the sum's element, in runs of its
    /// planes' tile edge along the output's columns.
    #[test]
    fn a_cube_sharing_a_box_counts_its_carry() {
        let hw = meeting_device();
        let mut checked = 0;
        for m in [128, 300] {
            for (name, problem) in problems(m) {
                for (settings, blueprint, grid) in prepared(&hw, &problem) {
                    checked += 1;
                    let mut estimate = KernelEstimate::from(&grid);
                    HypercubeLastArrivalMatmulRoutine::estimate(
                        &problem,
                        &blueprint,
                        &grid,
                        &mut estimate,
                    );
                    let staging = estimate.staging.expect("a staged cube's estimate stages");
                    let item =
                        MatmulView::new(&problem, HypercubeLastArrivalMatmulRoutine::ROWS_KIND)
                            .expect(MatmulView::PREPARED)
                            .work_item();
                    let sum = item.sum.size();
                    let plane = &blueprint.microkernel.cube().plane();
                    let partials_bytes = HypercubeLastArrivalMatmulRoutine::workspace_bytes(
                        &hw, &problem, &settings,
                    )
                    .expect("prepared setting reports workspace bytes")
                    .partials_bytes;
                    let carry = GlobalStream {
                        bytes: (blueprint.partitioning.cells() * sum) as u64,
                        run_bytes: plane.tile_extent(item.dimensions.n) * sum,
                        operand_bytes: Some(partials_bytes),
                    };
                    assert_eq!(
                        staging.reads.last(),
                        Some(&carry),
                        "{name} at {settings}: a cube reads its box of the carry"
                    );
                    assert_eq!(
                        staging.writes.last(),
                        Some(&carry),
                        "{name} at {settings}: a cube writes its box of the carry back"
                    );
                }
            }
        }
        assert!(checked > 0, "some packed setting prepares");
    }
}

/// Every storage-tiled packed plan a routine admits binds without hitting
/// `Decline::CheckedInsideStorageTile` (wrapped in `Decline::Broken`).
mod storage_tiled_binds {
    use super::*;
    use crate::kernels::dense::routines::composition::machines;
    use crate::kernels::tensor::{PlainTensor, StoredTensor, StoredTiles};
    use crate::kernels::{
        CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine,
        CubeStagedRegistersMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
        CubeStagedWgmmaMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
        HypercubeShuffleLastArrivalMatmulRoutine, MatmulDequantizeBinding, MatmulRoutine,
        MatmulTensors, MatmulWorkspaceCapacity, PlaneDequantizeMatmulRoutine,
        PlaneShuffleMatmulRoutine,
    };
    use crate::tiled::storage::{StoredValues, stored_tile, tile_order_on};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::launch::Decline;
    use cubecl::zspace::metadata::Metadata;
    use cubek_microkernel::matmul::{MatmulOperand, MatmulRowsKind};
    use cubek_std::routine::{Grid, Routine};
    use cubek_test_utils::{TestOutcome, ValidationResult, client};

    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);

    /// The test device's client where it runs `bf16`, the element every weight here is read in, and
    /// a reported skip elsewhere: admission refuses the tensors before any plan is prepared.
    fn bf16_client() -> Option<cubecl::client::Client> {
        let client = client();
        if PlainTensor::elem_runs_on(&client, BF16) {
            return Some(client);
        }
        TestOutcome::Validated(ValidationResult::Skipped(
            "the device does not compute in bf16 and store it in a buffer".to_string(),
        ))
        .enforce();
        None
    }

    fn meta_span(meta: &Metadata) -> usize {
        meta.shape
            .iter()
            .zip(meta.strides.iter())
            .map(|(&s, &st)| s.saturating_sub(1) * st)
            .sum::<usize>()
            + 1
    }

    fn zeros(c: &cubecl::client::Client, shape: &[usize], elem: ElemType) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(c, shape.to_vec(), elem))
    }

    fn is_broken_storage_tile(decline: &Decline) -> bool {
        match decline {
            Decline::CheckedInsideStorageTile { .. } => true,
            Decline::Broken {
                cause: Some(inner), ..
            } => is_broken_storage_tile(inner),
            _ => false,
        }
    }

    fn rdna4_with_bf16() -> Hardware {
        let bf16_shapes = [16, 32].map(|k| cubecl::features::MmaConfig {
            a_type: BF16,
            b_type: BF16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k,
        });
        devices::offering_mma(
            devices::offering_cmma(
                devices::without_matrix_instructions(devices::rdna4()),
                bf16_shapes,
            ),
            bf16_shapes,
        )
    }

    #[test]
    fn every_prepared_tiled_plan_binds_without_storage_tile_error() {
        let Some(c) = bf16_client() else {
            return;
        };
        let all_machines = machines();
        let mut target_machines: Vec<(&'static str, Hardware)> = all_machines
            .into_iter()
            .filter(|(name, _)| matches!(*name, "rtx-pro-6000"))
            .collect();
        target_machines.push(("rdna4", rdna4_with_bf16()));
        let schemes = [
            ("nvfp4", QuantValue::E2M1, 16u8, ScaleDtype::UE4M3, true),
            ("mxfp4", QuantValue::E2M1, 32u8, ScaleDtype::UE8M0, false),
            ("mxfp8", QuantValue::E4M3, 32u8, ScaleDtype::UE8M0, false),
        ];
        // Non-power-of-two column extents (including 4224 = 33 * 128, 2112 = 33 * 64, 704 = 11 * 64)
        // alongside a 256-aligned control (4096).
        let shapes: [(usize, usize); 6] = [
            (192, 256),
            (704, 2816),
            (2112, 2816),
            (4096, 2304),
            (4224, 2304),
            (4224, 2816),
        ];
        let mut checked = 0usize;
        let mut declined_storage_tile = 0usize;
        let mut other_declines = std::collections::BTreeMap::<String, usize>::new();
        let mut broken = Vec::new();
        for (mname, hw) in &target_machines {
            let load_words = hw.load_values(U32);
            for &(sname, value, block, scale, has_global) in &schemes {
                let col_scheme = scheme(value, K, block, scale);
                let row_block = BlockScale::per_block([block], scale);
                let row_scheme = QuantScheme::default()
                    .with_value(value)
                    .with_store(QuantStore::PackedU32(0));
                let row_scheme = match has_global {
                    true => {
                        row_scheme.with_levels([row_block, BlockScale::per_tensor(ScaleDtype::F32)])
                    }
                    false => row_scheme.with_levels([row_block]),
                };
                let mut orders_spec: Vec<(&'static str, TileWords, (usize, usize))> = vec![
                    ("rbr-64x8", TileWords::RowByRow, (64, 8)),
                    ("rbr-128x8", TileWords::RowByRow, (128, 8)),
                    ("rbr-128x16", TileWords::RowByRow, (128, 16)),
                    ("rbr-256x16", TileWords::RowByRow, (256, 16)),
                    ("bbb-64x8", TileWords::BlockByBlock, (64, 8)),
                    ("bbb-128x8", TileWords::BlockByBlock, (128, 8)),
                    ("bbb-128x16", TileWords::BlockByBlock, (128, 16)),
                ];
                if let Some(tile) = stored_tile(
                    hw,
                    MatmulOperand::Rhs,
                    StoredValues::Packed(col_scheme),
                    BF16,
                ) {
                    let (tk, tn) = (tile.extent(K), tile.extent(N));
                    eprintln!("device tile {mname} {sname}: {tk}x{tn}");
                    orders_spec.push(("dev-rbr", TileWords::RowByRow, (tk, tn)));
                    orders_spec.push(("dev-bbb", TileWords::BlockByBlock, (tk, tn)));
                }
                for &(olabel, tw, (tile_k, tile_n)) in &orders_spec {
                    let Some(base_order) = TileOrder::laid(&col_scheme, tw, (tile_k, tile_n))
                    else {
                        continue;
                    };
                    for &(n, k) in &shapes {
                        if !k.is_multiple_of(tile_k) || !n.is_multiple_of(tile_n) {
                            continue;
                        }
                        let order = if olabel.starts_with("dev-") {
                            tile_order_on(hw, &col_scheme, (tile_k, tile_n), (k, n))
                                .unwrap_or_else(|| base_order.for_matrix(k, n))
                        } else {
                            base_order.for_matrix(k, n)
                        };
                        let val_meta = order.kernel_values_read(k, (N, n), load_words);
                        let words_len = meta_span(&val_meta).max(n * k / row_scheme.num_quants());
                        let scale_block = block as usize;
                        let scale_len = order
                            .kernel_scales_read(k, (N, n), 1)
                            .map(|m| meta_span(&m))
                            .unwrap_or(0)
                            .max(n * (k / scale_block) / 4);
                        let rhs = StoredTensor::new(
                            zeros(&c, &[words_len], U32),
                            zeros(&c, &[scale_len], U32),
                            has_global.then(|| zeros(&c, &[1, 1], U32)),
                            row_scheme,
                            K,
                            Some(StoredTiles {
                                order,
                                across: N,
                                words: load_words,
                            }),
                            [(N, n), (K, k)],
                        );
                        // Also check PlaneDequantizeMatmulRoutine on this rhs.
                        let deq_lhs = StoredTensor::plain(zeros(&c, &[1, k], BF16));
                        if let Ok(deq_tensors) =
                            MatmulTensors::new(&c, deq_lhs, rhs.clone(), MatmulRowsKind::Whole)
                        {
                            let deq_prob = deq_tensors.problem();
                            for settings in PlaneDequantizeMatmulRoutine::settings(hw) {
                                if let Ok((bp, mut grid)) =
                                    PlaneDequantizeMatmulRoutine::prepare(hw, &deq_prob, &settings)
                                {
                                    grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                                    grid.shared_memory = 0;
                                    checked += 1;
                                    let out = zeros(&c, &[n, k], BF16);
                                    let res = grid
                                        .launcher(&c, || {
                                            (
                                                bp.partitioning.kernel(),
                                                bp.partitioning.space().clone(),
                                            )
                                        })
                                        .and_then(|l| {
                                            MatmulDequantizeBinding::new(
                                                &rhs,
                                                &out,
                                                l,
                                                bp.widths.rhs,
                                            )
                                            .map(|_| ())
                                        });
                                    if let Err(decline) = res
                                        && is_broken_storage_tile(&decline)
                                    {
                                        broken.push(format!(
                                            "{mname} {sname} {olabel} ({tile_k}x{tile_n}) n={n} k={k} plane-dequantize {settings}: {decline}"
                                        ));
                                    }
                                }
                            }
                        }
                        for m in [1usize, 16, 2048] {
                            let lhs = StoredTensor::plain(zeros(&c, &[m, k], BF16));
                            macro_rules! check_routine {
                                ($rname:expr, $routine:ty, $settings:expr) => {
                                    if let Ok(tensors) =
                                        MatmulTensors::new(&c, lhs.clone(), rhs.clone(), <$routine as MatmulRoutine<_, _>>::ROWS_KIND)
                                    {
                                        let problem = tensors
                                            .problem()
                                            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
                                        for settings in $settings {
                                            let (blueprint, mut grid) =
                                                match <$routine as Routine>::prepare(hw, &problem, &settings) {
                                                    Ok(pair) => pair,
                                                    Err(decline) if decline == crate::kernels::MATMUL_STORAGE_TILE_OVERHANGS => {
                                                        declined_storage_tile += 1;
                                                        continue;
                                                    }
                                                    Err(_) => continue,
                                                };
                                            grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                                            grid.shared_memory = 0;
                                            checked += 1;
                                            if let Err(decline) = tensors.bind(&blueprint, &grid) {
                                                if is_broken_storage_tile(&decline) {
                                                    broken.push(format!(
                                                        "{mname} {sname} {olabel} ({tile_k}x{tile_n} {:?}) m={m} n={n} k={k} {} {settings}: {decline}",
                                                        order.words(),
                                                        $rname
                                                    ));
                                                } else {
                                                    *other_declines.entry(format!("{decline}")).or_default() += 1;
                                                }
                                            }
                                        }
                                    }
                                };
                            }
                            check_routine!(
                                "cube-staged",
                                CubeStagedMatmulRoutine,
                                CubeStagedMatmulRoutine::packed_settings(hw)
                                    .into_iter()
                                    .chain(CubeStagedMatmulRoutine::packed_one_step_settings())
                                    .chain(CubeStagedMatmulRoutine::block_scaled_settings(hw))
                            );
                            check_routine!(
                                "cube-staged-filler",
                                CubeStagedFillerMatmulRoutine,
                                CubeStagedFillerMatmulRoutine::packed_settings(hw)
                            );
                            check_routine!(
                                "cube-staged-tma-stored",
                                CubeStagedTmaStoredMatmulRoutine,
                                CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                            );
                            check_routine!(
                                "cube-staged-registers",
                                CubeStagedRegistersMatmulRoutine,
                                CubeStagedRegistersMatmulRoutine::packed_settings(hw)
                            );
                            check_routine!(
                                "cube-shuffle",
                                CubeShuffleMatmulRoutine,
                                CubeShuffleMatmulRoutine::packed_settings(hw)
                            );
                            check_routine!(
                                "plane-shuffle",
                                PlaneShuffleMatmulRoutine,
                                PlaneShuffleMatmulRoutine::packed_settings(hw)
                            );
                            check_routine!(
                                "hypercube-last-arrival",
                                HypercubeLastArrivalMatmulRoutine,
                                HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                                    .into_iter()
                                    .chain(
                                        HypercubeLastArrivalMatmulRoutine::block_scaled_settings(
                                            hw
                                        )
                                    )
                            );
                            check_routine!(
                                "hypercube-shuffle-last-arrival",
                                HypercubeShuffleLastArrivalMatmulRoutine,
                                HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hw)
                            );
                            let _ = (
                                CubeStagedWgmmaMatmulRoutine,
                                core::marker::PhantomData::<Grid>,
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "storage_tiled_binds: checked={checked}, declined_storage_tile={declined_storage_tile}, broken={}",
            broken.len()
        );
        for (k, v) in other_declines.iter().take(10) {
            eprintln!("  other ({v}x): {k}");
        }
        assert!(checked > 0, "expected at least one prepared tiled plan");
        assert!(
            declined_storage_tile > 0,
            "expected at least one plan cleanly declined for overhanging storage tile"
        );
        let mut hist = std::collections::BTreeMap::<String, usize>::new();
        for b in &broken {
            let key: Vec<&str> = b.split_whitespace().take(6).collect();
            let lvl = b
                .split("level ")
                .nth(1)
                .and_then(|s| s.split(',').next())
                .unwrap_or("?");
            *hist
                .entry(format!("{} level={lvl}", key.join(" ")))
                .or_default() += 1;
        }
        let summary: Vec<String> = hist
            .into_iter()
            .map(|(k, v)| format!("{v:4}x {k}"))
            .collect();
        assert!(
            broken.is_empty(),
            "{} broken:\n{}",
            broken.len(),
            summary.join("\n")
        );
    }

    /// On RDNA4, an NVFP4 `[64, 16]` `RowByRow` staggered weight at `n = 4224, k = 2304` (which is
    /// not a multiple of 256-column cube boxes) cleanly declines overhanging `CubeStaged` and
    /// `HypercubeLastArrival` plans with `MATMUL_STORAGE_TILE_OVERHANGS` instead of admitting them
    /// and failing at bind time with `Decline::CheckedInsideStorageTile`; `n = 4096` (a multiple
    /// of 256) suffers zero such declines and keeps binding cleanly.
    #[test]
    fn rdna4_overhanging_storage_tile_declines_cleanly() {
        let Some(c) = bf16_client() else {
            return;
        };
        let hw = rdna4_with_bf16();
        assert_overhanging_nvfp4_declines(&c, &hw, "rdna4-model", 64, 16);
        let live = Hardware::from_client(&c);
        let col_scheme = scheme(QuantValue::E2M1, K, 16, ScaleDtype::UE4M3);
        if let Some(tile) = stored_tile(
            &live,
            MatmulOperand::Rhs,
            StoredValues::Packed(col_scheme),
            BF16,
        ) {
            let (tk, tn) = (tile.extent(K), tile.extent(N));
            if 2304usize.is_multiple_of(tk)
                && 4224usize.is_multiple_of(tn)
                && 4096usize.is_multiple_of(tn)
            {
                assert_overhanging_nvfp4_declines(&c, &live, "live-device", tk, tn);
            }
        }
    }

    fn assert_overhanging_nvfp4_declines(
        c: &cubecl::client::Client,
        hw: &Hardware,
        label: &str,
        tile_k: usize,
        tile_n: usize,
    ) {
        let load_words = hw.load_values(U32);
        let col_scheme = scheme(QuantValue::E2M1, K, 16, ScaleDtype::UE4M3);
        let row_scheme = tile_order::nvfp4_row_scheme();
        let k = 2304usize;
        let m = 64usize;
        let run_shape = |n: usize| -> (usize, usize, usize, usize) {
            let order =
                tile_order_on(hw, &col_scheme, (tile_k, tile_n), (k, n)).expect("NVFP4 tile order");
            let val_meta = order.kernel_values_read(k, (N, n), load_words);
            let words_len = meta_span(&val_meta).max(n * k / row_scheme.num_quants());
            let scale_len = order
                .kernel_scales_read(k, (N, n), 1)
                .map(|m| meta_span(&m))
                .unwrap_or(0)
                .max(n * (k / 16) / 4);
            let rhs = StoredTensor::new(
                zeros(c, &[words_len], U32),
                zeros(c, &[scale_len], U32),
                Some(zeros(c, &[1, 1], U32)),
                row_scheme,
                K,
                Some(StoredTiles {
                    order,
                    across: N,
                    words: load_words,
                }),
                [(N, n), (K, k)],
            );
            let lhs = StoredTensor::plain(zeros(c, &[m, k], BF16));
            let tensors = MatmulTensors::new(c, lhs, rhs, MatmulRowsKind::Tiled)
                .expect("admitted tiled matmul");
            let problem = tensors
                .problem()
                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let (mut staged_ok, mut staged_declined, mut hc_declined, mut broken_count) =
                (0usize, 0usize, 0usize, 0usize);
            for settings in CubeStagedMatmulRoutine::packed_settings(hw) {
                match CubeStagedMatmulRoutine::prepare(hw, &problem, &settings) {
                    Ok((bp, mut grid)) => {
                        staged_ok += 1;
                        grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                        grid.shared_memory = 0;
                        if let Err(d) = tensors.bind(&bp, &grid)
                            && is_broken_storage_tile(&d)
                        {
                            broken_count += 1;
                        }
                    }
                    Err(d) if d == crate::kernels::MATMUL_STORAGE_TILE_OVERHANGS => {
                        staged_declined += 1;
                    }
                    Err(_) => {}
                }
            }
            for settings in HypercubeLastArrivalMatmulRoutine::packed_settings(hw) {
                match HypercubeLastArrivalMatmulRoutine::prepare(hw, &problem, &settings) {
                    Ok((bp, mut grid)) => {
                        grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                        grid.shared_memory = 0;
                        if let Err(d) = tensors.bind(&bp, &grid)
                            && is_broken_storage_tile(&d)
                        {
                            broken_count += 1;
                        }
                    }
                    Err(d) if d == crate::kernels::MATMUL_STORAGE_TILE_OVERHANGS => {
                        hc_declined += 1;
                    }
                    Err(_) => {}
                }
            }
            (staged_ok, staged_declined, hc_declined, broken_count)
        };
        let (ov_ok, ov_staged_dec, ov_hc_dec, ov_broken) = run_shape(4224);
        eprintln!(
            "{label} ({tile_k}x{tile_n}) n=4224: staged_ok={ov_ok} staged_dec={ov_staged_dec} hc_dec={ov_hc_dec} broken={ov_broken}"
        );
        assert!(
            ov_ok > 0,
            "{label}: non-overhanging candidates still serve n=4224"
        );
        if label == "rdna4-model" {
            assert!(
                ov_staged_dec > 0 && ov_hc_dec > 0,
                "{label}: expected MATMUL_STORAGE_TILE_OVERHANGS declines on n=4224, got staged={ov_staged_dec} hc={ov_hc_dec}"
            );
        }
        assert_eq!(
            ov_broken, 0,
            "{label}: no admitted n=4224 plan may fail at bind"
        );

        let (ex_ok, ex_staged_dec, ex_hc_dec, ex_broken) = run_shape(4096);
        eprintln!(
            "{label} ({tile_k}x{tile_n}) n=4096: staged_ok={ex_ok} staged_dec={ex_staged_dec} hc_dec={ex_hc_dec} broken={ex_broken}"
        );
        assert!(ex_ok > 0, "{label}: n=4096 is served");
        assert_eq!(
            (ex_staged_dec, ex_hc_dec),
            (0, 0),
            "{label}: non-overhanging n=4096 must not decline for storage-tile overhang"
        );
        assert_eq!(
            ex_broken, 0,
            "{label}: no admitted n=4096 plan may fail at bind"
        );
    }
}
