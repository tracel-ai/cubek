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
    use crate::kernels::PlaneShuffleMatmulRoutine;
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// Every setting's unit box and cube box are whole steps, at one row and at eight.
    #[test]
    fn every_box_is_whole_regions() {
        let hw = devices::m2_pro();
        for m in [1, 8] {
            for (name, problem) in problems(m) {
                for settings in PlaneShuffleMatmulRoutine::indexed_packed_settings(&hw) {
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
            devices::m2_pro(),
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
        let mma_alone = devices::offering_mma(devices::strix_halo(), [f16_into_f32(16, 8, 16)]);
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
            devices::m2_pro(),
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
        let blackwell = devices::offering_nvfp4(devices::rtx_pro_6000());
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
            devices::h100(),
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
                    let carry = GlobalStream {
                        bytes: (blueprint.partitioning.cells() * sum) as u64,
                        run_bytes: plane.tile_extent(item.dimensions.n) * sum,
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
