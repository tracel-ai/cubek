//! Cross-routine contract parity tests: packed read-width limits, split-K scale loading,
//! hypercube whole-block walks, and storage-tiled descriptor binding.

use crate::kernels::tensor::{PlainTensor, StoredTensor, StoredTiles};
use crate::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedMatmulRoutineSettings, CubeStagedRegistersMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings,
    HypercubeShuffleLastArrivalMatmulRoutineSettings, LoadingSchedule,
    MATMUL_STORAGE_TILE_OVERHANGS, MatmulDequantizeBinding, MatmulDequantizeProblem,
    MatmulDequantizer, MatmulPrepared, MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors,
    MatmulWorkspaceCapacity, PlaneDequantizeMatmulRoutineSettings,
    PlaneShuffleMatmulRoutineSettings,
};
use crate::tiled::storage::{StoredValues, stored_tile, tile_order_on};
use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, VectorRegion};
use cubecl::zspace::metadata::Metadata;
use cubek_compose::{
    ContractMicrokernel, MicrokernelNode, PLANE_SHUFFLE_PACKED_ROWS_WIDER_THAN_OUTPUT,
};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N, blocked};
use cubek_std::{Hardware, devices};
use cubek_test_utils::{TestOutcome, ValidationResult, client};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const U32: ElemType = ElemType::UInt(UIntKind::U32);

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

fn problems(m: usize) -> Vec<(&'static str, MatmulRoutineProblem)> {
    let in_rows = |scheme: QuantScheme, dimension: Dimension| {
        let operand =
            Operand::of_scheme(&scheme, dimension, [K, N]).expect("one dimension a block");
        problem(m, scheme, operand)
    };
    let nvfp4 = tile_order::nvfp4_scheme();
    let words = devices::m2_pro().load_values(U32);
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

fn vector_region(hw: &Hardware, problem: &MatmulRoutineProblem) -> VectorRegion {
    let operands = problem.inputs.map(|_, input| input.operand);
    operands.vector_region(hw, &problem.elements)
}

#[test]
fn a_read_along_n_wider_than_the_output_is_declined() {
    let hw = devices::m2_pro();
    let reads_past_output = |name: &str, settings: &PlaneShuffleMatmulRoutineSettings| {
        name == "q4 along n" || (name == "q8 along n" && settings.microkernel.by_block)
    };
    let mut declined_count = 0usize;
    let mut prepared_count = 0usize;
    for (name, problem) in problems(1) {
        for settings in PlaneShuffleMatmulRoutineSettings::packed_list(&hw) {
            let prepared = MatmulPrepared::prepare(&hw, &problem, settings.into());
            if reads_past_output(name, &settings) {
                match prepared {
                    Err(decline) if decline == PLANE_SHUFFLE_PACKED_ROWS_WIDER_THAN_OUTPUT => {
                        declined_count += 1;
                    }
                    Err(decline) => {
                        assert!(!decline.is_broken(), "{name} at {settings}: {decline:?}")
                    }
                    Ok(_) => panic!("{name} at {settings} must not prepare past output width"),
                }
            } else if prepared.is_ok() {
                prepared_count += 1;
            }
        }
    }
    assert!(
        declined_count > 0,
        "expected packed reads wider than output to decline by name"
    );
    assert!(
        prepared_count > 0,
        "expected non-widening packed settings to prepare"
    );
}

#[test]
fn the_split_k_reads_every_scale_alone() {
    let hw = devices::m2_pro();
    let settings = LoadingSchedule::SPLIT_K.settings();
    for (name, problem) in problems(1) {
        let prepared = MatmulPrepared::prepare(&hw, &problem, settings.into());
        assert_eq!(
            prepared.is_ok(),
            !name.ends_with("along n"),
            "{name}: {prepared:?}"
        );
    }
}

#[test]
fn cubes_sharing_a_box_walk_whole_blocks() {
    let hw = devices::offering_cmma(
        devices::without_matrix_instructions(devices::strix_halo()),
        [MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 16,
        }],
    );
    let settings_list = HypercubeLastArrivalMatmulRoutineSettings::packed_list(&hw);
    assert!(
        !settings_list.is_empty(),
        "a device whose cubes meet lists packed settings"
    );
    let (_kb, ki) = blocked(K);
    for m in [128, 300] {
        for (name, base_problem) in problems(m) {
            let problem = base_problem.with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
            let block = problem.inputs.rhs.operand.grouping(K, problem.k);
            let mut prepared_count = 0usize;
            for &settings in &settings_list {
                let Ok(prepared) = MatmulPrepared::prepare(&hw, &problem, settings.into()) else {
                    continue;
                };
                prepared_count += 1;
                let launch = prepared.prepared_launch();
                let meta = launch.contract_meta().expect("contract meta");
                let region = vector_region(&hw, &problem);
                let reg_space = region.space();
                assert!(
                    meta.box_row_count.is_multiple_of(reg_space.along(M))
                        && meta.box_col_count.is_multiple_of(reg_space.along(N))
                        && meta.box_k_count.is_multiple_of(reg_space.along(K)),
                    "{name} at {settings}: cube box ({}x{}x{}) must be whole vector regions",
                    meta.box_row_count,
                    meta.box_col_count,
                    meta.box_k_count
                );
                assert_eq!(
                    Some(launch.concrete_space().extent(ki)),
                    block,
                    "{name} at {settings}: a cube's share cuts a block"
                );
                assert!(matches!(
                    launch.blueprint().node_at(0),
                    Some(MicrokernelNode::Contract(
                        ContractMicrokernel::HypercubeStaged(_)
                    ))
                ));
                assert!(
                    launch.grid().cubes().is_some(),
                    "{name} at {settings}: static grid"
                );
            }
            assert_eq!(
                prepared_count > 0,
                block.is_some(),
                "{name}, {m} rows: {prepared_count} settings prepared"
            );
        }
    }
}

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

fn empty(c: &cubecl::client::Client, shape: &[usize], elem: ElemType) -> PlainTensor {
    PlainTensor::from_handle(TensorHandle::empty(c, shape.to_vec(), elem))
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
    let bf16_shapes = [16, 32].map(|k| MmaConfig {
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

fn tiled_routine_settings(hw: &Hardware) -> Vec<MatmulRoutineSettings> {
    let mut seen = std::collections::HashSet::new();
    CubeStagedMatmulRoutineSettings::packed_list(hw)
        .into_iter()
        .chain(CubeStagedMatmulRoutineSettings::packed_one_step_list())
        .chain(CubeStagedMatmulRoutineSettings::block_scaled_list(hw))
        .map(MatmulRoutineSettings::from)
        .chain(
            CubeStagedFillerMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            CubeStagedTmaStoredMatmulRoutineSettings::block_scaled_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            CubeStagedRegistersMatmulRoutineSettings::list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            CubeShuffleMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            PlaneShuffleMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            HypercubeLastArrivalMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .chain(HypercubeLastArrivalMatmulRoutineSettings::block_scaled_list(hw))
                .map(MatmulRoutineSettings::from),
        )
        .chain(
            HypercubeShuffleLastArrivalMatmulRoutineSettings::packed_list(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        )
        .filter(|settings| seen.insert(*settings))
        .collect()
}

#[test]
fn every_prepared_tiled_plan_binds_without_storage_tile_error() {
    let Some(c) = bf16_client() else {
        return;
    };
    let target_machines: [(&'static str, Hardware); 2] = [
        ("rtx-pro-6000", devices::rtx_pro_6000()),
        ("rdna4", rdna4_with_bf16()),
    ];
    let schemes = [
        ("nvfp4", QuantValue::E2M1, 16u8, ScaleDtype::UE4M3, true),
        ("mxfp4", QuantValue::E2M1, 32u8, ScaleDtype::UE8M0, false),
        ("mxfp8", QuantValue::E4M3, 32u8, ScaleDtype::UE8M0, false),
    ];
    let shapes: [(usize, usize); 6] = [
        (192, 256),
        (704, 2816),
        (2112, 2816),
        (4096, 2304),
        (4224, 2304),
        (4224, 2816),
    ];
    let per_machine: Vec<(
        &'static str,
        &Hardware,
        Vec<MatmulRoutineSettings>,
        Vec<PlaneDequantizeMatmulRoutineSettings>,
    )> = target_machines
        .iter()
        .map(|(mname, hw)| {
            (
                *mname,
                hw,
                tiled_routine_settings(hw),
                PlaneDequantizeMatmulRoutineSettings::list(hw),
            )
        })
        .collect();
    let mut tasks = Vec::new();
    for (machine_idx, &(_, hw, ..)) in per_machine.iter().enumerate() {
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
                orders_spec.push(("dev-rbr", TileWords::RowByRow, (tk, tn)));
                orders_spec.push(("dev-bbb", TileWords::BlockByBlock, (tk, tn)));
            }
            let mut seen_orders = std::collections::HashSet::new();
            for &(olabel, tw, (tile_k, tile_n)) in &orders_spec {
                let Some(base_order) = TileOrder::laid(&col_scheme, tw, (tile_k, tile_n)) else {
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
                    if seen_orders.insert((order, n, k)) {
                        tasks.push((
                            machine_idx,
                            sname,
                            block,
                            has_global,
                            row_scheme,
                            olabel,
                            tile_k,
                            tile_n,
                            order,
                            n,
                            k,
                        ));
                    }
                }
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(tasks.len().max(1));
    let results: Vec<(usize, usize, Vec<String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                let c = c.clone();
                let tasks = &tasks;
                let per_machine = &per_machine;
                let next = &next;
                scope.spawn(move || {
                    let mut checked = 0usize;
                    let mut declined_storage_tile = 0usize;
                    let mut broken = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(
                            machine_idx,
                            sname,
                            block,
                            has_global,
                            row_scheme,
                            olabel,
                            tile_k,
                            tile_n,
                            order,
                            n,
                            k,
                        )) = tasks.get(idx)
                        else {
                            break;
                        };
                        let (mname, hw, ref all_settings, ref deq_settings) =
                            per_machine[machine_idx];
                        let load_words = hw.load_values(U32);
                        let val_meta = order.kernel_values_read(k, (N, n), load_words);
                        let words_len = meta_span(&val_meta).max(n * k / row_scheme.num_quants());
                        let scale_block = block as usize;
                        let scale_len = order
                            .kernel_scales_read(k, (N, n), 1)
                            .map(|m| meta_span(&m))
                            .unwrap_or(0)
                            .max(n * (k / scale_block) / 4);
                        let rhs = StoredTensor::new(
                            empty(&c, &[words_len], U32),
                            empty(&c, &[scale_len], U32),
                            has_global.then(|| empty(&c, &[1, 1], U32)),
                            row_scheme,
                            K,
                            Some(StoredTiles {
                                order,
                                across: N,
                                words: load_words,
                            }),
                            [(N, n), (K, k)],
                        );
                        let deq_lhs = StoredTensor::plain(empty(&c, &[1, k], BF16));
                        if let Ok(deq_tensors) =
                            MatmulTensors::new(&c, deq_lhs, rhs.clone(), MatmulRowsKind::Whole)
                            && let Ok(deq_prob) =
                                MatmulDequantizeProblem::from_matmul_problem(&deq_tensors.problem())
                        {
                            let out = empty(&c, &[n, k], BF16);
                            for settings in deq_settings {
                                if let Ok(prepared) =
                                    MatmulDequantizer::prepare(hw, &deq_prob, settings)
                                {
                                    let mut grid = prepared.grid().clone();
                                    grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                                    grid.shared_memory = 0;
                                    let rhs_width =
                                        prepared.operand_widths().expect("dequantize widths")[1];
                                    checked += 1;
                                    let res = grid
                                        .launcher(&c, || {
                                            (
                                                prepared.blueprint().partitioning().clone(),
                                                prepared.concrete_space().clone(),
                                            )
                                        })
                                        .and_then(|l| {
                                            MatmulDequantizeBinding::new(&rhs, &out, l, rhs_width)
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
                            let lhs = StoredTensor::plain(empty(&c, &[m, k], BF16));
                            let Ok(tensors) =
                                MatmulTensors::new(&c, lhs, rhs.clone(), MatmulRowsKind::Whole)
                            else {
                                continue;
                            };
                            let problem = tensors
                                .problem()
                                .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
                            for &settings in all_settings {
                                let prepared =
                                    match MatmulPrepared::prepare(hw, &problem, settings) {
                                        Ok(p) => p,
                                        Err(decline)
                                            if decline == MATMUL_STORAGE_TILE_OVERHANGS =>
                                        {
                                            declined_storage_tile += 1;
                                            continue;
                                        }
                                        Err(_) => continue,
                                    };
                                let mut grid = prepared.grid().clone();
                                grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                                grid.shared_memory = 0;
                                checked += 1;
                                if let Err(decline) = tensors
                                    .bind_prepared_with_grid(prepared.prepared_launch(), &grid)
                                    && is_broken_storage_tile(&decline)
                                {
                                    broken.push(format!(
                                        "{mname} {sname} {olabel} ({tile_k}x{tile_n} {:?}) m={m} n={n} k={k} {settings}: {decline}",
                                        order.words()
                                    ));
                                }
                            }
                        }
                    }
                    (checked, declined_storage_tile, broken)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    let checked: usize = results.iter().map(|(c, ..)| *c).sum();
    let declined_storage_tile: usize = results.iter().map(|(_, d, _)| *d).sum();
    let broken: Vec<String> = results.into_iter().flat_map(|(.., b)| b).collect();
    assert!(checked > 0, "expected at least one prepared tiled plan");
    assert!(
        declined_storage_tile > 0,
        "expected at least one plan cleanly declined for overhanging storage tile"
    );
    assert!(
        broken.is_empty(),
        "{} broken:\n{}",
        broken.len(),
        broken.join("\n")
    );
}
