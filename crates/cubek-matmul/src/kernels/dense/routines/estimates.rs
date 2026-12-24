//! Every routine's estimate is whole: each part set by its owner, and the cubes performing at
//! least what the problem asks, across both float and packed inputs.

use crate::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedIntegerMatmulRoutine,
    CubeStagedMatmulRoutine, CubeStagedRegistersMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedWgmmaMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
    HypercubeShuffleLastArrivalMatmulRoutine, MatmulRoutine, MatmulRoutineProblem,
    MatmulWorkspaceCapacity, PlaneDequantizeMatmulRoutine, PlaneShuffleMatmulRoutine,
    UnitRegistersMatmulRoutine, UnitWholeKMatmulRoutine,
};
use cubecl::features::{MmaConfig, WgmmaConfig, WgmmaElems};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubek_microkernel::matmul::{MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{EstimatedProblem, Routine};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Strix Halo offering `16×16×16` `f16 -> f32` CMMA.
fn strix_halo() -> Hardware {
    devices::offering_cmma(
        devices::without_matrix_instructions(devices::strix_halo()),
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

/// H100 offering `16×16×16` CMMA, `16×8×16` MMA, and `64×n×16` WGMMA.
fn hopper() -> Hardware {
    let cmma = MmaConfig {
        a_type: F16,
        b_type: F16,
        cd_type: F32,
        m: 16,
        n: 16,
        k: 16,
    };
    let mma = MmaConfig { n: 8, ..cmma };
    let wgmma = WgmmaConfig {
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
    devices::offering_wgmma(
        devices::offering_mma(devices::offering_cmma(devices::bare_h100(), [cmma]), [mma]),
        [wgmma],
    )
}

/// RTX 2060-class GPU (30 CUs, 64 KiB shared memory, warp 32, vector 8, no TMA).
fn rtx2060() -> Hardware {
    let mut hw = devices::h100();
    let topology = devices::topology(&mut hw);
    topology.num_streaming_multiprocessors = Some(30);
    topology.max_shared_memory_size = 64 * 1024;
    topology.max_vector_size = 8;
    topology.num_tensor_cores = None;
    devices::features(&mut hw).tma.clear();
    hw
}

fn assert_estimates_whole<M: MatmulMicrokernel, SM, R: MatmulRoutine<M, SM>>(
    hw: &Hardware,
    settings_list: &[R::Settings],
    problems: &[MatmulRoutineProblem],
) {
    let mut prepared = 0;
    for settings in settings_list {
        for problem in problems {
            let Ok((blueprint, grid)) = R::prepare(hw, problem, settings) else {
                continue;
            };
            prepared += 1;
            let mut estimate = KernelEstimate::from(&grid);
            R::estimate(problem, &blueprint, &grid, &mut estimate);
            let (staging, cubes) = (estimate.staging.as_ref(), estimate.cubes);
            assert!(estimate.work.is_some(), "{settings}: no work");
            let staging = staging.unwrap_or_else(|| panic!("{settings}: no staging"));
            assert!(
                staging.stages > 0 && !staging.reads.is_empty(),
                "{settings}"
            );
            assert!(
                staging
                    .reads
                    .iter()
                    .chain(staging.writes.iter())
                    .all(|stream| stream.operand_bytes.is_some()),
                "{settings}: every stream states its operand bytes"
            );
            let performed = staging.operations * cubes.expect("a static grid") as f64;
            let useful = problem.demand().compute_ops as f64;
            assert!(performed >= useful, "{settings}: {performed} < {useful}");
        }
    }
    assert!(prepared > 0, "no setting of the routine prepares here");
}

#[test]
fn many_rows_routines_estimate_every_setting_whole() {
    let hw = strix_halo();
    let problems = [
        MatmulRoutineProblem::dense(2048, 2048, 6144, F16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED),
        MatmulRoutineProblem::dense(37, 29, 19, F16)
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED),
    ];
    assert_estimates_whole::<_, _, UnitRegistersMatmulRoutine>(
        &hw,
        &UnitRegistersMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, CubeStagedMatmulRoutine>(
        &hw,
        &CubeStagedMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, CubeStagedRegistersMatmulRoutine>(
        &hw,
        &CubeStagedRegistersMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, HypercubeLastArrivalMatmulRoutine>(
        &hw,
        &HypercubeLastArrivalMatmulRoutine::settings(&hw),
        &problems,
    );
}

#[test]
fn tma_staged_routines_estimate_every_setting_whole() {
    let hw = hopper();
    let problems = [
        MatmulRoutineProblem::dense(512, 1024, 512, F16)
            .laid(MatmulOperand::Rhs, MatmulLayout::Col),
        MatmulRoutineProblem::dense(128, 256, 512, F16).laid(MatmulOperand::Rhs, MatmulLayout::Col),
    ];
    assert_estimates_whole::<_, _, CubeStagedFillerMatmulRoutine>(
        &hw,
        &CubeStagedFillerMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, CubeStagedTmaStoredMatmulRoutine>(
        &hw,
        &CubeStagedTmaStoredMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, CubeStagedWgmmaMatmulRoutine>(
        &hw,
        &CubeStagedWgmmaMatmulRoutine::settings(&hw),
        &problems,
    );
}

#[test]
fn few_rows_routines_estimate_every_setting_whole() {
    let hw = rtx2060();
    let mut problems = Vec::new();
    for (m, n, k) in [(1, 2048, 6144), (8, 4096, 2048), (3, 29, 1024)] {
        for rhs_layout in [MatmulLayout::Col, MatmulLayout::Row] {
            problems.push(
                MatmulRoutineProblem::dense(m, n, k, F16).laid(MatmulOperand::Rhs, rhs_layout),
            );
        }
    }
    let no_subgroups = devices::wgpu_no_subgroups();
    assert_estimates_whole::<_, _, UnitWholeKMatmulRoutine>(
        &no_subgroups,
        &UnitWholeKMatmulRoutine::settings(&no_subgroups),
        &problems,
    );
    assert_estimates_whole::<_, _, PlaneShuffleMatmulRoutine>(
        &hw,
        &PlaneShuffleMatmulRoutine::settings(&hw),
        &problems,
    );
    assert_estimates_whole::<_, _, CubeShuffleMatmulRoutine>(
        &hw,
        &CubeShuffleMatmulRoutine::settings(&hw),
        &problems,
    );
}

/// Two inputs of 8-bit integers, whose bytes a cube reads and stages as they are stored: a quarter
/// of the values a product of floats counts, and their scales.
#[test]
fn the_integer_routine_estimates_every_setting_whole_in_the_bytes_it_reads() {
    let hw = strix_halo();
    let packing = |dimensions, block: &[u8], store| {
        let scheme = QuantScheme::new(QuantValue::Q8S, store)
            .with_levels([BlockScale::per_block(block.to_vec(), ScaleDtype::F16)]);
        let operand = Operand::of_scheme(&scheme, K, dimensions).expect("one block along k");
        Some(Packing { operand, scheme })
    };
    let packings = MatmulOperands {
        lhs: packing([M, K], &[32], QuantStore::PackedU32(0)),
        rhs: packing([K, N], &[32, 1], QuantStore::PackedU32(1)),
        out: None,
    };
    let problems = [(512, 2048, 2048), (37, 129, 96)]
        .map(|(m, n, k)| MatmulRoutineProblem::packed(m, n, k, F16, packings));
    let settings = CubeStagedIntegerMatmulRoutine::packed_settings(&hw);
    assert_estimates_whole::<_, _, CubeStagedIntegerMatmulRoutine>(&hw, &settings, &problems);

    let [problem, _] = &problems;
    let (blueprint, grid) = CubeStagedIntegerMatmulRoutine::prepare(&hw, problem, &settings[0])
        .expect("the device holds the box");
    let mut estimate = KernelEstimate::from(&grid);
    CubeStagedIntegerMatmulRoutine::estimate(problem, &blueprint, &grid, &mut estimate);
    let staging = estimate.staging.expect("it stages");
    let block = blueprint.partitioning.cube_block();
    let row_bytes = 2048 + 2048 / 32 * 2;
    let read: Vec<u64> = staging.reads.iter().map(|stream| stream.bytes).collect();
    assert_eq!(
        read,
        [block.m_count, block.n_count].map(|rows| rows as u64 * row_bytes)
    );
    assert_eq!(staging.shared_writes, read.iter().sum::<u64>());
}

#[test]
fn packed_routines_estimate_every_setting_whole() {
    let hw = strix_halo();
    let scheme = tile_order::nvfp4_scheme();
    let rhs = Packing {
        operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 is one block along k"),
        scheme,
    };
    let few_rows = [MatmulRoutineProblem::packed(
        4,
        512,
        1024,
        F16,
        MatmulOperands {
            lhs: None,
            rhs: Some(rhs),
            out: None,
        },
    )];
    let many_rows = [MatmulRoutineProblem::packed(
        128,
        512,
        1024,
        F16,
        MatmulOperands {
            lhs: None,
            rhs: Some(rhs),
            out: None,
        },
    )
    .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED)];

    assert_estimates_whole::<_, _, PlaneShuffleMatmulRoutine>(
        &hw,
        &PlaneShuffleMatmulRoutine::packed_settings(&hw),
        &few_rows,
    );
    assert_estimates_whole::<_, _, CubeShuffleMatmulRoutine>(
        &hw,
        &CubeShuffleMatmulRoutine::packed_settings(&hw),
        &few_rows,
    );
    assert_estimates_whole::<_, _, CubeStagedMatmulRoutine>(
        &hw,
        &CubeStagedMatmulRoutine::packed_settings(&hw),
        &many_rows,
    );
    assert_estimates_whole::<_, _, CubeStagedRegistersMatmulRoutine>(
        &hw,
        &CubeStagedRegistersMatmulRoutine::packed_settings(&hw),
        &many_rows,
    );
    assert_estimates_whole::<_, _, HypercubeLastArrivalMatmulRoutine>(
        &hw,
        &HypercubeLastArrivalMatmulRoutine::packed_settings(&hw),
        &many_rows,
    );

    let rtx = devices::offering_mma(
        devices::without_matrix_instructions(devices::rtx_pro_6000()),
        [MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 16,
        }],
    );
    let few_rows_ws = [
        MatmulRoutineProblem::packed(
            8,
            5120,
            5120,
            F16,
            MatmulOperands {
                lhs: None,
                rhs: Some(rhs),
                out: None,
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED),
        MatmulRoutineProblem::packed(
            25,
            5120,
            5120,
            F16,
            MatmulOperands {
                lhs: None,
                rhs: Some(rhs),
                out: None,
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED),
    ];
    assert_estimates_whole::<_, _, HypercubeShuffleLastArrivalMatmulRoutine>(
        &rtx,
        &HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&rtx),
        &few_rows_ws,
    );

    // Plane dequantize estimates copy traffic & non-empty staging without matmul FMAs.
    let deq_problem = MatmulRoutineProblem::packed(
        1,
        512,
        1024,
        F16,
        MatmulOperands {
            lhs: None,
            rhs: Some(rhs),
            out: None,
        },
    );
    let deq_settings = PlaneDequantizeMatmulRoutine::settings(&hw);
    let mut deq_prepared = 0;
    for settings in &deq_settings {
        let Ok((blueprint, grid)) =
            PlaneDequantizeMatmulRoutine::prepare(&hw, &deq_problem, settings)
        else {
            continue;
        };
        deq_prepared += 1;
        let mut estimate = KernelEstimate::from(&grid);
        PlaneDequantizeMatmulRoutine::estimate(&deq_problem, &blueprint, &grid, &mut estimate);
        let staging = estimate.staging.as_ref().expect("dequantize staging");
        assert!(staging.stages > 0 && !staging.reads.is_empty());
        assert_eq!(staging.writes.len(), 1);
        assert!(
            staging
                .reads
                .iter()
                .chain(staging.writes.iter())
                .all(|stream| stream.operand_bytes.is_some()),
            "{settings}: every stream states its operand bytes"
        );
    }
    assert!(deq_prepared > 0);
}
