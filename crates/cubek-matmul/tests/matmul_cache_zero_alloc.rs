//! Integration test verifying zero heap allocations on L1 structural planner cache hits for
//! [`MatmulRoutineProblem`] and [`MatmulDequantizeProblem`] across `Unit`, `Plane`, `CubeStaged`,
//! `CubeShuffle`, `Hypercube`, and `PlaneTileCast`.

#![cfg(feature = "tiled")]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubek_compose::{
    MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL, PreparedLaunch, WorkspacePolicy,
};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings,
    HypercubeShuffleLastArrivalMatmulRoutineSettings, MatmulDequantizeProblem, MatmulDequantizer,
    MatmulPrepared, MatmulRoutineProblem, MatmulRoutineSettings, MatmulWorkspaceBytes,
    MatmulWorkspaceCapacity, PlaneDequantizeMatmulRoutineSettings,
    PlaneShuffleMatmulRoutineSettings, UnitRegistersMatmulRoutineSettings,
    UnitWholeKMatmulRoutineSettings,
};
use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::sink::{SinkContract, SinkError};

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: delegates all allocation and deallocation directly to the system allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded to `System::alloc` with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc` with identical pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded to `System::realloc` with identical arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let result = f();
    TRACKING.with(|tracking| tracking.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    (result, count)
}

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

fn strix_with_cmma() -> Hardware {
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

fn blackwell_nvfp4() -> Hardware {
    devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()))
}

fn assert_zero_alloc_matmul(
    label: &str,
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: MatmulRoutineSettings,
) {
    let warm = MatmulPrepared::prepare(hw, problem, settings)
        .unwrap_or_else(|why| panic!("{label}: expected preparation to succeed: {why:?}"));
    let (hit, allocs) = count_allocations(|| MatmulPrepared::prepare(hw, problem, settings));
    assert_eq!(
        allocs, 0,
        "{label}: MatmulRoutineProblem L1 cache hit must perform 0 heap allocations"
    );
    let hit = hit.unwrap_or_else(|why| panic!("{label}: cache hit failed: {why:?}"));
    assert!(
        warm.ptr_eq(&hit),
        "{label}: cache hit must return the exact cached PreparedLaunch"
    );
}

#[test]
fn matmul_l1_cache_hits_allocate_zero_heap_memory_across_all_scopes() {
    let strix = strix_with_cmma();
    let h100 = devices::h100();
    let blackwell = devices::rtx_pro_6000();
    let nvfp4_hw = blackwell_nvfp4();

    let scheme = tile_order::nvfp4_scheme();
    let rhs_packing = Packing {
        operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks K"),
        scheme,
    };
    let lhs_scheme = tile_order::nvfp4_row_scheme();
    let lhs_packing = Packing {
        operand: Operand::of_scheme(&lhs_scheme, K, [M, K]).expect("NVFP4 blocks K"),
        scheme: lhs_scheme,
    };

    let workspace = MatmulWorkspaceCapacity::from_bytes(MatmulWorkspaceBytes {
        partials_bytes: 64 * 1024 * 1024,
        arrivals_bytes: 1024 * 1024,
    });
    let dense_many = MatmulRoutineProblem::dense(256, 256, 512, F16).with_workspace(workspace);
    let dense_few =
        MatmulRoutineProblem::dense(4, 256, 512, F16).laid(MatmulOperand::Rhs, MatmulLayout::Col);
    let packed_few = MatmulRoutineProblem::packed(
        8,
        512,
        4096,
        F16,
        MatmulOperands {
            lhs: None,
            rhs: Some(rhs_packing),
            out: None,
        },
    )
    .with_workspace(workspace);
    let packed_many = MatmulRoutineProblem::packed(
        128,
        512,
        1024,
        F16,
        MatmulOperands {
            lhs: None,
            rhs: Some(rhs_packing),
            out: None,
        },
    )
    .with_workspace(workspace);
    let block_scaled = MatmulRoutineProblem::packed(
        128,
        512,
        1024,
        F16,
        MatmulOperands {
            lhs: Some(lhs_packing),
            rhs: Some(rhs_packing),
            out: None,
        },
    );

    // 1. Unit scope: UnitRegisters & UnitWholeK
    assert_zero_alloc_matmul(
        "unit_registers",
        &strix,
        &dense_many,
        UnitRegistersMatmulRoutineSettings::DEFAULT.into(),
    );
    assert_zero_alloc_matmul(
        "unit_whole_k",
        &devices::wgpu_no_subgroups(),
        &dense_few,
        UnitWholeKMatmulRoutineSettings::list(&devices::wgpu_no_subgroups())[0].into(),
    );

    // 2. Plane scope: PlaneShuffle (float & packed)
    assert_zero_alloc_matmul(
        "plane_shuffle_float",
        &strix,
        &dense_few,
        PlaneShuffleMatmulRoutineSettings::DEFAULT.into(),
    );
    assert_zero_alloc_matmul(
        "plane_shuffle_packed",
        &strix,
        &packed_few,
        PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK.into(),
    );

    // 3. CubeStaged scope: float, packed, block-scaled, and TMA-stored
    assert_zero_alloc_matmul(
        "cube_staged_float",
        &strix,
        &dense_many,
        CubeStagedMatmulRoutineSettings::DEFAULT.into(),
    );
    assert_zero_alloc_matmul(
        "cube_staged_packed",
        &strix,
        &packed_many,
        CubeStagedMatmulRoutineSettings::PACKED.into(),
    );
    let bs_staged = CubeStagedMatmulRoutineSettings::block_scaled_list(&nvfp4_hw)
        .into_iter()
        .find(|&s| MatmulPrepared::prepare(&nvfp4_hw, &block_scaled, s.into()).is_ok())
        .expect("block-scaled CubeStaged setting prepares on nvfp4 hardware");
    assert_zero_alloc_matmul(
        "cube_staged_block_scaled",
        &nvfp4_hw,
        &block_scaled,
        bs_staged.into(),
    );
    let dense_col_rhs = dense_many
        .clone()
        .laid(MatmulOperand::Rhs, MatmulLayout::Col);
    let tma_stored = CubeStagedTmaStoredMatmulRoutineSettings::list(&h100)
        .into_iter()
        .find(|&s| MatmulPrepared::prepare(&h100, &dense_col_rhs, s.into()).is_ok())
        .expect("float TMA-stored setting prepares on h100");
    assert_zero_alloc_matmul(
        "cube_staged_tma_stored_float",
        &h100,
        &dense_col_rhs,
        tma_stored.into(),
    );

    // 4. CubeShuffle scope: float & packed
    let cs_float = CubeShuffleMatmulRoutineSettings::list(&strix)
        .into_iter()
        .find(|&s| MatmulPrepared::prepare(&strix, &dense_few, s.into()).is_ok())
        .expect("float CubeShuffle setting prepares on strix");
    assert_zero_alloc_matmul("cube_shuffle_float", &strix, &dense_few, cs_float.into());
    let cs_packed = CubeShuffleMatmulRoutineSettings::packed_list(&strix)
        .into_iter()
        .find(|&s| MatmulPrepared::prepare(&strix, &packed_few, s.into()).is_ok())
        .expect("packed CubeShuffle setting prepares on strix");
    assert_zero_alloc_matmul("cube_shuffle_packed", &strix, &packed_few, cs_packed.into());

    // 5. Hypercube scope: HypercubeLastArrival & HypercubeShuffleLastArrival
    assert_zero_alloc_matmul(
        "hypercube_last_arrival",
        &strix,
        &dense_many,
        HypercubeLastArrivalMatmulRoutineSettings::DEFAULT.into(),
    );
    let hs_packed = HypercubeShuffleLastArrivalMatmulRoutineSettings::packed_list(&blackwell)
        .into_iter()
        .find(|&s| MatmulPrepared::prepare(&blackwell, &packed_few, s.into()).is_ok())
        .expect("packed HypercubeShuffle setting prepares on blackwell");
    assert_zero_alloc_matmul(
        "hypercube_shuffle_last_arrival",
        &blackwell,
        &packed_few,
        hs_packed.into(),
    );

    // 6. PlaneTileCast scope: MatmulDequantizer
    let deq_problem = MatmulDequantizeProblem::from_matmul_problem(&packed_few)
        .expect("packed problem yields MatmulDequantizeProblem");
    let deq_settings = PlaneDequantizeMatmulRoutineSettings::DEFAULT;
    let deq_warm = MatmulDequantizer::prepare(&strix, &deq_problem, &deq_settings)
        .expect("MatmulDequantizer prepares on strix");
    let (deq_hit, deq_allocs) =
        count_allocations(|| MatmulDequantizer::prepare(&strix, &deq_problem, &deq_settings));
    assert_eq!(
        deq_allocs, 0,
        "plane_tile_cast: MatmulDequantizeProblem L1 cache hit must perform 0 heap allocations"
    );
    assert!(
        deq_warm.ptr_eq(&deq_hit.expect("dequantize cache hit succeeds")),
        "plane_tile_cast: cache hit must return the exact cached PreparedLaunch"
    );

    // 7. Cache isolation checks:
    // (a) TMA-store warmed without SinkContract must still decline SinkContract.
    let sink_contract = SinkContract::default();
    let tma_sink_err = PreparedLaunch::prepare_composable_with_contract(
        &h100,
        &dense_col_rhs,
        &tma_stored.scope_settings(),
        WorkspacePolicy::Absent,
        Some(&sink_contract),
    )
    .expect_err("TMA-stored warmed without contract must decline SinkContract");
    assert_eq!(tma_sink_err, SinkError::SinkUnsupported.into_decline());

    // (b) HypercubeLastArrival warmed with Unbounded workspace must still decline Absent / tiny.
    let hc_setting: MatmulRoutineSettings =
        HypercubeLastArrivalMatmulRoutineSettings::DEFAULT.into();
    let dense_no_ws = MatmulRoutineProblem::dense(256, 256, 512, F16);
    assert_eq!(
        MatmulPrepared::prepare(&strix, &dense_no_ws, hc_setting).unwrap_err(),
        MATMUL_WORKSPACE_REQUIRED
    );
    let tiny_ws = MatmulWorkspaceCapacity::from_bytes(MatmulWorkspaceBytes {
        partials_bytes: 16,
        arrivals_bytes: 4,
    });
    assert_eq!(
        MatmulPrepared::prepare(&strix, &dense_no_ws.with_workspace(tiny_ws), hc_setting)
            .unwrap_err(),
        MATMUL_WORKSPACE_TOO_SMALL
    );

    // (c) Partial multi-dim batch broadcast `[2, 4]` with `held.lhs = 4` vs `held.lhs = 2`
    // must produce distinct L1 cache keys (no silent cache collision).
    let mut batch_held_4 = MatmulRoutineProblem::dense(64, 128, 128, F16);
    batch_held_4.batches = vec![2, 4];
    batch_held_4.batches_held = MatmulOperands {
        lhs: 4,
        rhs: 8,
        out: 8,
    };
    let mut batch_held_2 = batch_held_4.clone();
    batch_held_2.batches_held.lhs = 2;
    let unit_setting: MatmulRoutineSettings = UnitRegistersMatmulRoutineSettings::DEFAULT.into();
    let p_held_4 =
        MatmulPrepared::prepare(&strix, &batch_held_4, unit_setting).expect("held=4 prepares");
    let p_held_2 =
        MatmulPrepared::prepare(&strix, &batch_held_2, unit_setting).expect("held=2 prepares");
    assert!(
        !p_held_4.ptr_eq(&p_held_2),
        "partial multi-dim batch broadcast [2, 4] held=4 vs held=2 must not collide in L1 cache"
    );
    assert_zero_alloc_matmul("batch_held_4", &strix, &batch_held_4, unit_setting);
    assert_zero_alloc_matmul("batch_held_2", &strix, &batch_held_2, unit_setting);
}
