//! Integration test verifying zero heap allocations on L1 structural planner cache hits across
//! every attention backward strategy and per-stage composable view, plus cache-key sensitivity.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::num::NonZeroUsize;
use std::alloc::System;

use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::stage::Pipelining;
use cubek_attention_backward::kernels::{
    AttentionBackwardCopyCastProblem, AttentionBackwardDeltaProblem, AttentionBackwardKey,
    AttentionBackwardLaunch, AttentionBackwardProblem, CubeStagedAttentionBackward,
    CubeStagedAttentionBackwardSettings, HypercubeAttentionBackward,
    HypercubeAttentionBackwardSettings, KeyHeads, KeyHeadsBlueprint,
    PlaneFragmentAttentionBackward, PlaneFragmentAttentionBackwardSettings, UnitAttentionBackward,
    UnitAttentionBackwardSettings,
};
use cubek_compose::settings::{
    PlaneCompositionSettings, PlaneCopyCastSettings, PlaneStageSettings, RowDotSettings,
    ScopeSettings,
};
use cubek_compose::{Composable, PreparedLaunch, WorkspacePolicy};
use cubek_std::band::{BandAnchor, BandVisibility};
use cubek_std::{Hardware, devices};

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

fn h100_with_cmma() -> Hardware {
    let shape = |(m, n, k)| MmaConfig {
        a_type: F16,
        b_type: F16,
        cd_type: F32,
        m,
        n,
        k,
    };
    let hw = devices::offering_cmma(
        devices::bare_h100(),
        [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
    );
    devices::offering_mma(hw, [shape((16, 8, 16))])
}

fn sample_problem(visibility: BandVisibility) -> AttentionBackwardProblem {
    let key = AttentionBackwardKey::new(F16, 8, 2, 64, 64, 128, 256, 2, visibility);
    AttentionBackwardProblem::try_from(&key).expect("valid backward problem")
}

fn assert_zero_alloc_stage<P: Composable>(
    label: &str,
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
) -> PreparedLaunch {
    let warm = PreparedLaunch::prepare_composable_estimated(
        hw,
        problem,
        settings,
        WorkspacePolicy::Absent,
        None,
    )
    .unwrap_or_else(|why| panic!("{label}: expected preparation to succeed: {why:?}"));
    let (hit, allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable_estimated(
            hw,
            problem,
            settings,
            WorkspacePolicy::Absent,
            None,
        )
    });
    assert_eq!(
        allocs, 0,
        "{label}: L1 cache hit must perform 0 heap allocations"
    );
    let hit = hit.unwrap_or_else(|why| panic!("{label}: cache hit failed: {why:?}"));
    assert!(
        warm.ptr_eq(&hit),
        "{label}: cache hit must return the exact cached PreparedLaunch"
    );
    warm
}

fn assert_zero_alloc_strategy<S: AttentionBackwardLaunch>(
    label: &str,
    strategy: S,
    hw: &Hardware,
    problem: &AttentionBackwardProblem,
    settings: &S::Settings,
) -> S::Blueprint {
    let warm = strategy
        .prepare(hw, problem, settings)
        .unwrap_or_else(|why| panic!("{label}: expected strategy preparation to succeed: {why:?}"));
    let (hit, allocs) = count_allocations(|| strategy.prepare(hw, problem, settings));
    assert_eq!(
        allocs, 0,
        "{label}: strategy L1 cache hit must perform 0 heap allocations"
    );
    hit.unwrap_or_else(|why| panic!("{label}: strategy cache hit failed: {why:?}"));
    warm
}

#[test]
fn backward_stages_and_strategies_hit_cache_with_zero_allocations() {
    let hw = h100_with_cmma();
    let problem = sample_problem(BandVisibility::All);

    // 1. Standalone helper stages: delta (PlaneRowDot) and single/paired PlaneCopyCast
    let delta_settings = ScopeSettings::Plane(PlaneCompositionSettings {
        planes_per_cube_count: 1,
        stage: Some(PlaneStageSettings::RowDot(RowDotSettings::DEFAULT)),
        ..PlaneCompositionSettings::DEFAULT
    });
    assert_zero_alloc_stage(
        "plane-row-dot",
        &hw,
        &AttentionBackwardDeltaProblem::from_problem(&problem),
        &delta_settings,
    );
    let copy_cast_settings = ScopeSettings::Plane(PlaneCompositionSettings {
        planes_per_cube_count: 1,
        stage: Some(PlaneStageSettings::CopyCast(PlaneCopyCastSettings::DEFAULT)),
        ..PlaneCompositionSettings::DEFAULT
    });
    assert_zero_alloc_stage(
        "copy-cast-single-query",
        &hw,
        &AttentionBackwardCopyCastProblem::query_gradient(&problem),
        &copy_cast_settings,
    );
    assert_zero_alloc_stage(
        "copy-cast-paired-kv",
        &hw,
        &AttentionBackwardCopyCastProblem::key_gradients(&problem),
        &copy_cast_settings,
    );

    // 2. Unit strategy (LhsGrad + RhsGrad)
    let unit_bp = assert_zero_alloc_strategy(
        "unit-strategy",
        UnitAttentionBackward,
        &hw,
        &problem,
        &UnitAttentionBackwardSettings::DEFAULT,
    );
    assert!(unit_bp.queries.dual_contract_grad_meta().is_some());
    assert!(unit_bp.keys.dual_contract_grad_meta().is_some());

    // 3. Plane fragment strategy (LhsGrad + RhsGrad)
    assert_zero_alloc_strategy(
        "plane-strategy",
        PlaneFragmentAttentionBackward,
        &hw,
        &problem,
        &PlaneFragmentAttentionBackwardSettings::DEFAULT,
    );

    // 4. Cube staged strategy: heads together (direct) and heads apart (atomic sum + paired cast)
    assert_zero_alloc_strategy(
        "cube-together",
        CubeStagedAttentionBackward,
        &hw,
        &problem,
        &CubeStagedAttentionBackwardSettings::DEFAULT,
    );
    let cube_apart_bp = assert_zero_alloc_strategy(
        "cube-apart",
        CubeStagedAttentionBackward,
        &hw,
        &problem,
        &CubeStagedAttentionBackwardSettings {
            key_heads: KeyHeads::Apart,
            ..CubeStagedAttentionBackwardSettings::DEFAULT
        },
    );
    assert!(matches!(
        cube_apart_bp.keys,
        KeyHeadsBlueprint::Apart { .. }
    ));

    // 5. Hypercube joint strategy: heads together and heads apart
    let hc_settings = HypercubeAttentionBackward.settings(&hw);
    let hc_together_settings = hc_settings
        .iter()
        .copied()
        .find(|s| {
            s.key_heads == KeyHeads::Together
                && HypercubeAttentionBackward.prepare(&hw, &problem, s).is_ok()
        })
        .expect("h100 admits at least one hypercube heads-together setting");
    let hc_apart_settings = HypercubeAttentionBackwardSettings {
        key_heads: KeyHeads::Apart,
        ..hc_together_settings
    };
    assert_zero_alloc_strategy(
        "hypercube-together",
        HypercubeAttentionBackward,
        &hw,
        &problem,
        &hc_together_settings,
    );
    let hc_apart_bp = assert_zero_alloc_strategy(
        "hypercube-apart",
        HypercubeAttentionBackward,
        &hw,
        &problem,
        &hc_apart_settings,
    );
    assert!(matches!(hc_apart_bp.keys, KeyHeadsBlueprint::Apart { .. }));
}

#[test]
fn cache_keys_distinguish_visibility_key_heads_and_pipelining() {
    let hw = h100_with_cmma();
    let all = sample_problem(BandVisibility::All);
    let causal = sample_problem(BandVisibility::Causal {
        anchor: BandAnchor::Last,
    });
    let window = sample_problem(BandVisibility::Window {
        window_count: NonZeroUsize::new(64).unwrap(),
        anchor: BandAnchor::Last,
    });

    let base_settings = CubeStagedAttentionBackwardSettings::DEFAULT;
    let bp_all = assert_zero_alloc_strategy(
        "vis-all",
        CubeStagedAttentionBackward,
        &hw,
        &all,
        &base_settings,
    );
    let bp_causal = assert_zero_alloc_strategy(
        "vis-causal",
        CubeStagedAttentionBackward,
        &hw,
        &causal,
        &base_settings,
    );
    let bp_window = assert_zero_alloc_strategy(
        "vis-window",
        CubeStagedAttentionBackward,
        &hw,
        &window,
        &base_settings,
    );
    assert!(!bp_all.queries.ptr_eq(&bp_causal.queries));
    assert!(!bp_causal.queries.ptr_eq(&bp_window.queries));
    assert_ne!(bp_all.queries.blueprint(), bp_causal.queries.blueprint());

    let bp_double = assert_zero_alloc_strategy(
        "pipelining-double",
        CubeStagedAttentionBackward,
        &hw,
        &all,
        &CubeStagedAttentionBackwardSettings {
            pipelining: Pipelining::DOUBLE,
            ..base_settings
        },
    );
    assert!(!bp_all.queries.ptr_eq(&bp_double.queries));
    assert_ne!(bp_all.queries.blueprint(), bp_double.queries.blueprint());

    let bp_apart = assert_zero_alloc_strategy(
        "heads-apart",
        CubeStagedAttentionBackward,
        &hw,
        &all,
        &CubeStagedAttentionBackwardSettings {
            key_heads: KeyHeads::Apart,
            ..base_settings
        },
    );
    let KeyHeadsBlueprint::Together(ref keys_together) = bp_all.keys else {
        panic!("expected Together");
    };
    let KeyHeadsBlueprint::Apart {
        sums: ref keys_apart,
        ..
    } = bp_apart.keys
    else {
        panic!("expected Apart");
    };
    assert!(!keys_together.ptr_eq(keys_apart));
    assert_ne!(keys_together.blueprint(), keys_apart.blueprint());
}
