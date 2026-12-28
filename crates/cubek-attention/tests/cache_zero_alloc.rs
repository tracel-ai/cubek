//! Integration test verifying zero heap allocations on L1 structural planner cache hits across
//! every forward attention schedule and auxiliary helper stage, plus cache-key sensitivity.

#![cfg(feature = "tiled")]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::num::NonZeroUsize;
use std::alloc::System;

use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::layout::ElemAlignment;
use cubek_attention::{
    AttentionCacheLayout, AttentionPageComposeProblem, AttentionPrepared,
    AttentionQueryCastProblem, AttentionRoutineProblem, AttentionRoutineSettings,
    AttentionSplitMergeProblem, AttentionVisibility, AttentionWorkspaceBytes,
    CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
    HypercubeFragmentPartialAttentionRoutineSettings,
    HypercubeLastArrivalFragmentAttentionRoutineSettings,
    HypercubeLastArrivalShuffleAttentionRoutineSettings,
    HypercubeShufflePartialAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, KeyFixup, KvBitWidths, PackedLayout,
    QueryDimension, QueryLayout, QueryOrder, QueryPlacement, UnitAttentionRoutineSettings,
};
use cubek_compose::settings::{
    DualContractOperands, OnlineSoftmaxMergeSettings, PlaneCompositionSettings, PlaneStageSettings,
    ScopeSettings, UnitCompositionSettings,
};
use cubek_compose::{Composable, PreparedLaunch};
use cubek_std::Hardware;
use cubek_std::devices;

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
    let square = |element| MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: F32,
        m: 16,
        n: 16,
        k: 16,
    };
    devices::offering_cmma(
        devices::without_matrix_instructions(devices::h100()),
        [square(F16), square(F32)],
    )
}

fn dense_problem(
    batch: usize,
    kv_heads: usize,
    group: usize,
    queries: usize,
    keys: usize,
    dim: usize,
    element: ElemType,
) -> AttentionRoutineProblem {
    let aligned = ElemAlignment::dense_rows(dim);
    AttentionRoutineProblem {
        batch_count: batch,
        kv_head_count: kv_heads,
        group_count: group,
        query_count: queries,
        key_count: keys,
        head_dim_count: dim,
        value_dim_count: dim,
        visibility: AttentionVisibility::All,
        elements: DualContractOperands {
            lhs: element,
            rhs0: element,
            rhs1: element,
            out: element,
        },
        elem_alignments: DualContractOperands {
            lhs: aligned,
            rhs0: aligned,
            rhs1: aligned,
            out: aligned,
        },
        start_bytes: DualContractOperands {
            lhs: 0,
            rhs0: 0,
            rhs1: 0,
            out: 0,
        },
        cache: AttentionCacheLayout::Sequences,
        queries: QueryLayout::Dense {
            dimension: QueryDimension::Positions,
        },
        distinct_query_count: batch * kv_heads * group * queries * dim,
        workspace: None,
    }
}

fn assert_zero_alloc_attention(
    label: &str,
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
    settings: AttentionRoutineSettings,
) -> AttentionPrepared {
    let warm = AttentionPrepared::prepare(hw, problem, settings)
        .unwrap_or_else(|why| panic!("{label}: expected preparation to succeed: {why:?}"));
    let (hit, allocs) = count_allocations(|| AttentionPrepared::prepare(hw, problem, settings));
    assert_eq!(
        allocs, 0,
        "{label}: AttentionRoutineProblem L1 cache hit must perform 0 heap allocations"
    );
    let hit = hit.unwrap_or_else(|why| panic!("{label}: cache hit failed: {why:?}"));
    assert!(
        warm.ptr_eq(&hit),
        "{label}: cache hit must return the exact cached PreparedLaunch"
    );
    warm
}

fn assert_zero_alloc_helper<P: Composable>(
    label: &str,
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
) -> PreparedLaunch {
    let warm = PreparedLaunch::prepare_composable(hw, problem, settings)
        .unwrap_or_else(|why| panic!("{label}: expected helper preparation to succeed: {why:?}"));
    let (hit, allocs) =
        count_allocations(|| PreparedLaunch::prepare_composable(hw, problem, settings));
    assert_eq!(
        allocs, 0,
        "{label}: helper L1 cache hit must perform 0 heap allocations"
    );
    let hit = hit.unwrap_or_else(|why| panic!("{label}: helper cache hit failed: {why:?}"));
    assert!(
        warm.ptr_eq(&hit),
        "{label}: helper cache hit must return the exact cached PreparedLaunch"
    );
    warm
}

#[test]
fn forward_and_helper_schedules_hit_cache_with_zero_allocations() {
    let hw = h100_with_cmma();
    let prefill = dense_problem(1, 8, 4, 128, 512, 128, F16);
    let decode = dense_problem(1, 8, 4, 1, 2048, 128, F16).unbounded();

    // 1. Unit
    assert_zero_alloc_attention(
        "unit",
        &hw,
        &prefill,
        UnitAttentionRoutineSettings::DEFAULT.into(),
    );

    // 2. Cube staged (dense)
    assert_zero_alloc_attention(
        "cube-staged",
        &hw,
        &prefill,
        CubeStagedAttentionRoutineSettings::DEFAULT.into(),
    );

    // 3. Cube shuffle
    assert_zero_alloc_attention(
        "cube-shuffle",
        &hw,
        &prefill,
        CubeShuffleAttentionRoutineSettings::DEFAULT.into(),
    );

    // 4. Cube staged over codebook-packed cache (RoundOnly)
    let packed_round = AttentionRoutineProblem {
        cache: AttentionCacheLayout::Packed {
            layout: PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            },
            page_size: None,
        },
        ..prefill.clone()
    };
    assert_zero_alloc_attention(
        "cube-packed",
        &hw,
        &packed_round,
        CubeStagedAttentionRoutineSettings::DEFAULT.into(),
    );

    // 5. Cube staged over ragged end-to-end queries
    let ragged = AttentionRoutineProblem {
        batch_count: 8,
        query_count: 64,
        queries: QueryLayout::EndToEnd { total_count: 96 },
        ..prefill.clone()
    };
    assert_zero_alloc_attention(
        "cube-ragged",
        &hw,
        &ragged,
        CubeStagedAttentionRoutineSettings::DEFAULT.into(),
    );

    // 6. Hypercube last-arrival shuffle (packed with QJL fix-up)
    let packed_qjl = AttentionRoutineProblem {
        cache: AttentionCacheLayout::Packed {
            layout: PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::Qjl,
            },
            page_size: None,
        },
        ..decode.clone()
    };
    assert_zero_alloc_attention(
        "hypercube-last-arrival-shuffle-qjl",
        &hw,
        &packed_qjl,
        AttentionRoutineSettings::HypercubeLastArrivalShuffle(
            HypercubeLastArrivalShuffleAttentionRoutineSettings::DEFAULT,
        ),
    );

    // 7. Hypercube shuffle partial (including follow-up online-softmax merge)
    assert_zero_alloc_attention(
        "hypercube-shuffle-partial",
        &hw,
        &decode,
        AttentionRoutineSettings::HypercubeShufflePartial(
            HypercubeShufflePartialAttentionRoutineSettings::DEFAULT,
        ),
    );

    // 8. Hypercube last-arrival fragment
    assert_zero_alloc_attention(
        "hypercube-last-arrival-fragment",
        &hw,
        &prefill.unbounded(),
        HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT.into(),
    );

    // 9. Hypercube fragment partial (including follow-up online-softmax merge)
    assert_zero_alloc_attention(
        "hypercube-fragment-partial",
        &hw,
        &prefill.unbounded(),
        HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT.into(),
    );

    // 10. Hypercube stream fragment
    assert_zero_alloc_attention(
        "hypercube-stream-fragment",
        &hw,
        &prefill.unbounded(),
        HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT.into(),
    );

    // 11. Helper: block-pages index composition
    let helper_unit = ScopeSettings::Unit(UnitCompositionSettings {
        units_per_cube_count: 256,
        ..UnitCompositionSettings::DEFAULT
    });
    assert_zero_alloc_helper(
        "block-pages",
        &hw,
        &AttentionPageComposeProblem {
            sequences_count: 4,
            listed_count: 32,
            blocks_per_page_count: 8,
        },
        &helper_unit,
    );

    // 12. Helper: query strided cast
    assert_zero_alloc_helper(
        "convert-query",
        &hw,
        &AttentionQueryCastProblem {
            element_count: 4096,
            src_elem: F32,
            dst_elem: F16,
        },
        &helper_unit,
    );

    // 13. Helper: split-keys online-softmax merge
    let merge_settings = ScopeSettings::Plane(PlaneCompositionSettings {
        planes_per_cube_count: 1,
        stage: Some(PlaneStageSettings::OnlineSoftmaxMerge(
            OnlineSoftmaxMergeSettings {
                slot_width_count: NonZeroUsize::new(4),
            },
        )),
        ..PlaneCompositionSettings::DEFAULT
    });
    assert_zero_alloc_helper(
        "split-keys-merge",
        &hw,
        &AttentionSplitMergeProblem {
            batch_count: 1,
            kv_head_count: 8,
            group_count: 4,
            query_count: 1,
            split_count: 16,
            value_dim_count: 128,
            sum_elem: F32,
            out_elem: F16,
            slot_width_scalars: 4,
            out_alignment: ElemAlignment::dense_rows(128),
            out_start_bytes: 0,
        },
        &merge_settings,
    );
}

#[test]
fn cache_keys_distinguish_visibility_cache_layout_ragged_counts_and_settings() {
    let hw = h100_with_cmma();
    let base = dense_problem(4, 8, 4, 64, 512, 128, F16);
    let staged_in_order: AttentionRoutineSettings =
        CubeStagedAttentionRoutineSettings::DEFAULT.into();
    let staged_last_first: AttentionRoutineSettings = CubeStagedAttentionRoutineSettings {
        queries: QueryOrder::LastFirst,
        ..CubeStagedAttentionRoutineSettings::DEFAULT
    }
    .into();

    // Visibility sensitivity
    let all = assert_zero_alloc_attention("vis-all", &hw, &base, staged_in_order);
    let causal = assert_zero_alloc_attention(
        "vis-causal",
        &hw,
        &AttentionRoutineProblem {
            visibility: AttentionVisibility::Causal {
                anchor: QueryPlacement::Last,
            },
            ..base.clone()
        },
        staged_in_order,
    );
    let window = assert_zero_alloc_attention(
        "vis-window",
        &hw,
        &AttentionRoutineProblem {
            visibility: AttentionVisibility::Window {
                window_count: NonZeroUsize::new(128).unwrap(),
                anchor: QueryPlacement::Last,
            },
            ..base.clone()
        },
        staged_in_order,
    );
    assert!(!all.ptr_eq(&causal));
    assert!(!causal.ptr_eq(&window));
    assert_ne!(
        all.prepared_launch().blueprint(),
        causal.prepared_launch().blueprint()
    );

    // Paged vs dense vs packed sensitivity
    let paged = assert_zero_alloc_attention(
        "cache-paged",
        &hw,
        &AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 32 },
            ..base.clone()
        },
        staged_in_order,
    );
    assert!(!all.ptr_eq(&paged));

    // QueryOrder knob sensitivity
    let last_first = assert_zero_alloc_attention("order-last-first", &hw, &base, staged_last_first);
    assert!(!all.ptr_eq(&last_first));

    // Ragged total_count sensitivity: grid changes while compiled blueprint stays identical
    let ragged_a = assert_zero_alloc_attention(
        "ragged-small",
        &hw,
        &AttentionRoutineProblem {
            batch_count: 16,
            query_count: 64,
            queries: QueryLayout::EndToEnd { total_count: 64 },
            ..base.clone()
        },
        staged_in_order,
    );
    let ragged_b = assert_zero_alloc_attention(
        "ragged-large",
        &hw,
        &AttentionRoutineProblem {
            batch_count: 16,
            query_count: 64,
            queries: QueryLayout::EndToEnd { total_count: 192 },
            ..base.clone()
        },
        staged_in_order,
    );
    assert!(!ragged_a.ptr_eq(&ragged_b));
    assert_eq!(
        ragged_a.prepared_launch().blueprint(),
        ragged_b.prepared_launch().blueprint(),
        "ragged total_count must adjust grid without entering CompositionBlueprint"
    );

    // Workspace policy sensitivity (unbounded vs bounded)
    let decode = dense_problem(1, 8, 4, 1, 2048, 128, F16);
    let split_setting = AttentionRoutineSettings::HypercubeShufflePartial(
        HypercubeShufflePartialAttentionRoutineSettings::DEFAULT,
    );
    let unbounded =
        assert_zero_alloc_attention("ws-unbounded", &hw, &decode.unbounded(), split_setting);
    let bounded = assert_zero_alloc_attention(
        "ws-bounded",
        &hw,
        &AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes {
                partials_bytes: 64 * 1024 * 1024,
                arrivals_bytes: 64 * 1024,
                query_bytes: 0,
            }),
            ..decode
        },
        split_setting,
    );
    assert!(!unbounded.ptr_eq(&bounded));
}
