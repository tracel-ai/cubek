//! Integration test verifying zero heap allocations on L1 structural planner cache hits for
//! [`GatedProductProblem`] across float, float+amax, NVFP4 rows, NVFP4 tile-order, staged, and
//! shuffle schedules.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cubecl::features::{AtomicUsage, MmaConfig, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::MatmulRoutineProblem;
use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_swiglu::kernels::{
    GateActivation, GatedCandidate, GatedEpilogue, GatedOutputFormat, GatedProductProblem,
    GatedQuantizedLayout,
};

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

fn blackwell_with_region_features() -> Hardware {
    let mut hw =
        devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    let props = std::sync::Arc::make_mut(&mut hw.properties);
    props.register_atomic_type_usage(u32_atomic, AtomicUsage::LoadStore | AtomicUsage::MinMax);
    props.register_shared_atomic_type_usage(
        u32_atomic,
        AtomicUsage::LoadStore | AtomicUsage::MinMax,
    );
    props.register_type_usage(
        ElemType::Float(FloatKind::E2M1x2),
        TypeUsage::Conversion | TypeUsage::Buffer,
    );
    props.register_type_usage(
        ElemType::Float(FloatKind::E4M3),
        TypeUsage::Conversion | TypeUsage::Buffer,
    );
    hw
}

fn blackwell_decoding() -> Hardware {
    let shape = MmaConfig {
        a_type: F16,
        b_type: F16,
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k: 16,
    };
    let mut hw = devices::offering_mma(
        devices::without_matrix_instructions(devices::rtx_pro_6000()),
        [shape],
    );
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    let props = std::sync::Arc::make_mut(&mut hw.properties);
    props.register_atomic_type_usage(u32_atomic, AtomicUsage::LoadStore | AtomicUsage::MinMax);
    props.register_shared_atomic_type_usage(
        u32_atomic,
        AtomicUsage::LoadStore | AtomicUsage::MinMax,
    );
    hw
}

fn build_problem(
    hw: &Hardware,
    rows: usize,
    n_half: usize,
    k: usize,
    packed_lhs: bool,
    epilogue: GatedEpilogue,
) -> GatedProductProblem {
    let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
        .expect("NVFP4 lays a 128 x 8 tile");
    let words_per_load = hw.load_values(ElemType::UInt(UIntKind::U32));
    let tile = Some(MatmulStoredTile {
        rows: 8,
        columns: 128,
    });
    let lhs_packing = packed_lhs.then(|| {
        let scheme = tile_order::nvfp4_row_scheme();
        Packing {
            operand: Operand::of_scheme(&scheme, K, [M, K])
                .and_then(|op| op.in_tile_order(order, M, words_per_load))
                .expect("lhs tile order"),
            scheme,
        }
    });
    let rhs_scheme = tile_order::nvfp4_scheme();
    let rhs_packing = Packing {
        operand: Operand::of_scheme(&rhs_scheme, K, [K, N])
            .and_then(|op| op.in_tile_order(order.in_roles(ColumnRoles::Pairs), N, words_per_load))
            .expect("rhs tile order"),
        scheme: rhs_scheme,
    };
    let product = MatmulRoutineProblem {
        stored_tiles: MatmulOperands {
            lhs: packed_lhs.then_some(MatmulStoredTile {
                rows: 8,
                columns: 128,
            }),
            rhs: tile,
            out: None,
        },
        ..MatmulRoutineProblem::packed(
            rows,
            2 * n_half,
            k,
            F16,
            MatmulOperands {
                lhs: lhs_packing,
                rhs: Some(rhs_packing),
                out: None,
            },
        )
    }
    .in_roles(ColumnRoles::Pairs);
    GatedProductProblem { product, epilogue }
}

#[test]
fn gated_product_problem_l1_cache_hits_allocate_zero_heap_memory() {
    let staged_hw = blackwell_with_region_features();
    let float_out = GatedOutputFormat::Float {
        alignment: ElemAlignment::dense_rows(256),
        start_bytes: 0,
    };
    let nvfp4_rows = GatedOutputFormat::Quantized {
        scheme: QuantScheme::nvfp4(),
        layout: GatedQuantizedLayout::Rows,
    };
    let nvfp4_tiled = GatedOutputFormat::Quantized {
        scheme: QuantScheme::nvfp4(),
        layout: GatedQuantizedLayout::TileOrder {
            tile_k: 128,
            tile_rows: 16,
        },
    };

    for (label, epilogue) in [
        (
            "staged_float",
            GatedEpilogue {
                activation: GateActivation::Silu,
                amax: false,
                output: float_out,
            },
        ),
        (
            "staged_amax",
            GatedEpilogue {
                activation: GateActivation::Silu,
                amax: true,
                output: float_out,
            },
        ),
        (
            "staged_nvfp4_rows",
            GatedEpilogue {
                activation: GateActivation::Silu,
                amax: false,
                output: nvfp4_rows,
            },
        ),
        (
            "staged_nvfp4_tile_order",
            GatedEpilogue {
                activation: GateActivation::Silu,
                amax: false,
                output: nvfp4_tiled,
            },
        ),
    ] {
        let problem = build_problem(&staged_hw, 64, 256, 512, true, epilogue);
        let (candidate, warm) = GatedCandidate::staged_list(&staged_hw)
            .into_iter()
            .find_map(|c| c.prepare(&problem).ok().map(|p| (c, p)))
            .unwrap_or_else(|| panic!("{label}: expected at least one staged candidate"));
        let (hit, allocs) = count_allocations(|| candidate.prepare(&problem));
        assert_eq!(
            allocs, 0,
            "{label}: GatedProductProblem L1 cache hit must perform 0 heap allocations"
        );
        assert!(warm.ptr_eq(&hit.expect("cache hit must succeed")));
    }

    let shuffle_hw = blackwell_decoding();
    for (label, amax) in [("shuffle_float", false), ("shuffle_amax", true)] {
        let problem = build_problem(
            &shuffle_hw,
            8,
            256,
            2048,
            false,
            GatedEpilogue {
                activation: GateActivation::Silu,
                amax,
                output: float_out,
            },
        );
        let (candidate, warm) = GatedCandidate::shuffle_list(&shuffle_hw)
            .into_iter()
            .find_map(|c| c.prepare(&problem).ok().map(|p| (c, p)))
            .unwrap_or_else(|| panic!("{label}: expected at least one shuffle candidate"));
        let (hit, allocs) = count_allocations(|| candidate.prepare(&problem));
        assert_eq!(
            allocs, 0,
            "{label}: GatedProductProblem L1 cache hit must perform 0 heap allocations"
        );
        assert!(warm.ptr_eq(&hit.expect("cache hit must succeed")));
    }
}
