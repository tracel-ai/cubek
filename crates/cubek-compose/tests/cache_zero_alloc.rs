//! Integration tests verifying zero heap allocations on structural planner cache hits across
//! row-reduction, pointwise map, windowed reduction, and standalone reduction compositions.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::num::NonZeroUsize;
use std::alloc::System;

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Monoid, Semiring};
use cubek_compose::problem::{DomainTransformKind, MapOp};
use cubek_compose::settings::{
    CubeCompositionSettings, CubeDualContractGradSettings, CubeDualContractSettings,
    CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind, CubeTopKMethod,
    DualContractRowOrder, HypercubeCompositionSettings, HypercubeDualContractGradSettings,
    HypercubeDualContractSettings, HypercubeReduceMode, HypercubeTiledContractSettings,
    PlaneCompositionSettings, PlaneShuffleContractSettings, PlaneStageSettings,
    PlaneTileCastSettings, ScopeSettings, UnitCompositionSettings,
};
use cubek_compose::{
    Composable, CompositionRecorder, MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL,
    PreparedLaunch, WorkspaceBudget, WorkspacePolicy,
};
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernelSettings;
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernelSettings;
use cubek_std::algebra::Algebra;
use cubek_std::band::{BandAnchor, BandVisibility};
use cubek_std::devices;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::microkernel::Microkernel;
use cubek_std::operand::{
    FftLayout, FftStageKind, OperandBindingSpec, PrngDistribution, ResampleAxis, ResampleMode,
    ResampleRational, StoredTileSpec, WindowDirection,
};
use cubek_std::sink::{SinkContract, SinkError};
use cubek_std::tensor::Placement;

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

struct RmsNormFixture {
    rows: usize,
    dim: usize,
}

impl Composable for RmsNormFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const R: Dimension = Dimension(0);
        const D: Dimension = Dimension(1);
        recorder.dims(&[(R, self.rows), (D, self.dim)]);
        let x = recorder.input(&[R, D]);
        let w = recorder.input(&[D]);
        let eps = recorder.scalar();
        let sq = recorder.map(MapOp::Mul, &[x, x]);
        let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
        let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
        let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = recorder.map(MapOp::Mul, &[x, rsqrt]);
        let out = recorder.map(MapOp::Mul, &[norm, w]);
        recorder.output(out).dynamic(&[R]);
        recorder.bind(OperandBindingSpec::plain(x, F16));
        recorder.bind(OperandBindingSpec::plain(w, F16));
        recorder.bind(OperandBindingSpec::plain(out, F16));
    }
}

/// The RMS norm of `x + r`, the sum a second output.
struct ResidualRmsNormFixture {
    rows: usize,
    dim: usize,
}

impl Composable for ResidualRmsNormFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const R: Dimension = Dimension(0);
        const D: Dimension = Dimension(1);
        recorder.dims(&[(R, self.rows), (D, self.dim)]);
        let x = recorder.input(&[R, D]);
        let r = recorder.input(&[R, D]);
        let w = recorder.input(&[D]);
        let eps = recorder.scalar();
        let added = recorder.map(MapOp::Add, &[x, r]);
        let sq = recorder.map(MapOp::Mul, &[added, added]);
        let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
        let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
        let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = recorder.map(MapOp::Mul, &[added, rsqrt]);
        let out = recorder.map(MapOp::Mul, &[norm, w]);
        recorder.output(added);
        recorder.output(out).dynamic(&[R]);
        for operand in [x, r, w, added, out] {
            recorder.bind(OperandBindingSpec::plain(operand, F16));
        }
    }
}

struct SwigluFixture {
    rows: usize,
    dim: usize,
}

impl Composable for SwigluFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const R: Dimension = Dimension(0);
        const H: Dimension = Dimension(1);
        const D: Dimension = Dimension(2);
        recorder.dims(&[(R, self.rows), (H, 2), (D, self.dim)]);
        let input = recorder.input(&[R, H, D]);
        let gate = recorder.restrict(input, H, 0);
        let up = recorder.restrict(input, H, 1);
        let silu = recorder.map(MapOp::Silu, &[gate]);
        let out = recorder.map(MapOp::Mul, &[silu, up]);
        recorder.output(out).dynamic(&[R]);
        recorder.bind(OperandBindingSpec::plain(input, F16));
        recorder.bind(OperandBindingSpec::plain(out, F16));
    }
}

struct PoolFixture {
    batch: usize,
    oh: usize,
    ow: usize,
    channels: usize,
}

impl Composable for PoolFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const BATCH: Dimension = Dimension(0);
        const OH: Dimension = Dimension(1);
        const OW: Dimension = Dimension(2);
        const KH: Dimension = Dimension(3);
        const KW: Dimension = Dimension(4);
        const CH: Dimension = Dimension(5);
        recorder.dims(&[
            (BATCH, self.batch),
            (OH, self.oh),
            (OW, self.ow),
            (KH, 3),
            (KW, 3),
            (CH, self.channels),
        ]);
        let input = recorder.input(&[BATCH, OH, OW, KH, KW, CH]);
        recorder.set_windowed_projection(input, &[2, 2], &[1, 1], &[1, 1]);
        let out = recorder.reduce(input, Monoid::Max, &[KH, KW]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::plain(input, F32));
        recorder.bind(OperandBindingSpec::plain(out, F32));
    }
}

struct ReduceFixture {
    rows: usize,
    reduced: usize,
}

impl Composable for ReduceFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        recorder.dims(&[(R, self.rows), (K, self.reduced)]);
        let input = recorder.input(&[R, K]);
        let out = recorder.reduce(input, Monoid::Sum, &[K]);
        recorder.output(out).dynamic(&[R, K]);
        recorder.bind(OperandBindingSpec::plain(input, F32));
        recorder.bind(OperandBindingSpec::plain(out, F32));
    }
}

struct ResampledFixture {
    batch: usize,
    oh: usize,
    ow: usize,
    channels: usize,
}

impl Composable for ResampledFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const BATCH: Dimension = Dimension(0);
        const OH: Dimension = Dimension(1);
        const OW: Dimension = Dimension(2);
        const TH: Dimension = Dimension(3);
        const TW: Dimension = Dimension(4);
        const CH: Dimension = Dimension(5);
        recorder.dims(&[
            (BATCH, self.batch),
            (OH, self.oh),
            (OW, self.ow),
            (TH, 2),
            (TW, 2),
            (CH, self.channels),
        ]);
        let input = recorder.input(&[BATCH, OH, OW, TH, TW, CH]);
        let axis = ResampleAxis {
            rational: ResampleRational {
                scale: 1,
                offset: 0,
                divisor: 2,
            },
            source_extent_count: 8,
        };
        recorder.set_resampled_projection(input, ResampleMode::Bilinear, &[axis, axis]);
        let out = recorder.reduce(input, Monoid::Sum, &[TH, TW]);
        recorder.output(out).dynamic(&[BATCH]);
        recorder.bind(OperandBindingSpec::plain(input, F32));
        recorder.bind(OperandBindingSpec::plain(out, F32));
    }
}

struct RandomFixture {
    values: usize,
}

impl Composable for RandomFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const VALUES: Dimension = Dimension(0);
        recorder.dims(&[(VALUES, self.values)]);
        let out = recorder.map_into(MapOp::Generate(PrngDistribution::Normal), &[], &[VALUES]);
        recorder.output(out).dynamic(&[VALUES]);
        recorder.bind(OperandBindingSpec::plain(out, F32));
    }
}

struct QuantizeFixture {
    work_items: usize,
    scheme: QuantScheme,
    has_coarser: bool,
}

impl Composable for QuantizeFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const WORK: Dimension = Dimension(0);
        recorder.dims(&[(WORK, self.work_items)]);
        let x = recorder.input(&[WORK]);
        let s = recorder.input(&[WORK]);
        let c = self.has_coarser.then(|| recorder.input(&[WORK]));
        let q = match c {
            Some(c_in) => recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: self.scheme,
                },
                &[x, s, c_in],
            ),
            None => recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: self.scheme,
                },
                &[x, s],
            ),
        };
        let s_out = recorder.map(MapOp::RoundScaleUp, &[s]);
        let c_out = c.map(|c_in| recorder.map(MapOp::Identity, &[c_in]));
        recorder.output(q);
        recorder.output(s_out);
        if let Some(co) = c_out {
            recorder.output(co);
        }
        recorder.dynamic(&[WORK]);
        recorder.bind_plain(x, F32);
        recorder.bind_plain(s, F32);
        recorder.bind(OperandBindingSpec::stored(
            q,
            ElemType::UInt(UIntKind::U32),
            self.scheme,
        ));
        recorder.bind_plain(s_out, F32);
        if let (Some(ci), Some(co)) = (c, c_out) {
            recorder.bind_plain(ci, F32);
            recorder.bind_plain(co, F32);
        }
    }
}

struct DequantizeFixture {
    work_items: usize,
    scheme: QuantScheme,
    has_coarser: bool,
}

impl Composable for DequantizeFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const WORK: Dimension = Dimension(0);
        recorder.dims(&[(WORK, self.work_items)]);
        let q = recorder.input(&[WORK]);
        let s = recorder.input(&[WORK]);
        let c = self.has_coarser.then(|| recorder.input(&[WORK]));
        let out = match c {
            Some(c_in) => recorder.map(MapOp::Cast, &[q, s, c_in]),
            None => recorder.map(MapOp::Cast, &[q, s]),
        };
        recorder.output(out).dynamic(&[WORK]);
        recorder.bind(OperandBindingSpec::stored(
            q,
            ElemType::UInt(UIntKind::U32),
            self.scheme,
        ));
        recorder.bind_plain(s, F32);
        if let Some(ci) = c {
            recorder.bind_plain(ci, F32);
        }
        recorder.bind_plain(out, F32);
    }
}

struct DequantizeTiledFixture {
    rows: usize,
    cols: usize,
}

impl Composable for DequantizeTiledFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const ROW: Dimension = Dimension(0);
        const COL: Dimension = Dimension(1);
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        recorder.dims(&[(ROW, self.rows), (COL, self.cols)]);
        let q = recorder.input(&[ROW, COL]);
        let out = recorder.map(MapOp::Cast, &[q]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::stored(
            q,
            ElemType::UInt(UIntKind::U32),
            scheme,
        ));
        recorder.bind_plain(out, F32);
    }
}

struct FftFixture {
    stage: FftStageKind,
    layout: FftLayout,
    work_count: usize,
    fft_len: usize,
}

impl Composable for FftFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const WORK: Dimension = Dimension(255);
        const AXIS: Dimension = Dimension(1);
        recorder.dims(&[(WORK, self.work_count), (AXIS, self.fft_len)]);
        let x = recorder.input(&[WORK, AXIS]);
        let y = recorder.domain_transform(
            DomainTransformKind::Fft {
                inverse: false,
                real: false,
                stage: self.stage,
                layout: self.layout,
                dim: AXIS,
            },
            &[x],
            &[WORK, AXIS],
        );
        recorder.output(y).dynamic(&[WORK]);
        recorder.bind_plain(x, F32);
        recorder.bind_plain(y, F32);
    }
}

struct TiledConvFixture {
    elem: ElemType,
    sum: ElemType,
    batch: usize,
    oh: usize,
    ow: usize,
    ci: usize,
    co: usize,
    bias: bool,
}

impl Composable for TiledConvFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const B: Dimension = Dimension(0);
        const CO: Dimension = Dimension(1);
        const CI: Dimension = Dimension(2);
        const OH: Dimension = Dimension(5);
        const TH: Dimension = Dimension(6);
        const OW: Dimension = Dimension(8);
        const TW: Dimension = Dimension(9);
        recorder.dims(&[
            (B, self.batch),
            (OH, self.oh),
            (OW, self.ow),
            (CO, self.co),
            (TH, 3),
            (TW, 3),
            (CI, self.ci),
        ]);
        let lhs = recorder.input(&[B, OH, OW, TH, TW, CI]);
        recorder.set_windowed_projection_with(
            lhs,
            &[1, 1],
            &[1, 1],
            &[1, 1],
            WindowDirection::Forward,
            false,
        );
        let rhs = recorder.input(&[CO, TH, TW, CI]);
        let prod = recorder.contract(lhs, rhs, Semiring::SumProd, &[TH, TW, CI]);
        let out = if self.bias {
            let bias = recorder.input(&[CO]);
            recorder.bind_plain(bias, self.elem);
            recorder.map(MapOp::Add, &[prod, bias])
        } else {
            prod
        };
        recorder.output(out).dynamic(&[B]);
        recorder.bind(OperandBindingSpec::plain(lhs, self.elem).with_inner_dim(CI));
        recorder.bind(OperandBindingSpec::plain(rhs, self.elem).with_inner_dim(CI));
        recorder.bind(
            OperandBindingSpec::plain(out, self.elem)
                .with_inner_dim(CO)
                .with_accumulator_elem(self.sum),
        );
    }
}

struct RadixTopKFixture {
    rows: usize,
    cols: usize,
    slots: usize,
}

impl Composable for RadixTopKFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const B: Dimension = Dimension(0);
        const R: Dimension = Dimension(1);
        const S: Dimension = Dimension(2);
        recorder.dims(&[(B, self.rows), (R, self.cols), (S, self.slots)]);
        let x = recorder.input(&[B, R]);
        let k = recorder.scalar();
        let (vals, idxs) = recorder.reduce_indexed(x, Algebra::TopK, &[R], &[B, S], Some(k));
        recorder.output(vals).output(idxs).dynamic(&[B, R, S]);
        recorder.bind_plain(x, F32);
        recorder.bind_plain(k, ElemType::UInt(UIntKind::U32));
        recorder.bind_plain(vals, F32);
        recorder.bind_plain(idxs, ElemType::UInt(UIntKind::U32));
    }
}

#[test]
fn cache_hits_allocate_zero_heap_memory_for_a_residual_rms_norm() {
    let hw = devices::h100();
    let problem = ResidualRmsNormFixture {
        rows: 16,
        dim: 1024,
    };

    for settings in [
        ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
        ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
    ] {
        let warm =
            PreparedLaunch::prepare_composable(&hw, &problem, &settings).expect("residual warms");
        let (hit, allocs) =
            count_allocations(|| PreparedLaunch::prepare_composable(&hw, &problem, &settings));
        assert_eq!(allocs, 0, "residual RMSNorm cache hit must not allocate");
        assert!(warm.ptr_eq(&hit.expect("residual hits")));
    }
}

#[test]
fn cache_hits_allocate_zero_heap_memory_across_all_four_op_families() {
    let hw = devices::h100();

    let rms = RmsNormFixture {
        rows: 16,
        dim: 1024,
    };
    let rms_settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
    let rms_warm = PreparedLaunch::prepare_composable(&hw, &rms, &rms_settings).expect("rms warms");
    let (rms_hit, rms_allocs) =
        count_allocations(|| PreparedLaunch::prepare_composable(&hw, &rms, &rms_settings));
    assert_eq!(
        rms_allocs, 0,
        "RMSNorm cache hit must perform 0 heap allocs"
    );
    assert!(rms_warm.ptr_eq(&rms_hit.expect("rms hits")));

    let swiglu = SwigluFixture {
        rows: 16,
        dim: 2048,
    };
    let swiglu_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
    let swiglu_warm =
        PreparedLaunch::prepare_composable(&hw, &swiglu, &swiglu_settings).expect("swiglu warms");
    let (swiglu_hit, swiglu_allocs) =
        count_allocations(|| PreparedLaunch::prepare_composable(&hw, &swiglu, &swiglu_settings));
    assert_eq!(
        swiglu_allocs, 0,
        "SwiGLU cache hit must perform 0 heap allocs"
    );
    assert!(swiglu_warm.ptr_eq(&swiglu_hit.expect("swiglu hits")));

    let pool = PoolFixture {
        batch: 2,
        oh: 16,
        ow: 16,
        channels: 64,
    };
    let pool_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
    let pool_warm =
        PreparedLaunch::prepare_composable(&hw, &pool, &pool_settings).expect("pool warms");
    let (pool_hit, pool_allocs) =
        count_allocations(|| PreparedLaunch::prepare_composable(&hw, &pool, &pool_settings));
    assert_eq!(pool_allocs, 0, "Pool cache hit must perform 0 heap allocs");
    assert!(pool_warm.ptr_eq(&pool_hit.expect("pool hits")));

    let reduce = ReduceFixture {
        rows: 8,
        reduced: 8192,
    };
    let reduce_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        reduce_mode: HypercubeReduceMode::LastArrival,
        ..HypercubeCompositionSettings::DEFAULT
    });
    let reduce_warm = PreparedLaunch::prepare_composable_with_workspace(
        &hw,
        &reduce,
        &reduce_settings,
        WorkspacePolicy::Unbounded,
    )
    .expect("reduce warms");
    let (reduce_hit, reduce_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &reduce,
            &reduce_settings,
            WorkspacePolicy::Unbounded,
        )
    });
    assert_eq!(
        reduce_allocs, 0,
        "Reduce cache hit must perform 0 heap allocs"
    );
    assert!(reduce_warm.ptr_eq(&reduce_hit.expect("reduce hits")));

    let resampled = ResampledFixture {
        batch: 2,
        oh: 16,
        ow: 16,
        channels: 16,
    };
    let resampled_settings = ScopeSettings::Cube(CubeCompositionSettings {
        planes_per_cube_count: 4,
        rows_per_plane_count: Some(2),
        cols_per_unit_count: Some(1),
        stage_input: true,
        ..CubeCompositionSettings::DEFAULT
    });
    let resampled_warm = PreparedLaunch::prepare_composable(&hw, &resampled, &resampled_settings)
        .expect("resampled warms");
    let (resampled_hit, resampled_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable(&hw, &resampled, &resampled_settings)
    });
    assert_eq!(
        resampled_allocs, 0,
        "Resampled cache hit must perform 0 heap allocs"
    );
    assert!(resampled_warm.ptr_eq(&resampled_hit.expect("resampled hits")));

    let random = RandomFixture { values: 4096 };
    for random_settings in [
        ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
        ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
    ] {
        let random_warm = PreparedLaunch::prepare_composable(&hw, &random, &random_settings)
            .expect("random warms");
        let (random_hit, random_allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable(&hw, &random, &random_settings)
        });
        assert_eq!(
            random_allocs, 0,
            "Random cache hit must perform 0 heap allocs"
        );
        assert!(random_warm.ptr_eq(&random_hit.expect("random hits")));
    }

    let one_level = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
        .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
    let two_level = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0)).with_levels([
        BlockScale::per_block([32], ScaleDtype::F32),
        BlockScale::per_tensor(ScaleDtype::F32),
    ]);
    let unit_settings = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);

    for (scheme, has_coarser) in [(one_level, false), (two_level, true)] {
        let q = QuantizeFixture {
            work_items: 1024,
            scheme,
            has_coarser,
        };
        let q_warm =
            PreparedLaunch::prepare_composable(&hw, &q, &unit_settings).expect("quantize warms");
        let (q_hit, q_allocs) =
            count_allocations(|| PreparedLaunch::prepare_composable(&hw, &q, &unit_settings));
        assert_eq!(q_allocs, 0, "Quantize cache hit must perform 0 heap allocs");
        assert!(q_warm.ptr_eq(&q_hit.expect("quantize hits")));

        let dq = DequantizeFixture {
            work_items: 1024,
            scheme,
            has_coarser,
        };
        let dq_warm =
            PreparedLaunch::prepare_composable(&hw, &dq, &unit_settings).expect("dequantize warms");
        let (dq_hit, dq_allocs) =
            count_allocations(|| PreparedLaunch::prepare_composable(&hw, &dq, &unit_settings));
        assert_eq!(
            dq_allocs, 0,
            "Dequantize cache hit must perform 0 heap allocs"
        );
        assert!(dq_warm.ptr_eq(&dq_hit.expect("dequantize hits")));
    }

    let dq_tiled = DequantizeTiledFixture {
        rows: 128,
        cols: 128,
    };
    let cube_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
    let dq_tiled_warm = PreparedLaunch::prepare_composable(&hw, &dq_tiled, &cube_settings)
        .expect("dequantize_tiled warms");
    let (dq_tiled_hit, dq_tiled_allocs) =
        count_allocations(|| PreparedLaunch::prepare_composable(&hw, &dq_tiled, &cube_settings));
    assert_eq!(
        dq_tiled_allocs, 0,
        "DequantizeTiled cache hit must perform 0 heap allocs"
    );
    assert!(dq_tiled_warm.ptr_eq(&dq_tiled_hit.expect("dequantize_tiled hits")));

    for (stage, layout, settings, work_count, fft_len) in [
        (
            FftStageKind::Direct,
            FftLayout::Planar,
            cube_settings,
            16,
            512,
        ),
        (
            FftStageKind::FourStepRadix1,
            FftLayout::Interleaved,
            cube_settings,
            64,
            128,
        ),
        (
            FftStageKind::FourStepRadix2,
            FftLayout::Planar,
            cube_settings,
            64,
            128,
        ),
        (
            FftStageKind::FourStepTranspose,
            FftLayout::Interleaved,
            unit_settings,
            8192,
            1,
        ),
        (
            FftStageKind::RealPack,
            FftLayout::Planar,
            unit_settings,
            4096,
            1,
        ),
        (
            FftStageKind::RealPost,
            FftLayout::Interleaved,
            unit_settings,
            4112,
            1,
        ),
        (
            FftStageKind::RealPre,
            FftLayout::Interleaved,
            unit_settings,
            4096,
            1,
        ),
        (
            FftStageKind::RealUnpack,
            FftLayout::Planar,
            unit_settings,
            4096,
            1,
        ),
    ] {
        let fft = FftFixture {
            stage,
            layout,
            work_count,
            fft_len,
        };
        let fft_warm = PreparedLaunch::prepare_composable(&hw, &fft, &settings)
            .unwrap_or_else(|e| panic!("FFT {stage:?} warms: {e:?}"));
        let (fft_hit, fft_allocs) =
            count_allocations(|| PreparedLaunch::prepare_composable(&hw, &fft, &settings));
        assert_eq!(
            fft_allocs, 0,
            "FFT {stage:?} cache hit must perform 0 heap allocs"
        );
        assert!(fft_warm.ptr_eq(&fft_hit.expect("FFT hits")));
    }

    let plane_settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
    for bias in [false, true] {
        let conv_f16 = TiledConvFixture {
            elem: F16,
            sum: F32,
            batch: 4,
            oh: 16,
            ow: 16,
            ci: 64,
            co: 64,
            bias,
        };
        let cube_warm = PreparedLaunch::prepare_composable(&hw, &conv_f16, &cube_settings)
            .expect("tiled conv cube warms");
        let (cube_hit, cube_allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable(&hw, &conv_f16, &cube_settings)
        });
        assert_eq!(
            cube_allocs, 0,
            "TiledConv CubeStaged (bias={bias}) cache hit must perform 0 heap allocs"
        );
        assert!(cube_warm.ptr_eq(&cube_hit.expect("tiled conv cube hits")));

        let conv_f32 = TiledConvFixture {
            elem: F32,
            sum: F32,
            ..conv_f16
        };
        let plane_warm = PreparedLaunch::prepare_composable(&hw, &conv_f32, &plane_settings)
            .expect("tiled conv plane warms");
        let (plane_hit, plane_allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable(&hw, &conv_f32, &plane_settings)
        });
        assert_eq!(
            plane_allocs, 0,
            "TiledConv PlaneWindow (bias={bias}) cache hit must perform 0 heap allocs"
        );
        assert!(plane_warm.ptr_eq(&plane_hit.expect("tiled conv plane hits")));
    }

    let radix_topk = RadixTopKFixture {
        rows: 8,
        cols: 8192,
        slots: 64,
    };
    let cube_radix_settings = ScopeSettings::Cube(CubeCompositionSettings {
        top_k_method: CubeTopKMethod::Radix,
        ..CubeCompositionSettings::DEFAULT
    });
    let cube_radix_warm =
        PreparedLaunch::prepare_composable(&hw, &radix_topk, &cube_radix_settings)
            .expect("CubeRadixTopK warms");
    let (cube_radix_hit, cube_radix_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable(&hw, &radix_topk, &cube_radix_settings)
    });
    assert_eq!(
        cube_radix_allocs, 0,
        "CubeRadixTopK cache hit must perform 0 heap allocs"
    );
    assert!(cube_radix_warm.ptr_eq(&cube_radix_hit.expect("CubeRadixTopK hits")));

    let hc_radix_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        top_k_method: CubeTopKMethod::Radix,
        ..HypercubeCompositionSettings::DEFAULT
    });
    let hc_radix_warm = PreparedLaunch::prepare_composable_with_workspace(
        &hw,
        &radix_topk,
        &hc_radix_settings,
        WorkspacePolicy::Unbounded,
    )
    .expect("HypercubeRadixTopK warms");
    let (hc_radix_hit, hc_radix_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &radix_topk,
            &hc_radix_settings,
            WorkspacePolicy::Unbounded,
        )
    });
    assert_eq!(
        hc_radix_allocs, 0,
        "HypercubeRadixTopK cache hit must perform 0 heap allocs"
    );
    assert!(hc_radix_warm.ptr_eq(&hc_radix_hit.expect("HypercubeRadixTopK hits")));

    // Tiled contractions, region-epilogue contractions, plane tile cast, and hypercube contraction.
    let tiled_matmul = TiledMatmulFixture::new(128, 128, 128);
    let cube_staged_settings = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Staged {
            microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
            fill_engine: CubeFillEngineKind::Auto,
            filling_planes_count: 0,
            store: CubeTiledStoreKind::Fragments,
            cube_order: CubeOrder::RowMajor,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    let tiled_warm = PreparedLaunch::prepare_composable(&hw, &tiled_matmul, &cube_staged_settings)
        .expect("CubeStaged tiled matmul warms");
    let (tiled_hit, tiled_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable(&hw, &tiled_matmul, &cube_staged_settings)
    });
    assert_eq!(
        tiled_allocs, 0,
        "CubeStaged tiled matmul cache hit must perform 0 heap allocs"
    );
    assert!(tiled_warm.ptr_eq(&tiled_hit.expect("CubeStaged tiled matmul hits")));

    let hc_matmul_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        contract: Some(HypercubeTiledContractSettings::Staged {
            microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
            cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
        }),
        ..HypercubeCompositionSettings::DEFAULT
    });
    let hc_matmul_warm = PreparedLaunch::prepare_composable_with_workspace(
        &hw,
        &tiled_matmul,
        &hc_matmul_settings,
        WorkspacePolicy::Unbounded,
    )
    .expect("HypercubeStaged tiled matmul warms");
    let (hc_matmul_hit, hc_matmul_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &tiled_matmul,
            &hc_matmul_settings,
            WorkspacePolicy::Unbounded,
        )
    });
    assert_eq!(
        hc_matmul_allocs, 0,
        "HypercubeStaged tiled matmul cache hit must perform 0 heap allocs"
    );
    assert!(hc_matmul_warm.ptr_eq(&hc_matmul_hit.expect("HypercubeStaged tiled matmul hits")));

    let packed_matmul = PackedTiledMatmulFixture::new(4, 128, 256);
    let plane_shuffle_settings = ScopeSettings::Plane(PlaneCompositionSettings {
        stage: Some(PlaneStageSettings::ShuffleContract(
            PlaneShuffleContractSettings {
                microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
                plane_count: NonZeroUsize::new(4).unwrap(),
                planes_per_worker_count: None,
            },
        )),
        ..PlaneCompositionSettings::DEFAULT
    });
    let packed_warm =
        PreparedLaunch::prepare_composable(&hw, &packed_matmul, &plane_shuffle_settings)
            .expect("PlaneShuffle packed matmul warms");
    let (packed_hit, packed_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable(&hw, &packed_matmul, &plane_shuffle_settings)
    });
    assert_eq!(
        packed_allocs, 0,
        "PlaneShuffle packed matmul cache hit must perform 0 heap allocs"
    );
    assert!(packed_warm.ptr_eq(&packed_hit.expect("PlaneShuffle packed matmul hits")));

    let plane_cast = PlaneTileCastCacheFixture::new(256, 128);
    let plane_cast_settings = ScopeSettings::Plane(PlaneCompositionSettings {
        stage: Some(PlaneStageSettings::TileCast(PlaneTileCastSettings {
            microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
            plane_count: NonZeroUsize::new(4).unwrap(),
        })),
        ..PlaneCompositionSettings::DEFAULT
    });
    let cast_warm = PreparedLaunch::prepare_composable(&hw, &plane_cast, &plane_cast_settings)
        .expect("PlaneTileCast warms");
    let (cast_hit, cast_allocs) = count_allocations(|| {
        PreparedLaunch::prepare_composable(&hw, &plane_cast, &plane_cast_settings)
    });
    assert_eq!(
        cast_allocs, 0,
        "PlaneTileCast cache hit must perform 0 heap allocs"
    );
    assert!(cast_warm.ptr_eq(&cast_hit.expect("PlaneTileCast hits")));

    let blackwell = devices::rtx_pro_6000();
    let region_settings = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Staged {
            microkernel: CubeStagedMatmulMicrokernelSettings::in_steps(
                (2, 4),
                (2, 2),
                Pipelining::DOUBLE,
            )
            .stage_steps(2),
            fill_engine: CubeFillEngineKind::Auto,
            filling_planes_count: 0,
            store: CubeTiledStoreKind::Region,
            cube_order: CubeOrder::RowMajor,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    for (label, with_amax, nvfp4) in [
        ("float", false, false),
        ("amax", true, false),
        ("nvfp4", false, true),
    ] {
        let region_fixture = RegionContractCacheFixture::new(64, 128, 256, with_amax, nvfp4);
        let warm =
            PreparedLaunch::prepare_composable(&blackwell, &region_fixture, &region_settings)
                .unwrap_or_else(|e| panic!("CubeRegionContract {label} warms: {e:?}"));
        let (hit, allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable(&blackwell, &region_fixture, &region_settings)
        });
        assert_eq!(
            allocs, 0,
            "CubeRegionContract {label} cache hit must perform 0 heap allocs"
        );
        assert!(warm.ptr_eq(&hit.expect("CubeRegionContract hits")));
    }

    // Cache isolation: warming TMA-store with `contract = None` must NOT allow a subsequent
    // call with `Some(&SinkContract::default())` to succeed from cache.
    let tma_store_settings = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Staged {
            microkernel: CubeStagedMatmulMicrokernelSettings::boxed(
                cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings::grid(
                    2, 4, 4,
                ),
                cubek_microkernel::matmul::cube::MatmulPlaneLayout::new(2, 2),
            )
            .pipelined(Pipelining::TRIPLE),
            fill_engine: CubeFillEngineKind::Tma,
            filling_planes_count: 1,
            store: CubeTiledStoreKind::Tma,
            cube_order: CubeOrder::RowMajor,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    let tma_fixture = TiledMatmulFixture::col_rhs(128, 128, 128);
    PreparedLaunch::prepare_composable(&hw, &tma_fixture, &tma_store_settings)
        .expect("TMA-store warms without sink contract");
    let sink_contract = SinkContract::default();
    let tma_sink_err = PreparedLaunch::prepare_composable_with_contract(
        &hw,
        &tma_fixture,
        &tma_store_settings,
        WorkspacePolicy::Absent,
        Some(&sink_contract),
    )
    .expect_err("TMA-store warmed without contract must still decline SinkContract");
    assert_eq!(tma_sink_err, SinkError::SinkUnsupported.into_decline());

    // Cache isolation: warming HypercubeStaged with WorkspacePolicy::Unbounded must NOT allow
    // Absent or tiny Bounded workspaces to bypass validation.
    let hc_absent_err = PreparedLaunch::prepare_composable_with_workspace(
        &hw,
        &tiled_matmul,
        &hc_matmul_settings,
        WorkspacePolicy::Absent,
    )
    .expect_err("HypercubeStaged must still decline WorkspacePolicy::Absent after warm");
    assert_eq!(hc_absent_err, MATMUL_WORKSPACE_REQUIRED);

    let tiny = WorkspaceBudget {
        value_count: 1,
        index_count: 0,
        arrival_count: 1,
        partials_start_bytes: 0,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: 0,
    };
    let hc_tiny_err = PreparedLaunch::prepare_composable_with_workspace(
        &hw,
        &tiled_matmul,
        &hc_matmul_settings,
        WorkspacePolicy::Bounded(tiny),
    )
    .expect_err("HypercubeStaged must still decline tiny Bounded workspace after warm");
    assert_eq!(hc_tiny_err, MATMUL_WORKSPACE_TOO_SMALL);
}

struct TiledMatmulFixture {
    m: usize,
    n: usize,
    k: usize,
    rhs_col: bool,
    lhs_align: ElemAlignment,
    rhs_align: ElemAlignment,
    out_align: ElemAlignment,
}

impl TiledMatmulFixture {
    fn new(m: usize, n: usize, k: usize) -> Self {
        Self {
            m,
            n,
            k,
            rhs_col: false,
            lhs_align: ElemAlignment::dense_rows(k),
            rhs_align: ElemAlignment::dense_rows(n),
            out_align: ElemAlignment::dense_rows(n),
        }
    }

    fn col_rhs(m: usize, n: usize, k: usize) -> Self {
        Self {
            m,
            n,
            k,
            rhs_col: true,
            lhs_align: ElemAlignment::dense_rows(k),
            rhs_align: ElemAlignment::dense_rows(k),
            out_align: ElemAlignment::dense_rows(n),
        }
    }
}

impl Composable for TiledMatmulFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.m), (N, self.n), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = match self.rhs_col {
            true => recorder.input(&[N, K]),
            false => recorder.input(&[K, N]),
        };
        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.output(out);
        recorder.bind(
            OperandBindingSpec::plain(lhs, F16)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: self.lhs_align,
                    start_bytes: 0,
                }),
        );
        let rhs_inner = match self.rhs_col {
            true => K,
            false => N,
        };
        recorder.bind(
            OperandBindingSpec::plain(rhs, F16)
                .with_inner_dim(rhs_inner)
                .with_placement(Placement {
                    elem_alignment: self.rhs_align,
                    start_bytes: 0,
                }),
        );
        recorder.bind(
            OperandBindingSpec::plain(out, F16)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: self.out_align,
                    start_bytes: 0,
                }),
        );
    }
}

struct PackedTiledMatmulFixture {
    m: usize,
    n: usize,
    k: usize,
    scheme: QuantScheme,
    order: TileOrder,
    lhs_align: ElemAlignment,
    out_align: ElemAlignment,
}

impl PackedTiledMatmulFixture {
    fn new(m: usize, n: usize, k: usize) -> Self {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 128x8 tile order");
        Self {
            m,
            n,
            k,
            scheme,
            order,
            lhs_align: ElemAlignment::dense_rows(k),
            out_align: ElemAlignment::dense_rows(n),
        }
    }
}

impl Composable for PackedTiledMatmulFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.m), (N, self.n), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = recorder.input(&[K, N]);
        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.output(out);
        recorder.bind(
            OperandBindingSpec::plain(lhs, F16)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: self.lhs_align,
                    start_bytes: 0,
                }),
        );
        recorder.bind(
            OperandBindingSpec::stored(rhs, F16, self.scheme)
                .with_inner_dim(K)
                .with_tile_order(self.order)
                .with_stored_tile(StoredTileSpec {
                    tile_row_count: 8,
                    tile_col_count: 128,
                }),
        );
        recorder.bind(
            OperandBindingSpec::plain(out, F16)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: self.out_align,
                    start_bytes: 0,
                }),
        );
    }
}

struct PlaneTileCastCacheFixture {
    k: usize,
    n: usize,
    scheme: QuantScheme,
    order: TileOrder,
    out_align: ElemAlignment,
}

impl PlaneTileCastCacheFixture {
    fn new(k: usize, n: usize) -> Self {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 128x8 tile order");
        Self {
            k,
            n,
            scheme,
            order,
            out_align: ElemAlignment::dense_rows(n),
        }
    }
}

impl Composable for PlaneTileCastCacheFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(K, self.k), (N, self.n)]);
        let packed = recorder.input(&[K, N]);
        let out = recorder.map(MapOp::Cast, &[packed]);
        recorder.output(out);
        recorder.bind(
            OperandBindingSpec::stored(packed, F16, self.scheme)
                .with_inner_dim(K)
                .with_tile_order(self.order),
        );
        recorder.bind(
            OperandBindingSpec::plain(out, F16)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: self.out_align,
                    start_bytes: 0,
                }),
        );
    }
}

struct RegionContractCacheFixture {
    m: usize,
    n_half: usize,
    k: usize,
    with_amax: bool,
    nvfp4: bool,
    scheme: QuantScheme,
    target_scheme: QuantScheme,
    order: TileOrder,
    lhs_align: ElemAlignment,
    out_align: ElemAlignment,
}

impl RegionContractCacheFixture {
    fn new(m: usize, n_half: usize, k: usize, with_amax: bool, nvfp4: bool) -> Self {
        let scheme = tile_order::nvfp4_scheme();
        let target_scheme = QuantScheme::nvfp4();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 tile order")
            .in_roles(ColumnRoles::Pairs);
        Self {
            m,
            n_half,
            k,
            with_amax,
            nvfp4,
            scheme,
            target_scheme,
            order,
            lhs_align: ElemAlignment::dense_rows(k),
            out_align: ElemAlignment::dense_rows(n_half),
        }
    }
}

impl Composable for RegionContractCacheFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.m), (S, 2), (N, self.n_half), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = recorder.input(&[K, S, N]);
        recorder.set_roles(rhs, ColumnRoles::Pairs);
        let proj = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.set_roles(proj, ColumnRoles::Pairs);
        let gate = recorder.restrict(proj, S, 0);
        let up = recorder.restrict(proj, S, 1);
        let silu = recorder.map(MapOp::Silu, &[gate]);
        let gated = recorder.map(MapOp::Mul, &[silu, up]);
        recorder.bind(
            OperandBindingSpec::plain(lhs, F16)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: self.lhs_align,
                    start_bytes: 0,
                }),
        );
        recorder.bind(
            OperandBindingSpec::stored(rhs, F16, self.scheme)
                .with_inner_dim(K)
                .with_tile_order(self.order)
                .with_stored_tile(StoredTileSpec {
                    tile_row_count: 8,
                    tile_col_count: 128,
                }),
        );
        if self.nvfp4 {
            let q = recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: self.target_scheme,
                },
                &[gated],
            );
            recorder.output(q);
            recorder.bind(OperandBindingSpec::stored(q, F16, self.target_scheme));
        } else {
            recorder.output(gated);
            recorder.bind(
                OperandBindingSpec::plain(gated, F16)
                    .with_inner_dim(N)
                    .with_placement(Placement {
                        elem_alignment: self.out_align,
                        start_bytes: 0,
                    }),
            );
            if self.with_amax {
                let amax = recorder.reduce(gated, Algebra::FiniteMaxAbs, &[M, N]);
                recorder.output(amax);
                recorder.bind_plain(amax, F32);
            }
        }
    }
}

struct DualContractCacheFixture {
    seq_q: usize,
    seq_kv: usize,
    visibility: BandVisibility,
}

impl Composable for DualContractCacheFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S as STEP};
        recorder.dims(&[
            (B, 2),
            (KV, 4),
            (G, 2),
            (Q, self.seq_q),
            (STEP, self.seq_kv),
            (D, 64),
            (DV, 64),
        ]);
        let q = recorder.input(&[B, KV, G, Q, D]);
        let k = recorder.input(&[B, KV, STEP, D]);
        let v = recorder.input(&[B, KV, STEP, DV]);
        let scale = recorder.scalar();
        let raw = recorder.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = recorder.map(MapOp::Mul, &[raw, scale]);
        let masked = recorder.map(
            MapOp::BandMask {
                visibility: self.visibility,
                has_external_mask: false,
                has_lengths: true,
            },
            &[scaled],
        );
        let probs = recorder.reduce_into(
            masked,
            Algebra::OnlineSoftmax,
            &[STEP],
            &[B, KV, G, Q, STEP],
            None,
        );
        let out = recorder.contract(probs, v, Semiring::SumProd, &[STEP]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::plain(q, F16).with_inner_dim(D));
        recorder.bind(OperandBindingSpec::plain(k, F16).with_inner_dim(D));
        recorder.bind(OperandBindingSpec::plain(v, F16).with_inner_dim(DV));
        recorder.bind(OperandBindingSpec::plain(out, F16).with_inner_dim(DV));
    }
}

#[derive(Clone, Copy)]
enum GradCacheRole {
    Row,
    Col,
    Joint,
}

struct DualContractGradCacheFixture {
    role: GradCacheRole,
}

impl Composable for DualContractGradCacheFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S as STEP};
        recorder.dims(&[
            (B, 2),
            (KV, 4),
            (G, 2),
            (Q, 64),
            (STEP, 64),
            (D, 64),
            (DV, 64),
        ]);
        let q = recorder.input(&[B, KV, G, Q, D]);
        let k = recorder.input(&[B, KV, STEP, D]);
        let v = recorder.input(&[B, KV, STEP, DV]);
        let d_o = recorder.input(&[B, KV, G, Q, DV]);
        let lse = recorder.input(&[B, KV, G, Q]);
        let scale = recorder.scalar();
        let raw = recorder.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = recorder.map(MapOp::Mul, &[raw, scale]);
        let shifted = recorder.map(MapOp::Sub, &[scaled, lse]);
        let p = recorder.map(MapOp::Exp2, &[shifted]);
        let d_p = recorder.contract(d_o, v, Semiring::SumProd, &[DV]);
        recorder.bind(OperandBindingSpec::plain(q, F16).with_inner_dim(D));
        recorder.bind(OperandBindingSpec::plain(k, F16).with_inner_dim(D));
        recorder.bind(OperandBindingSpec::plain(v, F16).with_inner_dim(DV));
        recorder.bind(OperandBindingSpec::plain(d_o, F16).with_inner_dim(DV));
        recorder.bind_plain(lse, F32);

        let delta = match self.role {
            GradCacheRole::Row => {
                let o = recorder.input(&[B, KV, G, Q, DV]);
                recorder.bind(OperandBindingSpec::plain(o, F16).with_inner_dim(DV));
                let prod = recorder.map(MapOp::Mul, &[o, d_o]);
                recorder.reduce(prod, Monoid::Sum, &[DV])
            }
            GradCacheRole::Col | GradCacheRole::Joint => {
                let d = recorder.input(&[B, KV, G, Q]);
                recorder.bind_plain(d, F32);
                d
            }
        };
        let centered = recorder.map(MapOp::Sub, &[d_p, delta]);
        let d_s_raw = recorder.map(MapOp::Mul, &[p, centered]);
        let d_s = recorder.map(MapOp::Mul, &[d_s_raw, scale]);
        match self.role {
            GradCacheRole::Row => {
                let d_q = recorder.contract(d_s, k, Semiring::SumProd, &[STEP]);
                recorder.output(d_q);
                recorder.bind(OperandBindingSpec::plain(d_q, F16).with_inner_dim(D));
            }
            GradCacheRole::Col => {
                let d_k = recorder.contract(d_s, q, Semiring::SumProd, &[G, Q]);
                let d_v = recorder.contract(p, d_o, Semiring::SumProd, &[G, Q]);
                recorder.output(d_k).output(d_v);
                recorder.bind(OperandBindingSpec::plain(d_k, F16).with_inner_dim(D));
                recorder.bind(OperandBindingSpec::plain(d_v, F16).with_inner_dim(DV));
            }
            GradCacheRole::Joint => {
                let d_k = recorder.contract(d_s, q, Semiring::SumProd, &[G, Q]);
                let d_v = recorder.contract(p, d_o, Semiring::SumProd, &[G, Q]);
                let d_q = recorder.contract(d_s, k, Semiring::SumProd, &[STEP]);
                recorder.output(d_k).output(d_v).output(d_q);
                recorder.bind(OperandBindingSpec::plain(d_k, F16).with_inner_dim(D));
                recorder.bind(OperandBindingSpec::plain(d_v, F16).with_inner_dim(DV));
                recorder.bind(OperandBindingSpec::plain(d_q, F16).with_inner_dim(D));
            }
        }
    }
}

#[test]
fn cache_hits_allocate_zero_heap_memory_for_dual_contract_and_dual_contract_grad() {
    let hw = devices::h100();

    let fwd = DualContractCacheFixture {
        seq_q: 64,
        seq_kv: 128,
        visibility: BandVisibility::Causal {
            anchor: BandAnchor::Last,
        },
    };
    for (label, settings, ws) in [
        (
            "dual_contract_unit",
            ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
            WorkspacePolicy::Absent,
        ),
        (
            "dual_contract_cube_staged",
            ScopeSettings::Cube(CubeCompositionSettings {
                dual_contract: Some(CubeDualContractSettings::Staged {
                    microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                    row_order: DualContractRowOrder::LastFirst,
                }),
                ..CubeCompositionSettings::DEFAULT
            }),
            WorkspacePolicy::Absent,
        ),
        (
            "dual_contract_cube_unstaged",
            ScopeSettings::Cube(CubeCompositionSettings {
                dual_contract: Some(CubeDualContractSettings::Unstaged {
                    microkernel: CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    row_order: DualContractRowOrder::InOrder,
                }),
                ..CubeCompositionSettings::DEFAULT
            }),
            WorkspacePolicy::Absent,
        ),
    ] {
        let warm = PreparedLaunch::prepare_composable_with_workspace(&hw, &fwd, &settings, ws)
            .unwrap_or_else(|e| panic!("{label} warms: {e:?}"));
        let (hit, allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable_with_workspace(&hw, &fwd, &settings, ws)
        });
        assert_eq!(allocs, 0, "{label} cache hit must perform 0 heap allocs");
        assert!(warm.ptr_eq(&hit.expect("hits")));
    }

    let fwd_decode = DualContractCacheFixture {
        seq_q: 1,
        seq_kv: 2048,
        visibility: BandVisibility::All,
    };
    for (label, settings) in [
        (
            "dual_contract_hc_last_arrival_staged",
            ScopeSettings::Hypercube(HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                    microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
                }),
                ..HypercubeCompositionSettings::DEFAULT
            }),
        ),
        (
            "dual_contract_hc_last_arrival_unstaged",
            ScopeSettings::Hypercube(HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
                }),
                ..HypercubeCompositionSettings::DEFAULT
            }),
        ),
    ] {
        let warm = PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &fwd_decode,
            &settings,
            WorkspacePolicy::Unbounded,
        )
        .unwrap_or_else(|e| panic!("{label} warms: {e:?}"));
        let (hit, allocs) = count_allocations(|| {
            PreparedLaunch::prepare_composable_with_workspace(
                &hw,
                &fwd_decode,
                &settings,
                WorkspacePolicy::Unbounded,
            )
        });
        assert_eq!(allocs, 0, "{label} cache hit must perform 0 heap allocs");
        assert!(warm.ptr_eq(&hit.expect("hits")));
    }

    let row_grad = DualContractGradCacheFixture {
        role: GradCacheRole::Row,
    };
    let col_grad = DualContractGradCacheFixture {
        role: GradCacheRole::Col,
    };
    let joint_grad = DualContractGradCacheFixture {
        role: GradCacheRole::Joint,
    };
    for (label, fixture, settings) in [
        (
            "dual_grad_cube_row",
            &row_grad,
            ScopeSettings::Cube(CubeCompositionSettings {
                dual_contract_grad: Some(CubeDualContractGradSettings::Row {
                    microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                    pipelining: Pipelining::SINGLE,
                }),
                ..CubeCompositionSettings::DEFAULT
            }),
        ),
        (
            "dual_grad_cube_col",
            &col_grad,
            ScopeSettings::Cube(CubeCompositionSettings {
                dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                    microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                    pipelining: Pipelining::SINGLE,
                    heads_apart: true,
                }),
                ..CubeCompositionSettings::DEFAULT
            }),
        ),
        (
            "dual_grad_hc_joint",
            &joint_grad,
            HypercubeColGradMicrokernel::settings(&hw)
                .into_iter()
                .map(|microkernel| {
                    ScopeSettings::Hypercube(HypercubeCompositionSettings {
                        dual_contract_grad: Some(HypercubeDualContractGradSettings {
                            microkernel,
                            pipelining: Pipelining::SINGLE,
                            heads_apart: true,
                        }),
                        ..HypercubeCompositionSettings::DEFAULT
                    })
                })
                .find(|s| PreparedLaunch::prepare_composable(&hw, &joint_grad, s).is_ok())
                .expect("at least one listed hypercube JointGrad setting prepares on h100"),
        ),
    ] {
        let warm = PreparedLaunch::prepare_composable(&hw, fixture, &settings)
            .unwrap_or_else(|e| panic!("{label} warms: {e:?}"));
        let (hit, allocs) =
            count_allocations(|| PreparedLaunch::prepare_composable(&hw, fixture, &settings));
        assert_eq!(allocs, 0, "{label} cache hit must perform 0 heap allocs");
        assert!(warm.ptr_eq(&hit.expect("hits")));
    }
}
