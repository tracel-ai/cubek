//! CPU microbenchmark measuring structural planner cache hit latency across row-reduction,
//! pointwise map, windowed reduction, and standalone reduction compositions with runtime
//! dimensions prevented from constant folding via `black_box`.

use core::hint::black_box;
use std::time::Instant;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid};
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
    PlaneCompositionSettings, ScopeSettings,
};
use cubek_compose::{Composable, CompositionRecorder, PreparedLaunch, WorkspacePolicy};
use cubek_std::devices;

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const ITERATIONS: usize = 500_000;

struct RmsNormCase {
    rows: usize,
    dim: usize,
    elem: ElemType,
}
impl Composable for RmsNormCase {
    #[inline]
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
        recorder.bind_plain(x, self.elem);
        recorder.bind_plain(w, self.elem);
        recorder.bind_plain(out, self.elem);
    }
}

struct SwigluCase {
    rows: usize,
    dim: usize,
    elem: ElemType,
}
impl Composable for SwigluCase {
    #[inline]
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
        recorder.bind_plain(input, self.elem);
        recorder.bind_plain(out, self.elem);
    }
}

struct PoolCase {
    batch: usize,
    oh: usize,
    ow: usize,
    channels: usize,
    elem: ElemType,
}
impl Composable for PoolCase {
    #[inline]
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
        recorder.bind_plain(input, self.elem);
        recorder.bind_plain(out, self.elem);
    }
}

struct ReduceCase {
    rows: usize,
    reduced: usize,
    elem: ElemType,
}
impl Composable for ReduceCase {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        recorder.dims(&[(R, self.rows), (K, self.reduced)]);
        let input = recorder.input(&[R, K]);
        let out = recorder.reduce(input, Monoid::Sum, &[K]);
        recorder.output(out).dynamic(&[R, K]);
        recorder.bind_plain(input, self.elem);
        recorder.bind_plain(out, self.elem);
    }
}

fn measure<P: Composable>(
    label: &str,
    hw: &cubek_std::Hardware,
    problem: &P,
    settings: &ScopeSettings,
    workspace: WorkspacePolicy,
) {
    let warm = PreparedLaunch::prepare_composable_with_workspace(hw, problem, settings, workspace)
        .expect("warmup prepares");
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let hit = PreparedLaunch::prepare_composable_with_workspace(
            black_box(hw),
            black_box(problem),
            black_box(settings),
            workspace,
        )
        .expect("cache hit");
        black_box(hit);
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    let ns_per_hit = elapsed_ns / ITERATIONS as f64;
    println!(
        "{label:20}: {ns_per_hit:6.2} ns/hit (width={})",
        warm.width()
    );
}

fn main() {
    let hw = devices::h100();
    measure(
        "rms_norm_plane",
        &hw,
        &RmsNormCase {
            rows: 16,
            dim: 1024,
            elem: F16,
        },
        &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
        WorkspacePolicy::Absent,
    );
    measure(
        "swiglu_cube",
        &hw,
        &SwigluCase {
            rows: 16,
            dim: 2048,
            elem: F16,
        },
        &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        WorkspacePolicy::Absent,
    );
    measure(
        "pool_cube",
        &hw,
        &PoolCase {
            batch: 2,
            oh: 16,
            ow: 16,
            channels: 64,
            elem: F32,
        },
        &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        WorkspacePolicy::Absent,
    );
    measure(
        "reduce_hypercube",
        &hw,
        &ReduceCase {
            rows: 8,
            reduced: 8192,
            elem: F32,
        },
        &ScopeSettings::Hypercube(HypercubeCompositionSettings {
            reduce_mode: HypercubeReduceMode::LastArrival,
            ..HypercubeCompositionSettings::DEFAULT
        }),
        WorkspacePolicy::Unbounded,
    );
}
