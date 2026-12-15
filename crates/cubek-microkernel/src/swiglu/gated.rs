use cubecl::{self as cubecl, cube, prelude::*};

/// Gate threshold below which `(-gate).exp()` overflows `f32` to `+Inf`, so `silu(gate) = 0.0`.
const SILU_UNDERFLOW_GATE: f32 = -88.7f32;

/// `gate · sigmoid(gate) · up` in `f32`.
#[cube]
pub fn silu_mul(gate: f32, up: f32) -> f32 {
    let silu = select(
        gate < SILU_UNDERFLOW_GATE,
        0.0f32,
        gate / (1.0f32 + (-gate).exp()),
    );
    silu * up
}

/// `g · sigmoid(g) · u` per element of the vector, in `f32`. The elements are walked explicitly,
/// as a packed product's unpack does, so only scalar float intrinsics are needed.
#[cube(harness)]
pub fn gated<E: Float, N: Size>(gate: Vector<E, N>, up: Vector<E, N>) -> Vector<E, N> {
    let mut out = Vector::<E, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        let g = f32::cast_from(gate.extract(element));
        let u = f32::cast_from(up.extract(element));
        out.insert(element, E::cast_from(silu_mul(g, u)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;
    use half::f16;

    /// Each element is gated in `f32` and rounded once into the element: within one `f16` step of
    /// the `f32` gate, every lane of the vector its own.
    #[test]
    fn gated_helper_gates_in_f32() {
        let gate = [-4.0f32, -0.5, 0.0, 3.0];
        let up = [2.0f32, 1.5, 7.0, -0.25];
        let halves = |values: [f32; 4]| values.map(f16::from_f32);

        let out = gated::harness::<TestRuntime, f16, Const<4>>(&halves(gate), &halves(up));

        for (lane, out) in out.iter().enumerate() {
            let expected = gate[lane] / (1.0 + (-gate[lane]).exp()) * up[lane];
            let step = f16::EPSILON.to_f32() * expected.abs().max(1.0);
            assert!(
                (out.to_f32() - expected).abs() <= step,
                "lane {lane}: {out} against {expected}"
            );
        }
    }

    /// `silu_mul(-Inf, 1.0)` returns `0.0` rather than `NaN` (`-Inf / +Inf`).
    #[test]
    fn gated_helper_returns_zero_for_neg_inf_gate() {
        let gate = [-f32::INFINITY, -100.0, -88.7, 2.0];
        let up = [1.0f32, 3.0, 1.0, 2.0];

        let out = gated::harness::<TestRuntime, f32, Const<4>>(&gate, &up);

        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert!(out[2].is_finite());
        let expected = 2.0f32 / (1.0 + (-2.0f32).exp()) * 2.0;
        assert!((out[3] - expected).abs() <= 1e-5);
    }
}
