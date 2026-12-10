use cubecl::{self as cubecl, cube, prelude::*};

/// `g · sigmoid(g) · u` per element of the vector, in `f32`, using base-2 exponential (`exp2`,
/// one `MUFU.EX2` instruction on CUDA). The elements are walked explicitly, as a packed product's
/// unpack does, so only scalar float intrinsics are needed.
#[cube(harness)]
pub(crate) fn gated<E: Float, N: Size>(gate: Vector<E, N>, up: Vector<E, N>) -> Vector<E, N> {
    let mut out = Vector::<E, N>::empty();
    let neg_log2_e = comptime!(-core::f32::consts::LOG2_E);
    #[unroll]
    for element in 0..N::value() {
        let g = f32::cast_from(gate.extract(element));
        let u = f32::cast_from(up.extract(element));
        let silu = g / (1.0f32 + (g * neg_log2_e).exp2());
        out.insert(element, E::cast_from(silu * u));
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
}
