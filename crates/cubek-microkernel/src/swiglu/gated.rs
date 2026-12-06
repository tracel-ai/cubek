//! What every SwiGLU microkernel computes of a gate and an up line.

use cubecl::{self as cubecl, cube, prelude::*};

/// `g · sigmoid(g) · u` per element of the line, in `f32`. The elements are walked explicitly, as a
/// packed product's unpack does, so only scalar float intrinsics are needed.
#[cube]
pub fn gated<E: Float, N: Size>(gate: Vector<E, N>, up: Vector<E, N>) -> Vector<E, N> {
    let mut out = Vector::<E, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        let g = f32::cast_from(gate.extract(element));
        let u = f32::cast_from(up.extract(element));
        let silu = g / (1.0 + (-g).exp());
        out.insert(element, E::cast_from(silu * u));
    }
    out
}
