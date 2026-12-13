use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*};
use half::{bf16, f16};

/// Maximum representable finite magnitude of `e2m1` (`6.0`).
pub const E2M1_MAX: f32 = 6.0;

/// Maximum representable finite value of `ue4m3` (`448.0`).
pub const UE4M3_MAX: f32 = 448.0;

/// The one-element calibration bound driving the per-tensor NVFP4 scale, at its own float element.
///
/// # Assumptions
///
/// - The wrapped buffer holds at least one finite element.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum BoundScalar {
    F32(Box<[f32]>),
    F16(Box<[f16]>),
    Bf16(Box<[bf16]>),
}

/// The per-tensor NVFP4 scale derived from `largest` in `f32` under `e2m1` max (`6.0`) and `ue4m3`
/// max (`448.0`), floored at `f32::MIN_POSITIVE`.
#[cube]
fn nvfp4_scale_of_largest_floored(largest: f32) -> f32 {
    let unfloored = f32::abs(largest) / comptime!(E2M1_MAX * UE4M3_MAX);
    max(unfloored, f32::MIN_POSITIVE)
}

#[cube]
impl BoundScalar {
    /// The floored NVFP4 per-tensor scale derived from this bound's single element in `f32`.
    ///
    /// # Guarantees
    ///
    /// - Returns a strictly positive finite `f32` (`>= f32::MIN_POSITIVE`) when the bound is finite,
    ///   never overflowing `f16` intermediate arithmetic.
    pub fn nvfp4_coarse_scale(&self) -> f32 {
        let bound_f32 = match self {
            BoundScalar::F32(arr) => arr[0usize],
            BoundScalar::F16(arr) => f32::cast_from(arr[0usize]),
            BoundScalar::Bf16(arr) => f32::cast_from(arr[0usize]),
        };
        nvfp4_scale_of_largest_floored(bound_f32)
    }
}
