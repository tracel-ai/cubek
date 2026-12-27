use super::Nvfp4Packing;
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*};
use half::{bf16, f16};

/// The one-element calibration bound driving the per-tensor NVFP4 scale, at its own float element.
///
/// # Assumptions
///
/// - The wrapped buffer holds at least one finite element.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum BoundScalar {
    /// Single `f32` calibration bound.
    F32(Box<[f32]>),
    /// Single `f16` calibration bound.
    F16(Box<[f16]>),
    /// Single `bf16` calibration bound.
    Bf16(Box<[bf16]>),
}

/// The per-tensor NVFP4 scale derived from `largest` in `f32` under the largest value and block
/// scale of [`Nvfp4Packing::nvfp4`], floored at `f32::MIN_POSITIVE`.
#[cube(harness)]
fn nvfp4_scale_of_largest_floored(largest: f32) -> f32 {
    let packing = comptime!(Nvfp4Packing::nvfp4());
    let unfloored = f32::abs(largest) / (packing.largest_value() * packing.largest_block_scale());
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[test]
    fn nvfp4_scale_divides_by_value_and_block_scale_max() {
        let got = nvfp4_scale_of_largest_floored::harness::<TestRuntime>(2688.0f32);
        assert!((got - 1.0f32).abs() <= 1e-6, "got {got}");
    }

    #[test]
    fn nvfp4_scale_floors_zero_to_min_positive() {
        let got = nvfp4_scale_of_largest_floored::harness::<TestRuntime>(0.0f32);
        assert_eq!(got, f32::MIN_POSITIVE);
    }

    #[test]
    fn nvfp4_scale_uses_absolute_value_for_negative_bounds() {
        let got = nvfp4_scale_of_largest_floored::harness::<TestRuntime>(-5376.0f32);
        assert!((got - 2.0f32).abs() <= 1e-6, "got {got}");
    }
}
