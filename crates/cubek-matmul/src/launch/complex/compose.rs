use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

use super::extract::grid_1d_for_hardware;

/// A `C32` element as the kernels write it: its real and imaginary parts, side by side.
type C32Parts = Vector<f32, Const<2>>;

/// Problem geometry for [`UnitComplexComposeRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComplexComposeProblem {
    pub element_count: usize,
    pub rank: usize,
    pub lhs_conj: bool,
    pub rhs_conj: bool,
}

/// Settings for [`UnitComplexComposeRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitComplexComposeRoutineSettings {
    pub cube_unit_count: u32,
}

impl Default for UnitComplexComposeRoutineSettings {
    fn default() -> Self {
        Self {
            cube_unit_count: 256,
        }
    }
}

/// Prepared launch geometry for [`UnitComplexComposeRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitComplexComposeRoutineBlueprint {
    pub cube_count: (u32, u32, u32),
    pub cube_dim: CubeDim,
    pub lhs_imag_sign: i32,
    pub rhs_imag_sign: i32,
    pub rank: usize,
}

/// Combines four real `f32` partial products into a strided `C32` output tensor, applying
/// optional operand conjugation, one unit per logical output element.
pub(crate) struct UnitComplexComposeRoutine;

impl UnitComplexComposeRoutine {
    /// Validates device limits and builds the launch grid for `problem`.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &ComplexComposeProblem,
        settings: &UnitComplexComposeRoutineSettings,
    ) -> Result<UnitComplexComposeRoutineBlueprint, Decline> {
        if problem.element_count == 0 || problem.rank < 2 {
            return Err(Decline::Unserved {
                why: "complex composition requires non-empty tensors of rank at least 2",
            });
        }
        let max_len = u32::try_from(problem.element_count).map_err(|_| Decline::Unserved {
            why: "complex composition element count exceeds u32 indexing",
        })?;
        let f32_usage = hw.properties.features.type_usage(f32::elem_type_native());
        if !f32_usage.is_superset(
            cubecl::features::TypeUsage::Arithmetic | cubecl::features::TypeUsage::Buffer,
        ) {
            return Err(Decline::Unserved {
                why: "complex composition requires f32 buffer and arithmetic support",
            });
        }
        let max_units = hw
            .properties
            .hardware
            .max_units_per_cube
            .min(hw.properties.hardware.max_cube_dim.0)
            .max(1);
        let cube_units = settings.cube_unit_count.clamp(1, max_units);
        let cube_dim = CubeDim::new_1d(cube_units);
        let total_cubes = max_len.div_ceil(cube_units);
        let cube_count = grid_1d_for_hardware(hw, total_cubes)?;
        Ok(UnitComplexComposeRoutineBlueprint {
            cube_count,
            cube_dim,
            lhs_imag_sign: if problem.lhs_conj { -1 } else { 1 },
            rhs_imag_sign: if problem.rhs_conj { -1 } else { 1 },
            rank: problem.rank,
        })
    }

    /// Launches the prepared composition kernel.
    ///
    /// # Assumptions
    ///
    /// - `out` is a non-overlapping, untiled `C32` binding whose strided elements lie within its
    ///   handle.
    /// - `real_pos`, `real_neg`, `imag_left`, and `imag_right` are dense `f32` bindings with the
    ///   same logical shape as `out`, none aliasing `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch(
        client: &Client,
        blueprint: &UnitComplexComposeRoutineBlueprint,
        out: &TensorBinding,
        real_pos: &TensorBinding,
        real_neg: &TensorBinding,
        imag_left: &TensorBinding,
        imag_right: &TensorBinding,
    ) {
        // Bind `out_meta` to the read-only `real_pos` handle so `out` is never bound both
        // read-only and read-write in the same dispatch.
        let out_meta = TensorBinding {
            handle: real_pos.handle.clone(),
            strides: out.strides.clone(),
            shape: out.shape.clone(),
            tiling: out.tiling,
        };
        let out_len = out.handle.size_in_used() as usize / 8;
        let out_parts = unsafe { BufferArg::from_raw_parts_binding(out.handle.clone(), out_len) };
        let (gx, gy, gz) = blueprint.cube_count;
        // Safety: `prepare` verified `element_count <= u32::MAX` and grid limits; caller verified
        // `out` strides are non-overlapping and in-bounds for `out_parts`, and all four partial
        // products have dense `element_count` elements.
        unsafe {
            compose_c32_parts_kernel::launch_unchecked(
                client,
                CubeCount::Static(gx, gy, gz),
                blueprint.cube_dim,
                out_meta.into_tensor_arg(),
                out_parts,
                real_pos.clone().into_tensor_arg(),
                real_neg.clone().into_tensor_arg(),
                imag_left.clone().into_tensor_arg(),
                imag_right.clone().into_tensor_arg(),
                blueprint.lhs_imag_sign,
                blueprint.rhs_imag_sign,
                blueprint.rank,
            );
        }
    }
}

/// Composes four dense real `f32` partial products into a strided `C32` output buffer.
///
/// # Operand Leaves
///
/// - `out_meta`: metadata-only tensor carrying `out`'s `rank` strides (backed by a read-only
///   scratch handle to avoid aliasing `out_parts`); its elements are never read.
/// - `out_parts`: mutable flat `Vector<f32, 2>` buffer backing `out`; every strided coordinate
///   in `0..real_pos.len()` must be unique and within `out_parts.len()`.
/// - `real_pos`, `real_neg`, `imag_left`, `imag_right`: dense `f32` partial products of `rank`
///   dimensions matching `out`'s logical shape; none may alias `out_parts`.
#[cube(launch_unchecked)]
fn compose_c32_parts_kernel(
    out_meta: &Tensor<f32>,
    out_parts: &mut [C32Parts],
    real_pos: &Tensor<f32>,
    real_neg: &Tensor<f32>,
    imag_left: &Tensor<f32>,
    imag_right: &Tensor<f32>,
    #[comptime] lhs_imag_sign: i32,
    #[comptime] rhs_imag_sign: i32,
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS >= real_pos.len() {
        terminate!();
    }
    let mut out_offset = 0usize;
    let mut dense_offset = 0usize;
    #[unroll]
    for axis in 0..rank {
        let coord = real_pos.coordinate(ABSOLUTE_POS, axis);
        out_offset += coord * out_meta.stride(axis);
        dense_offset += coord * real_pos.stride(axis);
    }
    let lhs_sign = f32::cast_from(lhs_imag_sign);
    let rhs_sign = f32::cast_from(rhs_imag_sign);
    let real = real_pos[dense_offset] - lhs_sign * rhs_sign * real_neg[dense_offset];
    let imag = rhs_sign * imag_left[dense_offset] + lhs_sign * imag_right[dense_offset];
    let mut value = Vector::<f32, Const<2>>::empty();
    value.insert(0usize, real);
    value.insert(1usize, imag);
    out_parts[out_offset] = value;
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn prepares_lacking_every_feature() {
        let hw = devices::wgpu_no_subgroups();
        let problem = ComplexComposeProblem {
            element_count: 512,
            rank: 2,
            lhs_conj: true,
            rhs_conj: false,
        };
        let bp = UnitComplexComposeRoutine::prepare(
            &hw,
            &problem,
            &UnitComplexComposeRoutineSettings::default(),
        )
        .expect("compose routine needs only f32 scalar ops");
        assert_eq!(bp.cube_dim, CubeDim::new_1d(256));
        assert_eq!(bp.cube_count, (2, 1, 1));
        assert_eq!(bp.lhs_imag_sign, -1);
        assert_eq!(bp.rhs_imag_sign, 1);
    }
}
