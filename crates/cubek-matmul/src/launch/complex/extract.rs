use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// A `C32` element as the kernels read it: its real and imaginary parts, side by side.
type C32Parts = Vector<f32, Const<2>>;

/// Which component of a `C32` tensor [`UnitComplexExtractRoutine`] extracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C32Part {
    Real,
    Imag,
}

/// Problem geometry for [`UnitComplexExtractRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComplexExtractProblem {
    pub element_count: usize,
    pub rank: usize,
    pub part: C32Part,
}

/// Settings for [`UnitComplexExtractRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitComplexExtractRoutineSettings {
    pub cube_unit_count: u32,
}

impl Default for UnitComplexExtractRoutineSettings {
    fn default() -> Self {
        Self {
            cube_unit_count: 256,
        }
    }
}

/// Prepared launch geometry for [`UnitComplexExtractRoutine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitComplexExtractRoutineBlueprint {
    pub cube_count: (u32, u32, u32),
    pub cube_dim: CubeDim,
    pub part: u32,
    pub rank: usize,
}

/// Extracts one scalar `f32` component (real or imaginary) from a strided `C32` tensor into a
/// dense `f32` buffer, one unit per logical element.
pub(crate) struct UnitComplexExtractRoutine;

impl UnitComplexExtractRoutine {
    /// Validates device limits and builds the launch grid for `problem`.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &ComplexExtractProblem,
        settings: &UnitComplexExtractRoutineSettings,
    ) -> Result<UnitComplexExtractRoutineBlueprint, Decline> {
        if problem.element_count == 0 || problem.rank < 2 {
            return Err(Decline::Unserved {
                why: "complex extraction requires non-empty tensors of rank at least 2",
            });
        }
        let max_len = u32::try_from(problem.element_count).map_err(|_| Decline::Unserved {
            why: "complex extraction element count exceeds u32 indexing",
        })?;
        let f32_usage = hw.properties.features.type_usage(f32::elem_type_native());
        if !f32_usage.is_superset(
            cubecl::features::TypeUsage::Arithmetic | cubecl::features::TypeUsage::Buffer,
        ) {
            return Err(Decline::Unserved {
                why: "complex extraction requires f32 buffer and arithmetic support",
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
        let part = match problem.part {
            C32Part::Real => 0,
            C32Part::Imag => 1,
        };
        Ok(UnitComplexExtractRoutineBlueprint {
            cube_count,
            cube_dim,
            part,
            rank: problem.rank,
        })
    }

    /// Launches the prepared extraction kernel.
    ///
    /// # Assumptions
    ///
    /// - `input` is a valid untiled `C32` binding whose strided elements lie within its handle.
    /// - `out` is a dense `f32` binding with the same logical shape as `input`, non-overlapping
    ///   with `input`.
    pub(crate) fn launch(
        client: &Client,
        blueprint: &UnitComplexExtractRoutineBlueprint,
        input: &TensorBinding,
        out: &TensorBinding,
    ) {
        let input_len = input.handle.size_in_used() as usize / 8;
        let input_parts =
            unsafe { BufferArg::from_raw_parts_binding(input.handle.clone(), input_len) };
        let (gx, gy, gz) = blueprint.cube_count;
        // Safety: `prepare` verified `element_count <= u32::MAX` and `cube_count`/`cube_dim`
        // within hardware bounds; caller validated `input` strided range fits within
        // `input_parts` and `out` has `element_count` dense `f32` elements.
        unsafe {
            extract_c32_part_kernel::launch_unchecked(
                client,
                CubeCount::Static(gx, gy, gz),
                blueprint.cube_dim,
                input.clone().into_tensor_arg(),
                input_parts,
                out.clone().into_tensor_arg(),
                blueprint.part,
                blueprint.rank,
            );
        }
    }
}

/// Splits a 1D count of cubes across `(x, y, z)` within `hw`'s `max_cube_count`.
pub(crate) fn grid_1d_for_hardware(
    hw: &Hardware,
    total_cubes: u32,
) -> Result<(u32, u32, u32), Decline> {
    let (max_x, max_y, max_z) = hw.properties.hardware.max_cube_count;
    if total_cubes <= max_x {
        return Ok((total_cubes, 1, 1));
    }
    let x = max_x;
    let rem_yz = total_cubes.div_ceil(x);
    if rem_yz <= max_y {
        return Ok((x, rem_yz, 1));
    }
    let y = max_y;
    let z = rem_yz.div_ceil(y);
    if z <= max_z {
        return Ok((x, y, z));
    }
    Err(Decline::GridPastDevice {
        count: (x, y, z),
        most: (max_x, max_y, max_z),
    })
}

/// Extracts either the real (`part == 0`) or imaginary (`part == 1`) `f32` lane from a strided
/// `C32` tensor into a dense `f32` tensor.
///
/// # Operand Leaves
///
/// - `input_meta`: metadata-only tensor carrying the source's logical `rank` strides; its buffer
///   is never indexed.
/// - `input_parts`: flat `Vector<f32, 2>` buffer backing the source `C32` tensor; every strided
///   coordinate in `0..out_parts.len()` must fall within `input_parts.len()`.
/// - `out_parts`: dense `f32` destination tensor of `rank` dimensions; must not alias
///   `input_parts`.
#[cube(launch_unchecked)]
fn extract_c32_part_kernel(
    input_meta: &Tensor<f32>,
    input_parts: &[C32Parts],
    out_parts: &mut Tensor<f32>,
    #[comptime] part: u32,
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS >= out_parts.len() {
        terminate!();
    }
    let mut input_offset = 0usize;
    #[unroll]
    for axis in 0..rank {
        let coord = out_parts.coordinate(ABSOLUTE_POS, axis);
        input_offset += coord * input_meta.stride(axis);
    }
    let value = input_parts[input_offset];
    out_parts[ABSOLUTE_POS] = if part == 0 {
        value.extract(0usize)
    } else {
        value.extract(1usize)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn prepares_lacking_every_feature() {
        let hw = devices::wgpu_no_subgroups();
        let problem = ComplexExtractProblem {
            element_count: 1024,
            rank: 3,
            part: C32Part::Real,
        };
        let bp = UnitComplexExtractRoutine::prepare(
            &hw,
            &problem,
            &UnitComplexExtractRoutineSettings::default(),
        )
        .expect("extract routine needs only f32 scalar ops");
        assert_eq!(bp.cube_dim, CubeDim::new_1d(256));
        assert_eq!(bp.cube_count, (4, 1, 1));
    }

    #[test]
    fn declines_when_grid_exceeds_hardware() {
        let mut hw = devices::wgpu_no_subgroups();
        devices::topology(&mut hw).max_cube_count = (2, 2, 1);
        let problem = ComplexExtractProblem {
            element_count: 256 * 5,
            rank: 2,
            part: C32Part::Imag,
        };
        let err = UnitComplexExtractRoutine::prepare(
            &hw,
            &problem,
            &UnitComplexExtractRoutineSettings::default(),
        )
        .unwrap_err();
        assert!(matches!(err, Decline::GridPastDevice { .. }));
    }
}
