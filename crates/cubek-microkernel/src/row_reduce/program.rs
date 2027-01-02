use crate::map::{MAX_MAP_SCALAR_COUNT, MapProgram};
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::tile::Monoid;
use cubek_std::Hardware;

/// Maximum number of auxiliary epilogue tile inputs supported by a [`RowReduceProgram`].
pub const MAX_ROW_REDUCE_AUX_COUNT: usize = 4;

/// Optional second reduction pass executed in `f32` over the held row between pass 1 and the
/// final epilogue (for example, `exp(x - max)` sum in softmax or squared-deviation sum in layer
/// normalization).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct RowReduceSecondPass {
    /// Associative monoid combining [`mid_map`](Self::mid_map) outputs along the reduced row
    /// dimension.
    pub monoid: Monoid,
    /// Per-element mid-pass map evaluated in `f32` over `(held_f32, first_post_scalar)` and
    /// runtime scalars before the second reduction.
    pub mid_map: MapProgram,
    /// Optional [`mid_map`](Self::mid_map) step index captured in `f32` to replace the held line
    /// for `epilogue`. When `None`, the held line from pass 1 is preserved unchanged.
    pub held_step_index: Option<u8>,
    /// Per-row scalar post-reduction program evaluated in `f32` over
    /// `(second_reduced, dim_count_f32, first_post_scalar)` and runtime scalars.
    pub scalar_post: MapProgram,
}

/// Compile-time single- or two-pass row-reduction program executed over each row in `f32`,
/// optionally reading a second prologue input, up to [`MAX_ROW_REDUCE_AUX_COUNT`] auxiliary
/// epilogue tiles, up to [`MAX_MAP_SCALAR_COUNT`] runtime `f32` scalars, holding a rounded
/// prologue intermediate for a live side output, and publishing the finite `amax` of the primary
/// output.
///
/// # Assumptions
///
/// - `prologue` reads input slot `0` (primary element `x` in `f32`) and, when `has_second_input`
///   is true, input slot `1` (secondary element `y` in `f32`), plus any runtime scalars via
///   [`MapOperand::Scalar`](crate::map::MapOperand::Scalar).
/// - When `held_step_index` is `Some(k)`, `usize::from(k) < prologue.step_count`; step `k` is
///   rounded once to the input storage element type, written to `side_out` when `has_side_output`
///   is true, and held in registers (widened to `f32` when `second_pass` is `Some`). When
///   `held_step_index` is `None`, the primary input element `x` is held directly.
/// - `scalar_post` reads input slots `0` (pass-1 reduced scalar) and `1` (row extent cast to
///   `f32`), plus runtime scalars via [`MapOperand::Scalar`](crate::map::MapOperand::Scalar).
/// - When `second_pass` is `Some(second)`, `second.mid_map` reads `(held_f32, first_post_scalar)`,
///   replaces the held `f32` line with `second.held_step_index` when `Some`, reduces under
///   `second.monoid`, and evaluates `second.scalar_post` over
///   `(second_reduced, dim_count_f32, first_post_scalar)` and runtime scalars.
/// - `epilogue` reads input slots `0` (held element in `f32`), `1` (splatted final post-reduction
///   scalar in `f32`), and `2..(2 + aux_input_count)` (auxiliary tile elements in `f32`), plus
///   runtime scalars via [`MapOperand::Scalar`](crate::map::MapOperand::Scalar).
/// - `aux_input_count <= MAX_ROW_REDUCE_AUX_COUNT` and `scalar_count <= MAX_MAP_SCALAR_COUNT`.
/// - When `has_amax_output` is true, the caller binds a global `Atomic<u32>` buffer initialized
///   to the bit pattern of a finite non-negative `f32` with cleared sign bit (`< F32_INF_BITS`,
///   typically `0`), monotonically non-decreasing throughout the launch, on a device supporting
///   global `Atomic<u32>` `load` and `fetch_max`, and uses a plain output store.
///
/// # Guarantees
///
/// - When `held_step_index` is `Some(k)`, step `k` is rounded once to the input storage element
///   type and reused identically by downstream prologue steps, pass 2 / `epilogue`, and optional
///   `side_out`.
/// - When `has_amax_output` is true, `amax[0]` is raised to at least the largest finite magnitude
///   of the rounded primary output across in-bounds rows, ignoring `±Inf`, `NaN`, and overhanging
///   rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowReduceProgram {
    /// Associative monoid combining `prologue` outputs along the reduced row dimension.
    pub monoid: Monoid,
    /// Per-element prologue evaluated in `f32` over `Input(0) = x` (and `Input(1) = y` when
    /// `has_second_input`) before pass-1 reduction.
    pub prologue: MapProgram,
    /// Per-row scalar post-reduction program evaluated in `f32` over
    /// `(reduced_value, row_len_f32)` and runtime scalars.
    pub scalar_post: MapProgram,
    /// Optional second reduction pass over the held row in `f32`.
    pub second_pass: Option<RowReduceSecondPass>,
    /// Per-element epilogue evaluated in `f32` over `(held, post_scalar_splat, aux0..aux3)` and
    /// runtime scalars before rounding once to the output element type.
    pub epilogue: MapProgram,
    /// Optional prologue step index rounded once and held in registers for pass 2 / `epilogue`
    /// (and written to the side output when `has_side_output` is true).
    pub held_step_index: Option<u8>,
    /// Whether `prologue` reads a second row input at input slot `1`.
    pub has_second_input: bool,
    /// Number of auxiliary tile inputs read by `epilogue` (`0..=MAX_ROW_REDUCE_AUX_COUNT`).
    pub aux_input_count: usize,
    /// Number of runtime `f32` scalars bound for this program (`0..=MAX_MAP_SCALAR_COUNT`).
    pub scalar_count: usize,
    /// Whether the held prologue value is written to a live side output tile.
    pub has_side_output: bool,
    /// Whether the finite maximum absolute value of the primary output is reduced into a global
    /// `Atomic<u32>` output.
    pub has_amax_output: bool,
}

impl RowReduceProgram {
    /// Total input tile operands required by this program (`1 + has_second_input + aux_input_count`).
    pub const fn tile_input_count(&self) -> usize {
        1 + (self.has_second_input as usize) + self.aux_input_count
    }

    /// Returns `true` when this program executes a second reduction pass over the held row.
    pub const fn has_second_pass(&self) -> bool {
        self.second_pass.is_some()
    }

    /// Element type stored in per-unit held-row registers: `f32` when a second pass is present so
    /// mid-pass intermediates stay unrounded, otherwise `input_element`.
    pub const fn held_element(&self, input_element: ElemType) -> ElemType {
        match self.second_pass {
            Some(_) => ElemType::Float(FloatKind::F32),
            None => input_element,
        }
    }

    /// Returns `true` when every phase program, aux count, scalar count, and held-step index
    /// satisfies [`RowReduceProgram`]'s `# Assumptions`.
    pub fn has_valid_bounds(&self) -> bool {
        if self.aux_input_count > MAX_ROW_REDUCE_AUX_COUNT
            || self.scalar_count > MAX_MAP_SCALAR_COUNT
        {
            return false;
        }
        let prologue_ok = self.prologue.has_valid_bounds()
            && self.prologue.input_count <= 1 + usize::from(self.has_second_input)
            && self.prologue.scalar_count <= self.scalar_count
            && self
                .held_step_index
                .is_none_or(|k| usize::from(k) < self.prologue.step_count);
        let scalar_post_ok = self.scalar_post.has_valid_bounds()
            && self.scalar_post.input_count <= 2
            && self.scalar_post.scalar_count <= self.scalar_count;
        let epilogue_ok = self.epilogue.has_valid_bounds()
            && self.epilogue.input_count <= 2 + self.aux_input_count
            && self.epilogue.scalar_count <= self.scalar_count;
        let second_ok = self
            .second_pass
            .is_none_or(|second| second_pass_has_valid_bounds(second, self.scalar_count));
        prologue_ok && scalar_post_ok && epilogue_ok && second_ok
    }

    /// Elementary floating-point operations executed per row element across prologue, monoid
    /// reduction(s), optional mid-pass map, epilogue, and optional finite-`amax` tracking.
    ///
    /// # Panics
    ///
    /// Panics if any phase [`MapProgram`] violates its step-count Assumption.
    pub fn per_element_operation_count(&self) -> usize {
        let second_ops = self
            .second_pass
            .map_or(0, |second| second.mid_map.operation_count() + 1);
        self.prologue.operation_count()
            + 1
            + second_ops
            + self.epilogue.operation_count()
            + usize::from(self.has_amax_output)
    }

    /// Returns `true` when `self` requires no `amax` output or `hw` supports global `u32` atomic
    /// load-store and max.
    pub fn supports_amax_on(&self, hw: &Hardware) -> bool {
        if !self.has_amax_output {
            return true;
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        hw.properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax)
    }
}

fn second_pass_has_valid_bounds(second: RowReduceSecondPass, scalar_count: usize) -> bool {
    let mid_ok = second.mid_map.has_valid_bounds()
        && second.mid_map.input_count <= 2
        && second.mid_map.scalar_count <= scalar_count
        && second
            .held_step_index
            .is_none_or(|k| usize::from(k) < second.mid_map.step_count);
    let post_ok = second.scalar_post.has_valid_bounds()
        && second.scalar_post.input_count <= 3
        && second.scalar_post.scalar_count <= scalar_count;
    mid_ok && post_ok
}

#[cfg(test)]
impl RowReduceProgram {
    pub(crate) fn max_center_fixture() -> Self {
        use crate::map::{
            MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
        };

        let single_step = |input_count: usize, step: MapStep| {
            let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
            steps[0] = step;
            MapProgram {
                input_count,
                inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                step_count: 1,
                steps,
                output_step_index: 0,
                scalar_count: 0,
            }
        };
        let identity = single_step(
            1,
            MapStep {
                op: MapStepOp::Identity,
                lhs: MapOperand::Input(0),
                rhs: MapOperand::Unused,
            },
        );
        Self {
            monoid: Monoid::Max,
            prologue: identity,
            scalar_post: MapProgram {
                input_count: 2,
                ..identity
            },
            second_pass: None,
            epilogue: single_step(
                2,
                MapStep {
                    op: MapStepOp::Sub,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(1),
                },
            ),
            held_step_index: None,
            has_second_input: false,
            aux_input_count: 0,
            scalar_count: 0,
            has_side_output: false,
            has_amax_output: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
    };

    #[test]
    fn max_center_program_counts_two_ops_per_element() {
        let fixture = RowReduceProgram::max_center_fixture();
        assert!(fixture.has_valid_bounds());
        assert_eq!(fixture.per_element_operation_count(), 2);
        assert_eq!(fixture.tile_input_count(), 1);
        assert!(!fixture.has_second_pass());
        assert_eq!(
            fixture.held_element(ElemType::Float(FloatKind::F16)),
            ElemType::Float(FloatKind::F16)
        );
    }

    #[test]
    fn amax_output_adds_one_op_per_element() {
        let with_amax = RowReduceProgram {
            has_amax_output: true,
            ..RowReduceProgram::max_center_fixture()
        };
        assert_eq!(with_amax.per_element_operation_count(), 3);
    }

    #[test]
    fn second_pass_forces_f32_held_element_and_counts_mid_map_ops() {
        let mut mid_steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        mid_steps[0] = MapStep {
            op: MapStepOp::Sub,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Input(1),
        };
        mid_steps[1] = MapStep {
            op: MapStepOp::Exp,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Unused,
        };
        let mid_map = MapProgram {
            input_count: 2,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: 2,
            steps: mid_steps,
            output_step_index: 1,
            scalar_count: 0,
        };
        let mut base = RowReduceProgram::max_center_fixture();
        base.second_pass = Some(RowReduceSecondPass {
            monoid: Monoid::Sum,
            mid_map,
            held_step_index: Some(1),
            scalar_post: base.scalar_post,
        });
        assert!(base.has_valid_bounds());
        assert!(base.has_second_pass());
        assert_eq!(
            base.held_element(ElemType::Float(FloatKind::F16)),
            ElemType::Float(FloatKind::F32)
        );
        assert_eq!(base.per_element_operation_count(), 5);
    }

    #[test]
    fn has_valid_bounds_rejects_excess_aux_scalar_and_bad_second_pass() {
        let base = RowReduceProgram::max_center_fixture();
        assert!(
            !(RowReduceProgram {
                aux_input_count: MAX_ROW_REDUCE_AUX_COUNT + 1,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(RowReduceProgram {
                scalar_count: MAX_MAP_SCALAR_COUNT + 1,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(RowReduceProgram {
                held_step_index: Some(1),
                ..base
            })
            .has_valid_bounds()
        );
        let bad_second = RowReduceSecondPass {
            monoid: Monoid::Sum,
            mid_map: base.epilogue,
            held_step_index: Some(1),
            scalar_post: base.scalar_post,
        };
        assert!(
            !(RowReduceProgram {
                second_pass: Some(bad_second),
                ..base
            })
            .has_valid_bounds()
        );
    }

    #[test]
    fn supports_amax_on_accepts_programs_without_amax_on_any_device() {
        let no_features = cubek_std::devices::lacking_every_feature(cubek_std::devices::h100());
        assert!(RowReduceProgram::max_center_fixture().supports_amax_on(&no_features));
    }

    #[test]
    fn supports_amax_on_requires_u32_load_store_and_minmax_atomics() {
        let with_amax = RowReduceProgram {
            has_amax_output: true,
            ..RowReduceProgram::max_center_fixture()
        };
        let h100 = cubek_std::devices::h100();
        let no_features = cubek_std::devices::lacking_every_feature(h100.clone());
        assert!(with_amax.supports_amax_on(&h100));
        assert!(!with_amax.supports_amax_on(&no_features));
    }
}
