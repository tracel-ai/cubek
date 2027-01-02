use crate::map::MapProgram;
use cubecl::tile::Monoid;

/// Compile-time `Map -> Reduce -> Map` program executed over each row in `f32`, optionally
/// reading a second prologue input, holding a rounded prologue intermediate for a live side
/// output, and publishing the finite `amax` of the primary output.
///
/// # Assumptions
///
/// - `prologue` reads input slot `0` (primary element `x` in `f32`) and, when `has_second_input`
///   is true, input slot `1` (secondary element `y` in `f32`).
/// - When `held_step_index` is `Some(k)`, `usize::from(k) < prologue.step_count`; step `k` is
///   rounded once to the storage element type, held in registers for `epilogue`, and written to
///   the side output when `has_side_output` is true. When `held_step_index` is `None`, the
///   primary input element `x` is held directly.
/// - `scalar_post` reads only input slots `0` (reduced scalar), `1` (optional runtime `f32`
///   scalar `scalar0`, active when `has_scalar_input`), and `2` (row extent cast to `f32`).
/// - `epilogue` reads only input slots `0` (held element in `f32`), `1` (splatted `scalar_post`
///   result in `f32`), and `2` (optional auxiliary tile element in `f32`, active when
///   `has_aux_input`).
/// - When `has_amax_output` is true, the caller binds a global `Atomic<u32>` buffer initialized
///   to the bit pattern of a non-negative `f32` (typically `0`) on a device supporting global
///   `Atomic<u32>` `load` and `fetch_max`, and uses a plain output store.
///
/// # Guarantees
///
/// - When `held_step_index` is `Some(k)`, step `k` is rounded once to the storage element type and
///   reused identically by downstream prologue steps, `epilogue`, and optional `side_out`.
/// - When `has_amax_output` is true, `amax[0]` is raised to at least the largest finite magnitude
///   of the rounded primary output across in-bounds rows, ignoring `±Inf`, `NaN`, and overhanging
///   rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowReduceProgram {
    /// Associative monoid combining `prologue` outputs along the reduced row dimension.
    pub monoid: Monoid,
    /// Per-element prologue evaluated in `f32` over `Input(0) = x` (and `Input(1) = y` when
    /// `has_second_input`) before reduction.
    pub prologue: MapProgram,
    /// Per-row scalar post-reduction program evaluated in `f32` over
    /// `(reduced_value, scalar0, row_len_f32)`.
    pub scalar_post: MapProgram,
    /// Per-element epilogue evaluated in `f32` over `(held, post_scalar_splat, aux_tile)` before
    /// rounding once to the storage element type.
    pub epilogue: MapProgram,
    /// Optional prologue step index rounded once and held in registers for `epilogue` (and
    /// written to the side output when `has_side_output` is true).
    pub held_step_index: Option<u8>,
    /// Whether `prologue` reads a second row input at input slot `1`.
    pub has_second_input: bool,
    /// Whether `epilogue` reads the optional auxiliary tile at input slot `2`.
    pub has_aux_input: bool,
    /// Whether `scalar_post` reads the optional runtime `f32` scalar at input slot `1`.
    pub has_scalar_input: bool,
    /// Whether the held prologue value is written to a live side output tile.
    pub has_side_output: bool,
    /// Whether the finite maximum absolute value of the primary output is reduced into a global
    /// `Atomic<u32>` output.
    pub has_amax_output: bool,
}

impl RowReduceProgram {
    /// Elementary floating-point operations executed per row element across prologue, monoid
    /// reduction, epilogue, and optional finite-`amax` tracking.
    ///
    /// # Panics
    ///
    /// Panics if `self.prologue` or `self.epilogue` violates [`MapProgram`]'s step-count
    /// Assumption.
    pub fn per_element_operation_count(&self) -> usize {
        self.prologue.operation_count()
            + 1
            + self.epilogue.operation_count()
            + usize::from(self.has_amax_output)
    }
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
                has_scalar_input: false,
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
                input_count: 3,
                ..identity
            },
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
            has_aux_input: false,
            has_scalar_input: false,
            has_side_output: false,
            has_amax_output: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_center_program_counts_two_ops_per_element() {
        assert_eq!(
            RowReduceProgram::max_center_fixture().per_element_operation_count(),
            2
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
}
