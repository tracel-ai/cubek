use crate::map::MapProgram;
use cubecl::tile::Monoid;

/// Compile-time `Map -> Reduce -> Map` program executed over each row in `f32`.
///
/// # Assumptions
///
/// - `load` reads only input slots `0` (the input element) and `1` (the addend element), both in
///   `f32`.
/// - `writes_held` is set only beside a `load`.
/// - `prologue` reads only input slot `0` (the held element `x` in `f32`).
/// - `scalar_post` reads only input slots `0` (reduced scalar), `1` (optional runtime `f32`
///   scalar `scalar0`, active when `has_scalar_input`), and `2` (row extent cast to `f32`).
/// - `epilogue` reads only input slots `0` (held element `x` in `f32`), `1` (splatted
///   `scalar_post` result in `f32`), and `2` (optional auxiliary tile element in `f32`, active
///   when `has_aux_input`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowReduceProgram {
    /// Associative monoid combining `prologue` outputs along the reduced row dimension.
    pub monoid: Monoid,
    /// Per-element program forming the held row from the input and a second input, rounded to the
    /// input's element before anything reads it. Without it the held row is the input.
    pub load: Option<MapProgram>,
    /// Whether the held row is written too: a launch binds a second output exactly then.
    pub writes_held: bool,
    /// Whether the largest finite magnitude of what is written is raised into a word: a launch
    /// binds one exactly then.
    pub writes_amax: bool,
    /// Per-element prologue evaluated in `f32` over `Input(0) = x` before reduction.
    pub prologue: MapProgram,
    /// Per-row scalar post-reduction program evaluated in `f32` over
    /// `(reduced_value, scalar0, row_len_f32)`.
    pub scalar_post: MapProgram,
    /// Per-element epilogue evaluated in `f32` over `(held_x, post_scalar_splat, aux_tile)` before
    /// rounding once to the storage element type.
    pub epilogue: MapProgram,
    /// Whether `epilogue` reads the optional auxiliary tile at input slot `2`.
    pub has_aux_input: bool,
    /// Whether `scalar_post` reads the optional runtime `f32` scalar at input slot `1`.
    pub has_scalar_input: bool,
}

impl RowReduceProgram {
    /// Elementary floating-point operations executed per row element across load, prologue,
    /// monoid reduction, and epilogue.
    ///
    /// # Panics
    ///
    /// Panics if `self.load`, `self.prologue` or `self.epilogue` violates [`MapProgram`]'s step-count
    /// Assumption.
    pub fn per_element_operation_count(&self) -> usize {
        let load = self.load.map_or(0, |load| load.operation_count());
        load + self.prologue.operation_count() + 1 + self.epilogue.operation_count()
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
            load: None,
            writes_held: false,
            writes_amax: false,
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
            has_aux_input: false,
            has_scalar_input: false,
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
}
