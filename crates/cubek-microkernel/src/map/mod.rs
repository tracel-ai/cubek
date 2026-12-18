//! Generic pointwise map microkernels over row-wise runs ([`cube`]), parameterized by a
//! compile-time [`MapProgram`] bytecode evaluated in `f32` SSA registers.

pub mod cube;
mod eval;
mod operand;
mod program;
mod work_item;

pub use eval::{cast_from_f32, cast_to_f32, eval_program, eval_program_f32, eval_scalar_map};
pub use operand::MapTileOperand;
pub use program::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
pub use work_item::MapWorkItem;
