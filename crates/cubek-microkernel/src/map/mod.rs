//! Generic pointwise map microkernels across unit ([`unit`](mod@unit)), plane ([`plane`]), and
//! cube ([`cube`]) scopes, together with bytecode programs ([`MapProgram`]), coordinate-seeded
//! pseudorandom state ([`PrngState`]), symmetric quantization codecs ([`QuantCodecKind`]), and
//! procedural resampling filters ([`procedural`]).

mod amax;
mod codec;
pub mod cube;
mod eval;
mod operand;
pub mod plane;
mod prng;
pub mod procedural;
mod program;
mod transcendental;
pub mod unit;
mod work_item;

pub use amax::{
    F32_INF_BITS, finite_abs, finite_max_abs, raise_global_amax_bits, raise_global_amax_prechecked,
};
pub use codec::{
    QuantCodecKind, block_scale_address, coarser_scale_level, dequantize_symmetric_values,
    inner_scale_level, linear_line_offset, pack_quantized_word, quantize_symmetric_values,
    round_scale_up, rounds_to_integers, unpack_quantized_word,
};
pub use eval::{
    cast_to_f32, eval_program, eval_program_f32, eval_program_f32_with_hold, eval_scalar_map,
    eval_scalar_map_with_prev,
};
pub use operand::{MapInputTiles, MapTileOperand};
pub use prng::{GeneratorParams, MapGenerator, PrngState};
pub use program::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_SCALAR_COUNT, MAX_MAP_STEP_COUNT, MAX_MAP_TILE_OPERAND_COUNT,
    MapInputView, MapOperand, MapProgram, MapStep, MapStepOp,
};
pub use transcendental::TranscendentalForm;
pub use work_item::MapWorkItem;
