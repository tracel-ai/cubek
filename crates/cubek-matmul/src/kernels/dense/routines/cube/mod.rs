//! Cube routines: a cube owns a box of the output and stages it for its planes
//! ([`CubeStagedMatmulRoutine`]) or for its units' registers, its values
//! ([`CubeStagedRegistersMatmulRoutine`]) or the 8-bit integers both inputs are packed in
//! ([`CubeStagedIntegerMatmulRoutine`]), or every row of a run of the output's columns, its planes
//! splitting `K` ([`CubeShuffleMatmulRoutine`]).

mod shuffle;
mod staged;
mod staged_integer;
mod staged_registers;

pub use shuffle::*;
pub use staged::*;
pub use staged_integer::*;
pub use staged_registers::*;
