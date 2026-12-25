//! The cube scope: a cube owns a box of queries of some heads of the group, each of its planes
//! owning its queries of one head. A cube stages its keys and values for its planes, or its planes
//! read them where they lie.

mod packed;
mod shuffle;
mod staged;
mod staged_integer;
mod staged_registers;

pub use shuffle::*;
pub use staged::*;
pub use staged_integer::*;
pub use staged_registers::*;
