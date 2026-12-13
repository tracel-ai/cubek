//! The operands the routines read: one type, [`StoredTensor`], for any operand, its values stored
//! under its scheme (floats under no scale, 8-bit floats under scales a sum takes once, or packed
//! words under their scales), each buffer bound as [`PlainTensor`]. Beside it, the matrices a
//! producer of rows writes a product's lhs into ([`EncodedRows`], [`TiledRows`]).

mod encoded_rows;
mod plain;
mod scaled;
mod stored;
mod tiled_rows;

pub use cubek_std::tensor::{ELEMENT_NOT_ON_DEVICE, Placement, PlainTensor};
pub use encoded_rows::*;
pub(crate) use plain::PlainTensorMatmulExt;
pub use scaled::SCALES_WITHIN_CONTRACTION;
pub use stored::*;
pub use tiled_rows::*;
