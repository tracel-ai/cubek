//! Generic windowed reduction microkernels ([`cube`]), parameterized by a compile-time
//! [`Monoid`](cubecl::tile::Monoid).

pub mod cube;
mod cube_space;
mod operand;
mod work_item;

pub use cube_space::WindowReduceCubeSpace;
pub use operand::WindowReduceOperand;
pub use work_item::WindowReduceWorkItem;
