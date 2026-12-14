//! The max pool microkernels, one folder per scope ([`cube`]), and what every one of them shares:
//! the operands, the work item and the part of a cube's box they read.
//!
//! Each output position reads a window of input taps, gathered into a tile over the window's
//! axes, and reduces it to its largest tap.

pub mod cube;
mod cube_space;
mod operand;
mod work_item;

pub use cube_space::PoolCubeSpace;
pub use operand::PoolOperand;
pub use work_item::PoolWorkItem;
