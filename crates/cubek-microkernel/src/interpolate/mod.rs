//! The interpolate microkernels, one folder per scope ([`cube`]), and what every one of them
//! shares: the operands, the work item and the part of a cube's box they read.
//!
//! Each output position expands into a window of source taps. The input is gathered into a tile
//! holding those samples, the separable filter weights are a procedural tile over the same axes,
//! and the output is their tile product: every tap of a position reduced into its channels.

pub mod cube;
mod cube_space;
mod operand;
mod work_item;

pub use cube_space::InterpolateCubeSpace;
pub use operand::InterpolateOperand;
pub use work_item::InterpolateWorkItem;
