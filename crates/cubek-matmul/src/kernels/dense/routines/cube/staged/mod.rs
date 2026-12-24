//! The cube staged routines: a cube owns a box of the output and stages it for its planes
//! ([`CubeStagedMatmulMicrokernel`](cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel)). The
//! engine that fills the stages is the launch's to decide, never a routine's: the TMA engine where
//! it lands every stage, else the one the tile picks. One routine a structure around the stages
//! (planes set aside to fill them, a plane group MMA, a box the TMA engine stores), each
//! refusing a problem its engines cannot serve; what they share is in `base`.

mod base;
mod block_scaled;
mod filler;
mod region;
#[cfg(test)]
mod tests;
mod tma_stored;
mod units;
mod wgmma;

pub use base::{
    CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineWalk, CubeStagedTmaBinding,
    MATMUL_DECODED_LINE_NARROWER_THAN_WORD,
};
pub(crate) use base::{
    bind_tma_inputs_for, build_composed_blueprint, check_decoded_widths, check_tma_fill,
    widths_in_blocks,
};
pub use block_scaled::MATMUL_BLOCK_SCALED_STEP_UNWHOLE;
pub(crate) use block_scaled::{
    StagedShape, block_scaled_hypercube_settings, first_served_block_scaled_hypercube_settings,
};
pub use filler::*;
pub use region::*;
pub use tma_stored::*;
pub use units::*;
pub use wgmma::*;
