mod base;
mod settings;

#[cfg(feature = "testing")]
pub use base::BLOCK_ROW_BYTES;
pub use base::{PlaneFragmentDualContractMicrokernel, ROW_STATE_HELD_BY_UNIT};
pub use settings::{LhsHolder, PlaneFragmentDualContractMicrokernelSettings, ScoreHolder};
