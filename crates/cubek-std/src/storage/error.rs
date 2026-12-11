//! Errors returned when validating or launching a storage relayout ([`StorageError`]).

use core::fmt::{self, Display};
use cubecl::tile::launch::Decline;

/// Why a storage-tiled allocation or relayout did not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    /// The caller's shape, strides, tiling, or packing specification is outside the relayout domain.
    InvalidLayout(String),
    /// The relayout routine declined the launch on this device, or broke an admitted invariant.
    Declined(Decline),
}

impl Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout(why) => f.write_str(why),
            Self::Declined(decline) => write!(f, "{decline}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<Decline> for StorageError {
    fn from(decline: Decline) -> Self {
        Self::Declined(decline)
    }
}
