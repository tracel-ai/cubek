//! Pure storage layout planning ([`StoredLayout`]) and error types ([`StorageError`]).
//!
//! Runtime relayout execution lives in `cubek-compose` (`Relayout` as a 1-node identity `Map`).

mod error;
mod layout;

pub use crate::layout::stored::StoredValues;
pub use cubecl::tile::{
    Dimension,
    layout::{StorageLevels, StoragePartitioning},
};
pub use error::StorageError;
pub use layout::{RelayoutGeometry, StoredLayout, StoredLayoutSpec};
