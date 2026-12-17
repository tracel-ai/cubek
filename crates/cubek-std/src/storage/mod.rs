//! Storage-tiled layout planning ([`StoredLayout`], [`StoredLayoutSpec`], [`RelayoutGeometry`])
//! and storage errors ([`StorageError`]).

mod error;
mod layout;

pub use crate::layout::stored::StoredValues;
pub use cubecl::tile::{
    Dimension,
    layout::{StorageLevels, StoragePartitioning},
};
pub use error::StorageError;
pub use layout::{RelayoutGeometry, StoredLayout, StoredLayoutSpec};
