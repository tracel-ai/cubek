//! Storage-tiled tensor relayout ([`Relayout`]), layout planning ([`StoredLayout`]), and errors
//! ([`StorageError`]).

mod error;
mod kernel;
mod layout;
mod operation;
mod routine;

pub use crate::layout::stored::StoredValues;
pub use cubecl::tile::{
    Dimension,
    layout::{StorageLevels, StoragePartitioning},
};
pub use error::StorageError;
pub use layout::StoredLayout;
pub use operation::{Relayout, RelayoutStrategy};
pub use routine::CubeRelayoutRoutineSettings;
