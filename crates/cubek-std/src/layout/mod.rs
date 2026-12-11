mod addressing;
mod binding_order;
mod column_roles;
mod contiguous;
mod fragments;
mod row_major;
pub mod stored;
pub mod tile_order;

pub use addressing::{is_dense, is_nonoverlapping};
pub use binding_order::BindingOrder;
pub use column_roles::ColumnRoles;
pub use contiguous::contiguous;
pub use fragments::*;
pub use row_major::RowMajorLayout;
