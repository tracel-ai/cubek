//! The dense matmul problem, views, tensors, workspace descriptors, and per-scope settings.

mod binding;
mod cube_order;
mod inputs;
mod output;
mod partitioning;
mod problem;
mod routines;
mod tensors;
mod view;
mod workspace;

pub use binding::*;
pub use cube_order::*;
pub use cubek_compose::{
    MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED,
    MATMUL_INDEX_UNREAD, MATMUL_INDEX_UNREAD_BY_TMA, MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA,
    MATMUL_PACKED_WALK_PAST_K, MATMUL_ROLES_UNSUPPORTED, MATMUL_ROW_SCALES_IN_A_RING,
    MATMUL_SCALE_WORDS_IN_TILES, MATMUL_STORAGE_TILE_OVERHANGS, MATMUL_TILE_LANDS_NO_TMA_BOX,
    MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED,
    PLANE_SHUFFLE_PERSISTENT_BATCHED,
};
pub use inputs::*;
pub use output::*;
pub use partitioning::*;
pub use problem::*;
pub use routines::*;
pub use tensors::*;
pub use view::*;
pub use workspace::*;
