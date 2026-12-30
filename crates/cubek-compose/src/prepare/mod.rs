//! Pure stage preparation, extraction, workspace policies, and structural caching.

pub mod cache;
pub mod contract;
pub mod domain_transform;
pub mod dual_contract;
pub mod dual_contract_grad;
pub mod extract;
pub mod map;
pub mod online_softmax_merge;
pub mod radix_top_k;
pub mod reduce;
pub mod resampled;
pub mod row_reduce;
pub mod row_store;
pub mod stage;
pub mod window_reduce;
pub mod workspace;

pub use stage::{PreparedStage, StagePreparer};
pub use workspace::{WorkspaceBudget, WorkspaceLayout, WorkspacePolicy};
