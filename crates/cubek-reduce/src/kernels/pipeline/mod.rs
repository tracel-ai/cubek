//! Co-partitioned multi-stage row-pipeline Operation (`RowPipeline`), strategies, residency,
//! autotune key, stage program trait, and Scope-specific fixed-kernel routines.

mod cube_row_pipeline;
mod helpers;
mod key;
mod plane_row_pipeline;
mod problem;
mod residency;
mod row_pipeline;
mod stage_program;
mod strategy;
mod tile_launch;
mod unit_row_pipeline;

pub use cube_row_pipeline::CubeRowPipelineSettings;
pub use key::RowPipelineKey;
pub use plane_row_pipeline::PlaneRowPipelineSettings;
pub use problem::RowPipelineProblem;
pub use residency::RowResidency;
pub use row_pipeline::RowPipeline;
pub use stage_program::{RowStageProgram, RowStageProgramLaunch};
pub use strategy::RowPipelineStrategy;
pub use tile_launch::RowPipelineTileLaunch;
pub use unit_row_pipeline::UnitRowPipelineSettings;
