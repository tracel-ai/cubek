//! Strategy enum selecting a co-partitioned row-pipeline routine: [`RowPipelineStrategy`].

use crate::kernels::pipeline::{
    CubeRowPipelineSettings, PlaneRowPipelineSettings, UnitRowPipelineSettings,
};

/// Strategy selecting which co-partitioned row-pipeline routine [`RowPipeline`](super::RowPipeline)
/// prepares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RowPipelineStrategy {
    /// Select from cube, plane, and unit routines using the problem and device properties, always
    /// falling back to the unconditional unit + re-read floor.
    #[default]
    Auto,
    /// Unit-scope routine (one unit per row).
    Unit(UnitRowPipelineSettings),
    /// Plane-scope routine (one plane per row).
    Plane(PlaneRowPipelineSettings),
    /// Cube-scope routine (one cube per row).
    Cube(CubeRowPipelineSettings),
}
