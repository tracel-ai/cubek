//! Autotune key for co-partitioned row pipelines: [`RowPipelineKey`].

use crate::kernels::ReduceElements;
use crate::kernels::pipeline::RowPipelineProblem;

/// Autotune key identifying a [`RowPipelineProblem`] by its row length, outer row count, stage
/// count, and element types.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RowPipelineKey {
    /// Extent along the reduced axis.
    pub row_len_count: usize,
    /// Product of extents outside the reduced axis.
    pub outer_count: usize,
    /// Number of reduction stages in the pipeline.
    pub stage_count: usize,
    /// Input, accumulator, and output element types.
    pub elements: ReduceElements,
}

impl RowPipelineKey {
    /// Derive the autotune key for `problem`.
    pub fn from_problem(problem: &RowPipelineProblem) -> Self {
        Self {
            row_len_count: problem.row_len(),
            outer_count: problem.outer_count(),
            stage_count: problem.stage_count(),
            elements: problem.elements,
        }
    }
}
