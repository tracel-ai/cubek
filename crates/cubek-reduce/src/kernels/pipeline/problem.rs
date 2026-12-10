//! Problem description for a co-partitioned row pipeline: [`RowPipelineProblem`].

use crate::kernels::ReduceElements;
use cubecl::tile::launch::Decline;
use cubek_microkernel::reduce::{ReduceCarrier, ReduceOperation};

/// Problem description for a multi-stage co-partitioned row pipeline along `axis`, independent of
/// any hardware mechanism or residency choice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RowPipelineProblem {
    /// Logical tensor shape shared by the input and final output.
    pub shape: Vec<usize>,
    /// Axis reduced by every stage of the pipeline.
    pub axis: usize,
    /// Reduction operation performed at each stage, in execution order.
    pub operations: Vec<ReduceOperation>,
    /// Input, accumulator, and output element types.
    pub elements: ReduceElements,
}

impl RowPipelineProblem {
    /// Extent along the reduced axis.
    pub fn row_len(&self) -> usize {
        self.shape.get(self.axis).copied().unwrap_or(0)
    }

    /// Product of all extents outside `axis`.
    pub fn outer_count(&self) -> usize {
        self.shape
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != self.axis)
            .map(|(_, &e)| e)
            .product()
    }

    /// Number of sequential reduction stages in the pipeline.
    pub fn stage_count(&self) -> usize {
        self.operations.len()
    }

    /// Validate that the problem is well-formed for a co-partitioned row pipeline.
    ///
    /// # Errors
    ///
    /// - [`Decline::Unserved`] if `axis` is out of range, `operations` is empty, any stage
    ///   carries indices or writes more than one scalar per row, the accumulator/output element is
    ///   not floating point, or the tensor is empty.
    pub fn validate(&self) -> Result<(), Decline> {
        if self.axis >= self.shape.len() {
            return Err(Decline::Unserved {
                why: "row pipeline axis is out of bounds for the tensor shape",
            });
        }
        if self.operations.is_empty() {
            return Err(Decline::Unserved {
                why: "row pipeline requires at least one reduction stage",
            });
        }
        if self.shape.contains(&0) {
            return Err(Decline::Unserved {
                why: "row pipeline cannot run on an empty tensor",
            });
        }
        if !self.elements.accumulator.is_float() || !self.elements.out.is_float() {
            return Err(Decline::Unserved {
                why: "row pipeline requires floating-point accumulator and output elements",
            });
        }
        for &op in &self.operations {
            if op.carrier() != ReduceCarrier::Values || op.written_per_row() != 1 {
                return Err(Decline::Unserved {
                    why: "row pipeline supports single-value-per-row reduction operations only",
                });
            }
        }
        Ok(())
    }
}
