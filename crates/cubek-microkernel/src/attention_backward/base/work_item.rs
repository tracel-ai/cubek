use crate::attention::{D, DV, Q, S};
use crate::matmul::{
    MatmulDestination, MatmulDimensions, MatmulLayout, MatmulOperands, MatmulReading, MatmulRows,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubek_std::microkernel::OperandSource;

/// What every backward microkernel declines on an item with an empty dim it contracts: the
/// gradients contract the head and the value dim, the dot product the value dim only.
pub const ATTENTION_BACKWARD_NO_DIMS: Decline = Decline::Unserved {
    why: "attention's backward microkernels contract no empty head or value dim",
};

/// A work item of attention's backward pass as its microkernels see it: the element the inputs
/// and the gradients are stored in, the one everything is summed in, which the logsumexp and the
/// dot products are stored in too, the query heads that share each key head, and the dims a row
/// of the query and of the output spans, which every owner holds whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionBackwardWorkItem {
    pub element: ElemType,
    pub sum: ElemType,
    /// Query heads per key head.
    pub group: usize,
    pub head_dim: usize,
    pub val_dim: usize,
}

impl AttentionBackwardWorkItem {
    /// The head dim and the value dim.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_NO_DIMS`], where either is zero.
    pub fn dims(&self) -> Result<[NonZeroUsize; 2], Decline> {
        let head = NonZeroUsize::new(self.head_dim).ok_or(ATTENTION_BACKWARD_NO_DIMS)?;
        Ok([head, self.value_dim()?])
    }

    /// The value dim.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_NO_DIMS`], where it is zero.
    pub fn value_dim(&self) -> Result<NonZeroUsize, Decline> {
        NonZeroUsize::new(self.val_dim).ok_or(ATTENTION_BACKWARD_NO_DIMS)
    }

    /// Bytes of one row of a query and of its output gradient, or of a key and of its value, at
    /// the stored element: what a block of them stages a row at a time.
    pub fn staged_row_bytes(&self) -> usize {
        (self.head_dim + self.val_dim) * self.element.size()
    }

    /// The score, `query · keyᵀ`, as a shared multiplication microkernel is handed it, its rows
    /// along `rows`: the queries, `Q` by `S`, for a walk owned by queries, or the keys, `S` by `Q`,
    /// for one owned by keys. Both factors lie contiguous along `D`, the contraction.
    ///
    /// # Assumptions
    ///
    /// - `rows` is `Q` or `S`.
    pub fn score(&self, rows: Dimension) -> MatmulWorkItem {
        self.stored_product(rows, Self::columns_beside(rows), D)
    }

    /// The gradient against the probabilities, `out_gradient · valueᵀ`, its rows along `rows` as
    /// the [`score`](Self::score)'s are. Both factors lie contiguous along `DV`, the contraction.
    ///
    /// # Assumptions
    ///
    /// - `rows` is `Q` or `S`.
    pub fn score_gradient(&self, rows: Dimension) -> MatmulWorkItem {
        self.stored_product(rows, Self::columns_beside(rows), DV)
    }

    /// The query's gradient, `score_gradient · key`: rows `Q` by columns `D`, contracting `S`, out
    /// of the score's gradient its owner keeps at `kept`. The keys lie contiguous along `D`, the
    /// columns.
    pub fn query_gradient(&self, kept: ElemType) -> MatmulWorkItem {
        self.kept_product(Q, D, S, kept)
    }

    /// The query's gradient as a walk owned by keys adds its share: `score_gradient · key`, rows
    /// `Q` by columns `D`, contracting `S`, out of the score's gradient its owner keeps keys first
    /// at `kept`, into a sum at the sum's element that every walk over those queries adds into.
    pub fn summed_query_gradient(&self, kept: ElemType) -> MatmulWorkItem {
        let product = self.kept_product(Q, D, S, kept);
        MatmulWorkItem {
            elements: MatmulOperands {
                out: self.sum,
                ..product.elements
            },
            layouts: MatmulOperands {
                lhs: MatmulLayout::Col,
                ..product.layouts
            },
            ..product
        }
    }

    /// The keys' gradient, `score_gradientᵀ · query`: rows `S` by columns `D`, contracting `Q`, out
    /// of the score's gradient its owner keeps keys first at `kept`. The queries lie contiguous
    /// along `D`.
    pub fn key_gradient(&self, kept: ElemType) -> MatmulWorkItem {
        self.kept_product(S, D, Q, kept)
    }

    /// The values' gradient, `probabilitiesᵀ · out_gradient`: rows `S` by columns `DV`, contracting
    /// `Q`, out of the probabilities their owner keeps keys first at `kept`. The output's gradient
    /// lies contiguous along `DV`.
    pub fn value_gradient(&self, kept: ElemType) -> MatmulWorkItem {
        self.kept_product(S, DV, Q, kept)
    }

    /// The dimension a score held with its rows along `rows` has for columns.
    fn columns_beside(rows: Dimension) -> Dimension {
        match rows == Q {
            true => S,
            false => Q,
        }
    }

    /// A product of two stored factors, both contiguous along the contraction, into a sum its
    /// owner keeps: rows `m` by columns `n`, contracting `k`.
    fn stored_product(&self, m: Dimension, n: Dimension, k: Dimension) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: self.element,
                rhs: self.element,
                out: self.sum,
            },
            sum: self.sum,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions { m, n, k },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// A product out of a score its owner keeps at `kept`, against a stored rhs contiguous along
    /// the columns, into a gradient stored at the element: a unit keeps its score in registers at
    /// the sum's element, a plane casts it to the operands' for its fragments to load.
    fn kept_product(
        &self,
        m: Dimension,
        n: Dimension,
        k: Dimension,
        kept: ElemType,
    ) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: kept,
                rhs: self.element,
                out: self.element,
            },
            sum: self.sum,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions { m, n, k },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    fn item(head_dim: usize, val_dim: usize) -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: ElemType::Float(FloatKind::F16),
            sum: ElemType::Float(FloatKind::F32),
            group: 1,
            head_dim,
            val_dim,
        }
    }

    /// Both dims come back where neither is empty, and either empty one declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let dims = item(64, 32).dims().map(|dims| dims.map(NonZeroUsize::get));
        assert_eq!(dims, Ok([64, 32]));
        for (head_dim, val_dim) in [(0, 32), (64, 0)] {
            let dims = item(head_dim, val_dim).dims();
            assert_eq!(
                dims,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }

    /// The value dim alone declines only where it is empty, whatever the head dim.
    #[test]
    fn the_value_dim_declines_only_where_empty() {
        let value = item(0, 32).value_dim().map(NonZeroUsize::get);
        assert_eq!(value, Ok(32));
        assert_eq!(item(64, 0).value_dim(), Err(ATTENTION_BACKWARD_NO_DIMS));
    }
}
