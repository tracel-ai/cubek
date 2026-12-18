//! Elementary problems ([`ElementaryProblem`]) forming the nodes of a problem composition.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring};
use cubek_std::algebra::Algebra;
use cubek_std::operand::TensorId;

use super::{DomainTransformKind, MapOp};

/// One elementary mathematical problem over a subspace of the enclosing composition's space.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ElementaryProblem {
    /// Pointwise map over each coordinate.
    Map(MapOp),
    /// Reduction combining values along `dims` using `algebra`.
    Reduce {
        /// Associative combining algebra.
        algebra: Algebra,
        /// Dimensions eliminated by the reduction. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
        /// Optional runtime scalar operand providing `k` for [`Algebra::TopK`].
        runtime_k_input: Option<TensorId>,
    },
    /// Contraction pairing two inputs and combining along `dims` using `semiring`.
    Contract {
        /// Semiring defining the pairing and accumulation operations.
        semiring: Semiring,
        /// Shared dimensions contracted away. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
        /// Element type used to accumulate partial results.
        accum_elem: ElemType,
    },
    /// Running prefix combination along `dim` using `algebra`.
    Scan {
        /// Associative combining algebra.
        algebra: Algebra,
        /// Dimension scanned in order.
        dim: Dimension,
        /// Whether each output excludes the element at its own position.
        exclusive: bool,
    },
    /// Routes input values to coordinates given by `index_input`, combining collisions with
    /// `algebra`.
    Scatter {
        /// Algebra combining colliding writes.
        algebra: Algebra,
        /// Tensor supplying target coordinates.
        index_input: TensorId,
        /// Dimensions addressed by `index_input`. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
    },
    /// Irreducible domain-specific transform.
    DomainTransform(DomainTransformKind),
}
