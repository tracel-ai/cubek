//! Elementary problem nodes ([`ProblemNode`]) of a [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::tile::{Dimension, Semiring};
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::microkernel::ElementaryKind;

use crate::problem::ValueId;

/// One indivisible elementary problem node in a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ProblemNode<E = ()> {
    /// Pointwise map evaluating `expr` independently at every point of `out`'s subspace.
    Map {
        inputs: Vec<ValueId>,
        expr: ExprTree,
        out: ValueId,
    },
    /// Associative fold along `dims` under `algebra`.
    Reduce {
        algebra: ReductionAlgebra,
        dims: Vec<Dimension>,
        input: ValueId,
        /// Optional auxiliary value input (e.g. `V` when coupled with `OnlineSoftmaxProduct`).
        auxiliary: Option<ValueId>,
        out: ValueId,
    },
    /// Bilinear contraction of `lhs` and `rhs` along shared `dims` under `semiring`.
    Contract {
        semiring: Semiring,
        dims: Vec<Dimension>,
        lhs: ValueId,
        rhs: ValueId,
        out: ValueId,
    },
    /// Running prefix scan along `dim` under `algebra`.
    Scan {
        algebra: ReductionAlgebra,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
        out: ValueId,
    },
    /// Indexed push-combine routing `input` to coordinates computed by `index` under `algebra`.
    Scatter {
        algebra: ReductionAlgebra,
        index: ExprTree,
        index_inputs: Vec<ValueId>,
        input: ValueId,
        out: ValueId,
    },
    /// Domain-specific indivisible transform outside the five algebraic forms.
    Extension {
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        payload: E,
    },
}

impl<E> ProblemNode<E> {
    /// The [`ElementaryKind`] of this node.
    pub const fn elementary(&self) -> ElementaryKind {
        match self {
            Self::Map { .. } => ElementaryKind::PointwiseMap,
            Self::Reduce { .. } => ElementaryKind::Reduction,
            Self::Contract { .. } => ElementaryKind::Contraction,
            Self::Scan { .. } => ElementaryKind::Scan,
            Self::Scatter { .. } => ElementaryKind::Scatter,
            Self::Extension { .. } => ElementaryKind::DomainTransform,
        }
    }

    /// Input value identifiers read by this node.
    pub fn input_ids(&self) -> Vec<ValueId> {
        match self {
            Self::Map { inputs, .. } => inputs.clone(),
            Self::Reduce {
                input, auxiliary, ..
            } => {
                let mut ids = vec![*input];
                if let Some(aux) = auxiliary {
                    ids.push(*aux);
                }
                ids
            }
            Self::Contract { lhs, rhs, .. } => vec![*lhs, *rhs],
            Self::Scan { input, .. } => vec![*input],
            Self::Scatter {
                index_inputs,
                input,
                ..
            } => {
                let mut ids = vec![*input];
                ids.extend_from_slice(index_inputs);
                ids
            }
            Self::Extension { inputs, .. } => inputs.clone(),
        }
    }

    /// Output value identifiers produced by this node.
    pub fn output_ids(&self) -> Vec<ValueId> {
        match self {
            Self::Map { out, .. }
            | Self::Reduce { out, .. }
            | Self::Contract { out, .. }
            | Self::Scan { out, .. }
            | Self::Scatter { out, .. } => vec![*out],
            Self::Extension { outputs, .. } => outputs.clone(),
        }
    }

    /// Reduced or scanned dimensions folded by this node, if any.
    pub fn reduced_dims(&self) -> &[Dimension] {
        match self {
            Self::Reduce { dims, .. } | Self::Contract { dims, .. } => dims,
            Self::Scan { dim, .. } => core::slice::from_ref(dim),
            Self::Map { .. } | Self::Scatter { .. } | Self::Extension { .. } => &[],
        }
    }
}

impl<E: Clone> ProblemNode<E> {
    /// Return a copy of this node with every [`ValueId`] remapped through `remap`.
    pub fn remap_values(&self, remap: &[ValueId]) -> Self {
        let map = |id: ValueId| remap[usize::from(id.0)];
        match self {
            Self::Map { inputs, expr, out } => Self::Map {
                inputs: inputs.iter().copied().map(map).collect(),
                expr: expr.clone(),
                out: map(*out),
            },
            Self::Reduce {
                algebra,
                dims,
                input,
                auxiliary,
                out,
            } => Self::Reduce {
                algebra: *algebra,
                dims: dims.clone(),
                input: map(*input),
                auxiliary: auxiliary.map(map),
                out: map(*out),
            },
            Self::Contract {
                semiring,
                dims,
                lhs,
                rhs,
                out,
            } => Self::Contract {
                semiring: *semiring,
                dims: dims.clone(),
                lhs: map(*lhs),
                rhs: map(*rhs),
                out: map(*out),
            },
            Self::Scan {
                algebra,
                dim,
                inclusive,
                input,
                out,
            } => Self::Scan {
                algebra: *algebra,
                dim: *dim,
                inclusive: *inclusive,
                input: map(*input),
                out: map(*out),
            },
            Self::Scatter {
                algebra,
                index,
                index_inputs,
                input,
                out,
            } => Self::Scatter {
                algebra: *algebra,
                index: index.clone(),
                index_inputs: index_inputs.iter().copied().map(map).collect(),
                input: map(*input),
                out: map(*out),
            },
            Self::Extension {
                inputs,
                outputs,
                payload,
            } => Self::Extension {
                inputs: inputs.iter().copied().map(map).collect(),
                outputs: outputs.iter().copied().map(map).collect(),
                payload: payload.clone(),
            },
        }
    }
}
