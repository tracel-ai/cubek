//! Elementary problem nodes ([`ProblemNode`]) of a
//! [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::tile::{Dimension, Semiring};
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::microkernel::ElementaryKind;

use crate::problem::ValueId;

/// One indivisible elementary problem node in a
/// [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ProblemNode<E = ()> {
    /// Pointwise map evaluating `expr` independently at every point of `out`'s subspace.
    Map {
        /// Positional input value identifiers matching `ExprInput` indices (Position Usage).
        inputs: Vec<ValueId>,
        expr: ExprTree,
        out: ValueId,
    },
    /// Associative fold along `dims` under `algebra`.
    Reduce {
        algebra: ReductionAlgebra,
        /// Reduced dimensions folded away (Arrival Usage).
        dims: Vec<Dimension>,
        input: ValueId,
        /// Optional auxiliary value input (e.g. `V` for `OnlineSoftmaxProduct`).
        auxiliary: Option<ValueId>,
        out: ValueId,
    },
    /// Bilinear contraction of `lhs` and `rhs` along shared `dims` under `semiring`.
    Contract {
        semiring: Semiring,
        /// Contracted dimensions shared by `lhs` and `rhs` (Arrival Usage).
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
        /// Positional input values read by `index` (Position Usage).
        index_inputs: Vec<ValueId>,
        input: ValueId,
        out: ValueId,
    },
    /// Domain-specific indivisible transform outside the five algebraic forms.
    Extension {
        /// External/intermediate input values read by `payload` (Position Usage).
        inputs: Vec<ValueId>,
        /// Output values written by `payload` (Position Usage).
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

    /// Iterate over every input [`ValueId`] read by this node without allocating.
    pub fn input_ids(&self) -> impl Iterator<Item = ValueId> + '_ {
        let (head, tail): (&[ValueId], &[ValueId]) = match self {
            Self::Map { inputs, .. } | Self::Extension { inputs, .. } => (inputs, &[]),
            Self::Reduce {
                input, auxiliary, ..
            } => (core::slice::from_ref(input), auxiliary.as_slice()),
            Self::Contract { lhs, rhs, .. } => {
                (core::slice::from_ref(lhs), core::slice::from_ref(rhs))
            }
            Self::Scan { input, .. } => (core::slice::from_ref(input), &[]),
            Self::Scatter {
                input,
                index_inputs,
                ..
            } => (core::slice::from_ref(input), index_inputs),
        };
        head.iter().chain(tail.iter()).copied()
    }

    /// Output [`ValueId`]s produced by this node.
    pub fn output_ids(&self) -> &[ValueId] {
        match self {
            Self::Map { out, .. }
            | Self::Reduce { out, .. }
            | Self::Contract { out, .. }
            | Self::Scan { out, .. }
            | Self::Scatter { out, .. } => core::slice::from_ref(out),
            Self::Extension { outputs, .. } => outputs,
        }
    }

    /// Reduced or scanned dimensions folded by this node.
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
    ///
    /// # Assumptions
    ///
    /// `remap` covers every [`ValueId`] referenced by `self`.
    ///
    /// # Guarantees
    ///
    /// Preserves node structure and algebra while replacing every `ValueId(i)` with `remap[i]`.
    ///
    /// # Panics
    ///
    /// Panics if any referenced [`ValueId`] is out of bounds for `remap`.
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

    /// Return a copy of this node with every [`ScalarId`](cubek_std::expr::ScalarId) shifted by
    /// `scalar_offset`.
    pub fn shift_scalars(&self, scalar_offset: u16) -> Self {
        match self {
            Self::Map { inputs, expr, out } => Self::Map {
                inputs: inputs.clone(),
                expr: expr.shift_scalars(scalar_offset),
                out: *out,
            },
            Self::Scatter {
                algebra,
                index,
                index_inputs,
                input,
                out,
            } => Self::Scatter {
                algebra: *algebra,
                index: index.shift_scalars(scalar_offset),
                index_inputs: index_inputs.clone(),
                input: *input,
                out: *out,
            },
            other => other.clone(),
        }
    }
}
