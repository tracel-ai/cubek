//! Idempotent autotune key [`CompositionKey`] summarizing a [`ProblemComposition`].

use cubecl::tile::Dimension;
use cubek_std::tune_key::{KeyedExtent, LineAlignment};

use crate::problem::{ProblemComposition, ProblemNode, ValueSpec};

/// Idempotent autotune key covering bucketed extents, value specifications, node graph structure,
/// and operand line alignments.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompositionKey<E = ()> {
    /// Bucketed extent per dimension of `ProblemComposition::space` (Arrival Usage).
    pub extents: Vec<(Dimension, KeyedExtent)>,
    /// Logical value specifications in declaration order (Position Usage).
    pub values: Vec<ValueSpec>,
    /// Structural elementary nodes of the normalized composition (Arrival Usage).
    pub nodes: Vec<ProblemNode<E>>,
    /// Per-operand line alignment ceilings for external inputs and outputs (Position Usage).
    pub alignments: Vec<LineAlignment>,
}

impl<E: Clone> CompositionKey<E> {
    /// Derive a [`CompositionKey`] from `composition` and external tensor `alignments`.
    pub fn from_composition(
        composition: &ProblemComposition<E>,
        alignments: Vec<LineAlignment>,
    ) -> Self {
        let extents = (0..composition.space.rank())
            .map(|i| {
                let d = composition.space.dimension_at(i);
                (d, KeyedExtent::ceil_pow2(composition.space.extent(d), 16))
            })
            .collect();
        Self {
            extents,
            values: composition.values.clone(),
            nodes: composition.nodes.clone(),
            alignments,
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Monoid, Space};

    use super::*;

    #[test]
    fn key_is_deterministic_across_calls() {
        let d = Dimension(0);
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut b = ProblemComposition::<()>::builder(Space::new(&[(d, 128)]));
        let x = b.input(&[d], f32_ty);
        let out = b.reduce(Monoid::Sum, &[d], x, f32_ty);
        b.output(out);
        let comp = b.build().expect("valid");
        let k1 = CompositionKey::from_composition(&comp, vec![]);
        let k2 = CompositionKey::from_composition(&comp, vec![]);
        assert_eq!(k1, k2);
    }
}
