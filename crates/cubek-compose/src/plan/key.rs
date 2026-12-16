//! Idempotent autotune key [`CompositionKey`] summarizing a [`ProblemComposition`] and its
//! binding-time [`ProblemFormats`].

use cubecl::tile::Dimension;
use cubek_std::tune_key::{KeyedExtent, LineAlignment};

use crate::plan::ProblemFormats;
use crate::problem::{ProblemComposition, ProblemNode, ValueSpec};

/// Idempotent autotune key covering bucketed extents, value subspaces, node graph structure,
/// operand formats, and operand line alignments.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompositionKey<E = ()> {
    /// Bucketed extent per dimension of `ProblemComposition::space` (Arrival Usage).
    pub extents: Vec<(Dimension, KeyedExtent)>,
    /// Logical value subspaces in declaration order (Position Usage).
    pub values: Vec<ValueSpec>,
    /// Structural elementary nodes of the normalized composition (Arrival Usage).
    pub nodes: Vec<ProblemNode<E>>,
    /// Binding-time operand storage formats and accumulation precision, when bound.
    pub formats: Option<ProblemFormats>,
    /// Per-operand line alignment ceilings for external inputs and outputs (Position Usage).
    pub alignments: Vec<LineAlignment>,
}

impl<E: Clone> CompositionKey<E> {
    /// Derive a pure structural [`CompositionKey`] from `composition` and external tensor
    /// `alignments` (without bound formats).
    pub fn from_composition(
        composition: &ProblemComposition<E>,
        alignments: Vec<LineAlignment>,
    ) -> Self {
        Self::build(composition, None, alignments)
    }

    /// Derive a [`CompositionKey`] from `composition`, bound `formats`, and `alignments`.
    pub fn from_composition_with_formats(
        composition: &ProblemComposition<E>,
        formats: ProblemFormats,
        alignments: Vec<LineAlignment>,
    ) -> Self {
        Self::build(composition, Some(formats), alignments)
    }

    fn build(
        composition: &ProblemComposition<E>,
        formats: Option<ProblemFormats>,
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
            formats,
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
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(d, 128)]));
        let x = pc.input(&[d]);
        let out = pc.reduce(Monoid::Sum, &[d], x);
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(1, 1, f32_ty);
        let k1 = CompositionKey::from_composition_with_formats(&comp, formats.clone(), vec![]);
        let k2 = CompositionKey::from_composition_with_formats(&comp, formats, vec![]);
        assert_eq!(k1, k2);
    }
}
