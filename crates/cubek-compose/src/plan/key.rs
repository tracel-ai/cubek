//! Idempotent autotune key ([`CompositionKey`]) for any [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Dimension;
use cubek_std::tune_key::{KeyedExtent, LineAlignment};

use crate::problem::{ProblemComposition, ProblemNode};

/// Topology and bucketed-extent autotune key derived purely from a composition's structure,
/// extents, alignments, quantization schemes, and storage tile shapes (never operand values).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompositionKey<E = ()> {
    pub extents: Vec<(Dimension, KeyedExtent)>,
    pub value_elems: Vec<ElemType>,
    pub value_schemes: Vec<Option<QuantScheme>>,
    pub value_tile_shapes: Vec<Option<Vec<usize>>>,
    pub alignments: Vec<LineAlignment>,
    pub nodes: Vec<ProblemNode<E>>,
}

impl<E: Clone + Eq + core::hash::Hash> CompositionKey<E> {
    /// Build an idempotent [`CompositionKey`] from `composition` and per-value `alignments`.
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
        let value_elems = composition.values.iter().map(|v| v.elem).collect();
        let value_schemes = composition.values.iter().map(|v| v.scheme).collect();
        let value_tile_shapes = composition
            .values
            .iter()
            .map(|v| v.tile_shape.clone())
            .collect();
        Self {
            extents,
            value_elems,
            value_schemes,
            value_tile_shapes,
            alignments,
            nodes: composition.nodes.clone(),
        }
    }
}
