use crate::attention::{G, Q, S};
use cubecl::tile::Dimension;

/// How a cube lays its planes over its box: a plane for every head it holds, along every plane of
/// a head's queries, along every plane of the same rows' keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubePlaneLayout {
    pub heads: usize,
    pub planes_along_queries: usize,
    pub planes_along_keys: usize,
}

impl CubePlaneLayout {
    /// Planes one cube holds.
    pub fn planes(&self) -> usize {
        self.heads * self.planes_along_queries * self.planes_along_keys
    }

    /// Groups of planes holding the same rows, one for every head along every plane of its
    /// queries.
    pub fn row_groups(&self) -> usize {
        self.heads * self.planes_along_queries
    }

    /// Its planes along each dimension of the box.
    pub fn counts(&self) -> [(Dimension, usize); 3] {
        [
            (G, self.heads),
            (Q, self.planes_along_queries),
            (S, self.planes_along_keys),
        ]
    }
}
