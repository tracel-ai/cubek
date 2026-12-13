use crate::attention::{G, Q, S};
use core::num::NonZeroUsize;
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

/// Its counts past one, each as ` name=count`: what of a cube is not a plane of one head.
impl core::fmt::Display for CubePlaneLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let counts = [
            ("heads", self.heads),
            ("planes_along_queries", self.planes_along_queries),
            ("planes_along_keys", self.planes_along_keys),
        ];
        counts
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .try_for_each(|(name, count)| write!(f, " {name}={count}"))
    }
}

impl CubePlaneLayout {
    /// The planes settings ask a cube for: `heads` heads, each held by `planes_along_queries`
    /// planes along its queries and `planes_along_keys` along their keys.
    pub(crate) fn new(
        heads: NonZeroUsize,
        planes_along_queries: NonZeroUsize,
        planes_along_keys: NonZeroUsize,
    ) -> Self {
        Self {
            heads: heads.get(),
            planes_along_queries: planes_along_queries.get(),
            planes_along_keys: planes_along_keys.get(),
        }
    }

    /// This layout on an item whose group holds `group` heads: no more heads than the group has.
    pub(crate) fn within_group(self, group: usize) -> Self {
        Self {
            heads: self.heads.min(group),
            ..self
        }
    }
}
