use crate::dual_contract::plane::ScoreHolder;
use crate::dual_contract::{DV, DualContractWorkItem, G, Q, S};
use core::num::NonZeroUsize;
use cubecl::tile::Dimension;

/// How a cube lays its planes over its box: a plane for every head it holds, along every plane of
/// a head's queries, along every plane of the same rows' keys, and along every plane splitting the
/// same rows' value dim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubePlaneLayout {
    pub heads: usize,
    pub planes_along_queries: usize,
    pub planes_along_keys: usize,
    pub planes_along_values: usize,
}

impl CubePlaneLayout {
    /// Planes one cube holds.
    pub fn planes(&self) -> usize {
        self.heads * self.planes_along_queries * self.planes_along_keys * self.planes_along_values
    }

    /// Groups of planes holding the same rows, one for every head along every plane of its
    /// queries.
    pub fn row_groups(&self) -> usize {
        self.heads * self.planes_along_queries
    }

    /// Its planes along each dimension of the box (`G`, `Q`, `S`).
    pub fn counts(&self) -> [(Dimension, usize); 3] {
        [
            (G, self.heads),
            (Q, self.planes_along_queries),
            (S, self.planes_along_keys),
        ]
    }

    /// Its planes along each active dimension of the box, appending `(DV, planes_along_values)`
    /// only when the value dim is split across planes.
    pub fn active_counts(&self) -> Vec<(Dimension, usize)> {
        let mut counts = self.counts().to_vec();
        if self.planes_along_values > 1 {
            counts.push((DV, self.planes_along_values));
        }
        counts
    }
}

/// Its counts past one, each as ` name=count`: what of a cube is not a plane of one head.
impl core::fmt::Display for CubePlaneLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let counts = [
            ("heads", self.heads),
            ("planes_along_queries", self.planes_along_queries),
            ("planes_along_keys", self.planes_along_keys),
            ("planes_along_values", self.planes_along_values),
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
            planes_along_values: 1,
        }
    }

    /// This layout with `planes_along_values` planes splitting each row's value dim.
    pub(crate) fn with_planes_along_values(self, planes_along_values: NonZeroUsize) -> Self {
        Self {
            planes_along_values: planes_along_values.get(),
            ..self
        }
    }

    /// The work item one plane of this layout solves, with `val_dim` divided across the planes
    /// along `DV`.
    ///
    /// # Assumptions
    ///
    /// - `item.val_dim` is a multiple of `self.planes_along_values`.
    pub(crate) fn plane_item(&self, item: DualContractWorkItem) -> DualContractWorkItem {
        DualContractWorkItem {
            val_dim: item.val_dim / self.planes_along_values,
            ..item
        }
    }

    /// This layout on an item whose group holds `group` heads: no more heads than the group has.
    pub(crate) fn within_group(self, group: usize) -> Self {
        Self {
            heads: self.heads.min(group),
            ..self
        }
    }

    /// Whether this plane layout can run planes holding their scores in `holder`: fragment-score
    /// planes compose splitting along keys, values, and row groups freely; windowed-score planes
    /// hold all values in one plane and require one row group when splitting keys.
    pub(crate) fn admits_score_holder(&self, holder: ScoreHolder) -> bool {
        match holder {
            ScoreHolder::Fragments => true,
            ScoreHolder::Window => {
                self.planes_along_values == 1
                    && (self.planes_along_keys == 1 || self.row_groups() == 1)
            }
        }
    }
}
