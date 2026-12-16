//! Identifiers, pure-math operand subspace specifications, and dimension roles in a
//! [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};

/// Index of a tensor value (input, intermediate, or output) in a
/// [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u16);

/// Index of a node in a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u16);

/// Pure mathematical subspace of one tensor value within a composition's shared `Space`.
///
/// Semantically, a value's subspace is an **unordered set** of [`Dimension`]s; no storage element
/// type or precision policy lives here (formats are bound at planning and launch time via
/// [`ProblemFormats`](crate::ProblemFormats)). For external inputs and outputs, `dimensions` also
/// preserves the caller's physical axis-to-dimension order for tensor binding.
///
/// # Assumptions
///
/// `dimensions` contains no duplicate dimensions and every dimension belongs to the enclosing
/// `ProblemComposition`'s `Space`.
///
/// # Guarantees
///
/// Uniquely identifies the subspace of one logical tensor value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValueSpec {
    /// Subspace dimensions this value spans (unique set; axis order retained for external binding).
    pub dimensions: Vec<Dimension>,
}

impl ValueSpec {
    /// Create a pure-math value specification spanning `dimensions`.
    pub fn new(dimensions: &[Dimension]) -> Self {
        Self {
            dimensions: dimensions.to_vec(),
        }
    }

    /// Whether `self` and `other` span the exact same set of dimensions, regardless of order.
    pub fn same_dimensions(&self, other: &Self) -> bool {
        self.dimensions.len() == other.dimensions.len()
            && self
                .dimensions
                .iter()
                .all(|dim| other.dimensions.contains(dim))
    }

    /// Total number of logical elements spanned by this value in `space`.
    pub fn cell_count(&self, space: &Space) -> usize {
        self.dimensions
            .iter()
            .map(|&dim| space.extent(dim))
            .product()
    }

    /// Total logical byte size of this value in `space` under storage element type `elem`.
    pub fn byte_count(&self, space: &Space, elem: ElemType) -> usize {
        self.cell_count(space) * elem.size()
    }

    /// Return this value's dimensions with every dimension in `removed` excluded.
    pub fn dimensions_without(&self, removed: &[Dimension]) -> Vec<Dimension> {
        self.dimensions
            .iter()
            .copied()
            .filter(|dim| !removed.contains(dim))
            .collect()
    }
}

/// Structural classification of each `Dimension` in a
/// [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimensionRole {
    /// Parallel output dimension never reduced by any node in the stage.
    Parallel,
    /// Reduced or scanned dimension accumulated across by a `Reduce`, `Contract`, or `Scan`.
    Reduced,
    /// Role dimension whose distinct indices select separate operands via `Restrict`.
    Role,
}
