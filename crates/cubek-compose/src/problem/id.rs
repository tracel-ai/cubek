//! Identifiers, operand value specifications, and dimension roles in a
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

/// Logical specification of one tensor value on a subspace of the composition's shared `Space`.
///
/// # Assumptions
///
/// `dimensions` contains no duplicate dimensions and every dimension belongs to the enclosing
/// `ProblemComposition`'s `Space`.
///
/// # Guarantees
///
/// Uniquely identifies the subspace and element type of one logical tensor value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValueSpec {
    /// Subspace dimensions this value spans in logical order (Position Usage and Arrival Usage).
    pub dimensions: Vec<Dimension>,
    /// Logical element type of the value.
    pub elem: ElemType,
}

impl ValueSpec {
    /// Create a value specification spanning `dimensions` with element type `elem`.
    pub fn new(dimensions: &[Dimension], elem: ElemType) -> Self {
        Self {
            dimensions: dimensions.to_vec(),
            elem,
        }
    }

    /// Total number of logical elements spanned by this value in `space`.
    pub fn cell_count(&self, space: &Space) -> usize {
        self.dimensions
            .iter()
            .map(|&dim| space.extent(dim))
            .product()
    }

    /// Total logical byte size of this value in `space`.
    pub fn byte_count(&self, space: &Space) -> usize {
        self.cell_count(space) * self.elem.size()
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
