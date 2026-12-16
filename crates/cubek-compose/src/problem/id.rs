//! Identifiers, operand value specifications, and dimension roles in a
//! [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Dimension;

/// Index of a tensor value (input, intermediate, or output) in a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u16);

/// Index of a node in a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u16);

/// Logical specification of one tensor value on a subspace of the composition's shared `Space`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValueSpec {
    /// Subspace dimensions this value spans, in logical order.
    pub dimensions: Vec<Dimension>,
    /// Logical element type of the value.
    pub elem: ElemType,
    /// Optional quantization scheme under which this value is stored.
    pub scheme: Option<QuantScheme>,
    /// Optional storage tiling shape (for pre-tiled weights or tiled outputs).
    pub tile_shape: Option<Vec<usize>>,
    /// Optional role dimension paired with distinct indices (e.g. gate vs up projections).
    pub role_dimension: Option<Dimension>,
    /// Whether this value is an external input to the composition.
    pub is_input: bool,
    /// Whether this value is a caller-observed output of the composition.
    pub is_output: bool,
}

impl ValueSpec {
    /// Create a plain unquantized input value spec spanning `dimensions`.
    pub fn input(dimensions: Vec<Dimension>, elem: ElemType) -> Self {
        Self {
            dimensions,
            elem,
            scheme: None,
            tile_shape: None,
            role_dimension: None,
            is_input: true,
            is_output: false,
        }
    }

    /// Create a plain unquantized intermediate value spec spanning `dimensions`.
    pub fn intermediate(dimensions: Vec<Dimension>, elem: ElemType) -> Self {
        Self {
            dimensions,
            elem,
            scheme: None,
            tile_shape: None,
            role_dimension: None,
            is_input: false,
            is_output: false,
        }
    }

    /// Return a copy of this spec marked as a caller output.
    pub fn as_output(mut self) -> Self {
        self.is_output = true;
        self
    }

    /// Return a copy of this spec carrying quantization `scheme`.
    pub fn with_scheme(mut self, scheme: QuantScheme) -> Self {
        self.scheme = Some(scheme);
        self
    }

    /// Return a copy of this spec carrying storage tiling `shape`.
    pub fn with_tile_shape(mut self, shape: Vec<usize>) -> Self {
        self.tile_shape = Some(shape);
        self
    }
}

/// Structural classification of each `Dimension` in a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimensionRole {
    /// Parallel output dimension never reduced by any node in the stage.
    Parallel,
    /// Reduced or scanned dimension accumulated across by a `Reduce`, `Contract`, or `Scan`.
    Reduced,
    /// Role dimension whose distinct indices select separate operands via `Restrict`.
    Role,
}
