//! Element types of a matrix multiplication's three operands.

use core::fmt::{Display, Formatter};
use cubecl::ir::ElemType;
use serde::{Deserialize, Serialize};

/// Element types of the left-hand side, right-hand side, and output tensors of a matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatmulElements {
    /// Element type of the left-hand side operand (or decoded element for packed inputs).
    pub lhs: ElemType,
    /// Element type of the right-hand side operand (or decoded element for packed inputs).
    pub rhs: ElemType,
    /// Element type of the output tensor.
    pub out: ElemType,
}

impl MatmulElements {
    /// All three operands share `elem`.
    pub const fn uniform(elem: ElemType) -> Self {
        Self {
            lhs: elem,
            rhs: elem,
            out: elem,
        }
    }

    /// Explicit `(lhs, rhs, out)` element types.
    pub const fn new(lhs: ElemType, rhs: ElemType, out: ElemType) -> Self {
        Self { lhs, rhs, out }
    }

    /// Whether all three operands share a single element type.
    pub fn is_uniform(self) -> bool {
        self.lhs == self.rhs && self.lhs == self.out
    }
}

impl Display for MatmulElements {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        if self.is_uniform() {
            write!(f, "{}", self.out)
        } else {
            write!(f, "({} * {} -> {})", self.lhs, self.rhs, self.out)
        }
    }
}
