//! Structural stage pattern classification ([`Pattern`]) derived purely from DAG shape.

use crate::problem::DomainTransformKind;

/// Structural pattern of one fused single-launch stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Pattern {
    /// Pointwise maps only.
    Pointwise,
    /// Reduction with optional fused pointwise prologue and epilogue.
    RowReduction,
    /// Contraction with optional fused pointwise epilogue.
    Contraction,
    /// Two contractions connected through an online-softmax reduction.
    AttentionDiamond,
    /// Prefix scan stage.
    RecurrenceScan,
    /// Top-`k` selection stage.
    RadixSelect,
    /// Indexed scatter stage.
    IndexedScatter,
    /// Irreducible domain transform stage.
    DomainTransform(DomainTransformKind),
}
