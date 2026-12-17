//! Dense identifier ([`TensorId`]) indexing an operand table within a composition.

/// Index of one operand within a composition's operand table.
///
/// # Guarantees
///
/// [`index`](Self::index) returns the exact `u16` value passed to [`new`](Self::new) widened to
/// `usize`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct TensorId(u16);

impl TensorId {
    /// Creates an identifier for slot `index`.
    pub const fn new(index: u16) -> Self {
        Self(index)
    }

    /// Returns the zero-based slot index in the operand table.
    pub const fn index(&self) -> usize {
        self.0 as usize
    }
}

#[cfg(test)]
mod tests {
    use super::TensorId;

    #[test]
    fn tensor_id_round_trips_index() {
        let id = TensorId::new(42);
        assert_eq!(id.index(), 42);
        assert_ne!(id, TensorId::new(43));
    }
}
