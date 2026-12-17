//! Dense identifier ([`NodeId`]) indexing a node table within a composition.

/// Index of one node within a composition's node table.
///
/// # Guarantees
///
/// [`index`](Self::index) returns the exact `u16` value passed to [`new`](Self::new) widened to
/// `usize`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct NodeId(u16);

impl NodeId {
    /// Creates an identifier for slot `index`.
    pub const fn new(index: u16) -> Self {
        Self(index)
    }

    /// Returns the zero-based slot index in the node table.
    pub const fn index(&self) -> usize {
        self.0 as usize
    }
}

#[cfg(test)]
mod tests {
    use super::NodeId;

    #[test]
    fn node_id_round_trips_index() {
        let id = NodeId::new(7);
        assert_eq!(id.index(), 7);
        assert_ne!(id, NodeId::new(8));
    }
}
