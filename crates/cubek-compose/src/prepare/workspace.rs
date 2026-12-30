//! Explicit caller-owned workspace policy ([`WorkspacePolicy`]), capacity budget
//! ([`WorkspaceBudget`]), and prepared scratch layout ([`WorkspaceLayout`]).

/// Capacities and start byte offsets of caller-owned scratch buffers checked during kernel
/// selection before preparing a multi-cube split launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WorkspaceBudget {
    /// Cells available for partial values, in the reduction accumulator element.
    pub value_count: usize,
    /// Cells available for partial indices, in `u32`, when the carrier keeps indices.
    pub index_count: usize,
    /// Counters available for arrived parts per row box, in `u32`.
    pub arrival_count: usize,
    /// Byte offset past the backing buffer start for partial values.
    pub partials_start_bytes: u64,
    /// Byte offset past the backing buffer start for partial indices.
    pub partial_indices_start_bytes: u64,
    /// Byte offset past the backing buffer start for arrival counters.
    pub arrivals_start_bytes: u64,
}

impl WorkspaceBudget {
    /// Returns whether every scratch buffer holds at least the cells required by `layout`, with
    /// 4-byte-aligned arrival counters.
    pub fn holds(&self, layout: &WorkspaceLayout) -> bool {
        self.value_count >= layout.value_count
            && self.index_count >= layout.index_count
            && self.arrival_count >= layout.arrival_count
            && self
                .arrivals_start_bytes
                .is_multiple_of(size_of::<u32>() as u64)
    }
}

/// Caller-supplied scratch workspace policy passed explicitly to launch preparation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum WorkspacePolicy {
    /// No scratch workspace is supplied; multi-cube split stages requiring partials decline.
    #[default]
    Absent,
    /// Unbounded scratch workspace assumed for synthetic tuning keys and capacity sizing.
    Unbounded,
    /// Concrete caller-owned scratch buffers checked against the stage's required layout.
    Bounded(WorkspaceBudget),
}

/// Exact scratch cell counts and byte sizes required by a prepared multi-cube split launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WorkspaceLayout {
    /// Required partial-value cells, in the accumulator element.
    pub value_count: usize,
    /// Required partial-index cells, in `u32` (`0` when no indices are carried).
    pub index_count: usize,
    /// Required `u32` arrival counters.
    pub arrival_count: usize,
    /// Required partial-value buffer size, in bytes.
    pub partials_bytes: usize,
    /// Required partial-index buffer size, in bytes.
    pub partial_indices_bytes: usize,
    /// Required arrival-counter buffer size, in bytes.
    pub arrivals_bytes: usize,
}

impl WorkspaceLayout {
    /// Returns the sum of partial-value and partial-index scratch bytes (excluding retained
    /// arrival counters).
    pub const fn non_retained_bytes(&self) -> usize {
        self.partials_bytes
            .saturating_add(self.partial_indices_bytes)
    }

    /// Returns the component-wise maximum of `self` and `other`.
    pub fn max(self, other: Self) -> Self {
        Self {
            value_count: self.value_count.max(other.value_count),
            index_count: self.index_count.max(other.index_count),
            arrival_count: self.arrival_count.max(other.arrival_count),
            partials_bytes: self.partials_bytes.max(other.partials_bytes),
            partial_indices_bytes: self.partial_indices_bytes.max(other.partial_indices_bytes),
            arrivals_bytes: self.arrivals_bytes.max(other.arrivals_bytes),
        }
    }
}
