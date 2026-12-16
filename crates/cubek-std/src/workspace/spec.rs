//! Passive workspace sizing specification ([`WorkspaceSpec`]).

/// Scratch and arrival-counter byte requirements of a prepared launch or multi-launch plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct WorkspaceSpec {
    /// Minimum bytes of scratch tensor memory required (intermediate stages or split partials).
    pub scratch_bytes: u64,
    /// Minimum number of zero-initialized `u32` arrival counters required.
    pub arrival_counter_count: u32,
}

impl WorkspaceSpec {
    /// Empty workspace requiring zero scratch bytes and zero counters.
    pub const EMPTY: Self = Self {
        scratch_bytes: 0,
        arrival_counter_count: 0,
    };

    /// Minimum total byte capacity required to hold both scratch and 4-byte-aligned counters.
    pub const fn total_bytes(self) -> u64 {
        let aligned_scratch = self.scratch_bytes.next_multiple_of(4);
        aligned_scratch + (self.arrival_counter_count as u64) * 4
    }

    /// Component-wise maximum of two workspace specifications.
    pub const fn max(self, other: Self) -> Self {
        Self {
            scratch_bytes: if self.scratch_bytes >= other.scratch_bytes {
                self.scratch_bytes
            } else {
                other.scratch_bytes
            },
            arrival_counter_count: if self.arrival_counter_count >= other.arrival_counter_count {
                self.arrival_counter_count
            } else {
                other.arrival_counter_count
            },
        }
    }

    /// Whether no device memory is required.
    pub const fn is_empty(self) -> bool {
        self.scratch_bytes == 0 && self.arrival_counter_count == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_spec_aligns_counters_to_four_bytes() {
        let spec = WorkspaceSpec {
            scratch_bytes: 5,
            arrival_counter_count: 3,
        };
        assert_eq!(spec.total_bytes(), 8 + 12);
        assert!(!spec.is_empty());
        assert!(WorkspaceSpec::EMPTY.is_empty());
    }
}
