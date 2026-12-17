//! Counters a hypercube's cubes count themselves in at ([`ArrivalCounters`]).

use cubecl::server::Handle;

/// `u32` counters the cubes of a launch meet through, in memory their caller owns.
///
/// # Assumptions
///
/// - `count` is below 2^32, as many as a launch's positions index.
pub struct ArrivalCounters {
    memory: Handle,
    count: usize,
}

impl ArrivalCounters {
    /// The first `count` counters of `memory`.
    ///
    /// # Assumptions
    ///
    /// - `memory` starts on a 4-byte boundary and holds at least `count` words of `u32`.
    ///
    /// # Panics
    ///
    /// Where `memory` is not 4-byte aligned or holds fewer than `count` words of `u32`.
    pub fn new(memory: Handle, count: usize) -> Self {
        let word_bytes = size_of::<u32>() as u64;
        let start_bytes = memory.offset_start.unwrap_or(0);
        assert!(
            start_bytes.is_multiple_of(word_bytes),
            "arrival counters start at byte {start_bytes}, not {word_bytes}-byte aligned"
        );
        let held = memory.size_in_used() / word_bytes;
        assert!(count as u64 <= held, "{held} counters held, {count} asked");
        let unused_bytes = memory.size_in_used() - count as u64 * word_bytes;
        // Writing to the whole memory would settle a failure recorded on the words past them.
        let memory = memory.offset_end(unused_bytes);
        Self { memory, count }
    }

    /// Consumes this handle wrapper and returns its bounded backing handle and counter count.
    pub fn into_raw(self) -> (Handle, usize) {
        (self.memory, self.count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::CubeElement;

    #[test]
    #[should_panic(expected = "1 counters held, 2 asked")]
    fn refuses_more_counters_than_a_sliced_memory_holds() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[7; 2]));
        ArrivalCounters::new(memory.offset_end(4), 2);
    }

    #[test]
    #[should_panic(expected = "not 4-byte aligned")]
    fn refuses_misaligned_counter_memory() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[7; 2]));
        ArrivalCounters::new(memory.offset_start(2), 1);
    }
}
