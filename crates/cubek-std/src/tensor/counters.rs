//! Counters a hypercube's cubes count themselves in at ([`ArrivalCounters`]).

use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;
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

    /// The counters as a kernel's argument without clearing their contents.
    ///
    /// # Assumptions
    ///
    /// - The first `count` counters already hold `0u32`.
    ///
    /// # Guarantees
    ///
    /// - Launches no kernel and performs no host or device copy.
    pub fn into_arg(self) -> BufferArg {
        // Safety: `new` verified `self.memory` is 4-byte aligned and holds `self.count` words of
        // `u32`.
        unsafe { BufferArg::from_raw_parts(self.memory, self.count) }
    }

    /// The counters as a kernel's argument, zero whatever they held.
    pub fn into_zeroed_arg(self, client: &Client) -> BufferArg {
        let cube_dim = CubeDim::new(client, self.count);
        // Safety: the memory holds `count` words, and the kernel writes no unit past them.
        unsafe {
            zero_counters::launch_unchecked(
                client,
                calculate_cube_count_elemwise(client, self.count, cube_dim),
                cube_dim,
                BufferArg::from_raw_parts(self.memory.clone(), self.count),
            );
            BufferArg::from_raw_parts(self.memory, self.count)
        }
    }
}

/// Writes zero to every counter.
///
/// # Operand Leaves
///
/// - `counters`: the counters, one a unit.
#[cube(launch_unchecked)]
fn zero_counters(counters: &mut [u32]) {
    if ABSOLUTE_POS < counters.len() {
        counters[ABSOLUTE_POS] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroes_its_counters_and_no_word_past_them() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[7; 1003]));
        ArrivalCounters::new(memory.clone(), 1001).into_zeroed_arg(&client);
        let words = client.read_one(memory).expect("the counters read back");
        let words = u32::from_bytes(&words);
        assert!(words[..1001].iter().all(|word| *word == 0));
        assert_eq!(words[1001..], [7, 7]);
    }

    #[test]
    fn into_arg_preserves_existing_counter_words() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[7; 9]));
        let _arg = ArrivalCounters::new(memory.clone(), 5).into_arg();
        let words = client.read_one(memory).expect("the counters read back");
        assert_eq!(u32::from_bytes(&words), &[7; 9]);
    }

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
