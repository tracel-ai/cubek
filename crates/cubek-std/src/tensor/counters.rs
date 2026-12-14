//! Counters a hypercube's cubes count themselves in at ([`ArrivalCounters`]).

use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// `u32` counters the cubes of a launch meet through, in memory their caller owns.
///
/// # Assumptions
///
/// - The memory holds at least `count` words of `u32`.
/// - `count` is below 2^32, as many as a launch's positions index.
pub struct ArrivalCounters {
    memory: Handle,
    count: usize,
}

impl ArrivalCounters {
    /// The first `count` counters of `memory`.
    pub fn new(memory: Handle, count: usize) -> Self {
        let unused_bytes = memory.size_in_used() - (count * size_of::<u32>()) as u64;
        // Writing to the whole memory would settle a failure recorded on the words past them.
        let memory = memory.offset_end(unused_bytes);
        Self { memory, count }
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
}
