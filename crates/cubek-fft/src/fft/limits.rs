//! Per-device limits used when launching FFT decompositions.

use cubecl::prelude::*;
use cubek_std::Hardware;

/// Largest power-of-two `n_fft` such that a shared-memory radix-2 butterfly
/// over `dtype` fits in this device's per-cube shared-memory budget.
///
/// Each cube FFT allocates two shared buffers of `n_fft` elements (real and
/// imaginary), so `2 * dtype.size() * n_fft <= hw.shared_memory_budget()`.
pub(crate) fn max_shared_fft_n(client: &Client, dtype: ElemType) -> usize {
    let budget = Hardware::from_client(client).shared_memory_budget();
    let max_elems = budget / (2 * dtype.size().max(1));
    floor_power_of_two(max_elems)
}

fn floor_power_of_two(n: usize) -> usize {
    assert!(n > 0, "device reports zero shared memory / units");
    1usize << (usize::BITS - 1 - n.leading_zeros())
}
