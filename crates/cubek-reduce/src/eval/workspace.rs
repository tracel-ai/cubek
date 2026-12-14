//! Allocates caller-owned [`ReduceWorkspace`] buffers for benchmarks and internal tests.

use crate::ReduceOperation;
use crate::kernels::{ReduceElements, ReduceOutputMode, ReduceWorkspace};
use cubecl::client::Client;

/// Allocates uninitialized [`ReduceWorkspace`] scratch buffers sized by
/// [`ReduceWorkspace::bytes_for`].
pub struct ReduceWorkspaceAllocator;

impl ReduceWorkspaceAllocator {
    /// Allocates a [`ReduceWorkspace`] on `client` large enough for every hypercube setting.
    ///
    /// # Assumptions
    ///
    /// - `axis < shape.len()`.
    ///
    /// # Panics
    ///
    /// Where `axis >= shape.len()`.
    pub fn allocate(
        client: &Client,
        shape: &[usize],
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
        output_mode: ReduceOutputMode,
    ) -> ReduceWorkspace {
        let bytes =
            ReduceWorkspace::bytes_for(client, shape, axis, operation, elements, output_mode);
        // Ensure every allocation holds at least one u32 because some runtimes reject 0-byte buffers.
        let at_least_one = |bytes: u64| (bytes as usize).max(size_of::<u32>());
        ReduceWorkspace {
            partials: client.empty(at_least_one(bytes.partials_bytes)),
            partial_indices: client.empty(at_least_one(bytes.partial_indices_bytes)),
            arrivals: client.empty(at_least_one(bytes.arrivals_bytes)),
        }
    }
}
