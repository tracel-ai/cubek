//! Allocates caller-owned [`ReduceWorkspace`] buffers for benchmarks and internal tests.

use crate::ReduceOperation;
use crate::kernels::{ReduceElements, ReduceOutputMode, ReduceWorkspace};
use cubecl::bytes::Bytes;
use cubecl::client::Client;

/// Allocates zero-initialized [`ReduceWorkspace`] scratch buffers sized by
/// [`ReduceWorkspace::bytes_for`].
pub struct ReduceWorkspaceAllocator;

impl ReduceWorkspaceAllocator {
    /// Allocates a [`ReduceWorkspace`] on `client` large enough for every hypercube setting.
    ///
    /// # Assumptions
    ///
    /// - `axis < shape.len()`.
    ///
    /// # Guarantees
    ///
    /// - Every arrival counter is initialized to zero.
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
        let counters = at_least_one(bytes.arrivals_bytes) / size_of::<u32>();
        ReduceWorkspace {
            partials: client.empty(at_least_one(bytes.partials_bytes)),
            partial_indices: client.empty(at_least_one(bytes.partial_indices_bytes)),
            arrivals: client.create(Bytes::from_elems(vec![0u32; counters])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::arrivals_of;
    use cubecl::ir::{ElemType, FloatKind};

    #[test]
    fn its_counters_hold_zero() {
        let client = cubecl::test_device().client();
        let operation = ReduceOperation::Max;
        let elements =
            ReduceElements::for_operation(operation, ElemType::Float(FloatKind::F32), None);
        let workspace = ReduceWorkspaceAllocator::allocate(
            &client,
            &[3, 70001],
            1,
            operation,
            elements,
            ReduceOutputMode::Single,
        );
        let counts = arrivals_of(&client, workspace);
        assert!(counts.iter().all(|count| *count == 0));
    }
}
