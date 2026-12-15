//! The scratch a reduction's caller gives it ([`ReduceWorkspace`]): cubek allocates none.

use crate::kernels::{
    HypercubeLastArrivalReduceRoutine, ReduceDomainValidator, ReduceElements, ReduceOutputMode,
    ReduceRoutineProblem, ReduceWorkspaceCapacity,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::server::Handle;
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;

/// What should hold of a launch that finds its caller's workspace gone.
pub const WORKSPACE_CHECKED_BY_PREPARE: &str =
    "prepare declines a launch whose caller gave no workspace";

/// The scratch of a reduction whose last cube merges a row split across cubes, which its caller
/// allocates and owns: each cube's partial, its indices where the carrier keeps any, and one arrival
/// counter a box of rows.
///
/// # Assumptions
///
/// - Its buffers live on the client the tensors it is given with launch on.
/// - Every counter of `arrivals` holds zero when the caller first gives the workspace.
/// - The launches given one workspace run sequentially, each starting after the previous ends.
/// - Its three buffers are disjoint from each other and from the input and outputs of every launch
///   given them.
///
/// # Guarantees
///
/// - Every launch leaves the counters at zero, so one workspace serves every launch after it.
#[derive(Debug, Clone)]
pub struct ReduceWorkspace {
    /// The partials, in the accumulator's element.
    pub partials: Handle,
    /// The partials' indices, in `u32`.
    pub partial_indices: Handle,
    /// The arrival counters, `u32` each, zero.
    pub arrivals: Handle,
}

/// The byte sizes each buffer of a [`ReduceWorkspace`] must hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceWorkspaceBytes {
    pub partials_bytes: u64,
    pub partial_indices_bytes: u64,
    pub arrivals_bytes: u64,
}

impl ReduceWorkspace {
    /// The bytes a workspace takes for reducing an input of `shape` along `axis` by `operation`
    /// in `elements` on `client`'s device, with `output_mode` selecting single-output or
    /// fused values-and-indices: enough for every setting of the last-arrival hypercube, at every
    /// width, so it serves whichever the strategy picks.
    ///
    /// # Assumptions
    ///
    /// - `axis < shape.len()`.
    ///
    /// # Guarantees
    ///
    /// - The bytes serve an input of `shape` in any layout: the partials are laid out by the
    ///   shape alone, whatever the input's strides.
    ///
    /// # Panics
    ///
    /// Where `axis >= shape.len()`.
    pub fn bytes_for(
        client: &Client,
        shape: &[usize],
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
        output_mode: ReduceOutputMode,
    ) -> ReduceWorkspaceBytes {
        let operation = match output_mode {
            ReduceOutputMode::WithIndices => {
                ReduceDomainValidator::indexed_operation(operation).unwrap_or(operation)
            }
            ReduceOutputMode::Single => operation,
        };
        let hw = Hardware::from_client(client);
        let problem = ReduceRoutineProblem::of_shape(shape, axis, operation, elements, output_mode);
        let along_reduced = ReduceRoutineProblem {
            contiguous: Some(axis),
            ..problem.clone()
        };
        let mut capacity = HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &problem).max(
            HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &along_reduced),
        );
        if let Some(other_axis) = (0..shape.len()).find(|&dim| dim != axis) {
            let along_batch = ReduceRoutineProblem {
                contiguous: Some(other_axis),
                ..problem
            };
            capacity = capacity.max(HypercubeLastArrivalReduceRoutine::capacity_bound(
                &hw,
                &along_batch,
            ));
        }
        ReduceWorkspaceBytes {
            partials_bytes: capacity.value_count as u64 * elements.accumulator.size() as u64,
            partial_indices_bytes: capacity.index_count as u64 * size_of::<u32>() as u64,
            arrivals_bytes: capacity.arrival_count as u64 * size_of::<u32>() as u64,
        }
    }
}

impl ReduceWorkspace {
    /// The cell capacities and start byte offsets its buffers hold, its partials measured in
    /// `accumulator`.
    pub(crate) fn capacity_in(&self, accumulator: ElemType) -> ReduceWorkspaceCapacity {
        ReduceWorkspaceCapacity {
            value_count: (self.partials.size_in_used() / accumulator.size() as u64) as usize,
            index_count: (self.partial_indices.size_in_used() / size_of::<u32>() as u64) as usize,
            arrival_count: (self.arrivals.size_in_used() / size_of::<u32>() as u64) as usize,
            partials_start_bytes: self.partials.offset_start.unwrap_or(0),
            partial_indices_start_bytes: self.partial_indices.offset_start.unwrap_or(0),
            arrivals_start_bytes: self.arrivals.offset_start.unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    const SHAPE: [usize; 2] = [3, 70001];
    const AXIS: usize = 1;

    fn max_elements() -> ReduceElements {
        let f32 = ElemType::Float(FloatKind::F32);
        ReduceElements::for_operation(ReduceOperation::Max, f32, None)
    }

    fn bound(operation: ReduceOperation, output_mode: ReduceOutputMode) -> ReduceWorkspaceBytes {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        let problem =
            ReduceRoutineProblem::of_shape(&SHAPE, AXIS, operation, max_elements(), output_mode);
        let along_batch = ReduceRoutineProblem {
            contiguous: Some(0),
            ..problem.clone()
        };
        let capacity = HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &problem).max(
            HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &along_batch),
        );
        ReduceWorkspaceBytes {
            partials_bytes: 4 * capacity.value_count as u64,
            partial_indices_bytes: 4 * capacity.index_count as u64,
            arrivals_bytes: 4 * capacity.arrival_count as u64,
        }
    }

    #[test]
    fn a_workspace_takes_what_the_last_arrival_hypercube_takes() {
        let bytes = ReduceWorkspace::bytes_for(
            &cubecl::test_device().client(),
            &SHAPE,
            AXIS,
            ReduceOperation::Max,
            max_elements(),
            ReduceOutputMode::Single,
        );
        assert_eq!(bytes, bound(ReduceOperation::Max, ReduceOutputMode::Single));
    }

    #[test]
    fn a_max_with_its_indices_takes_an_argmaxs_workspace() {
        let bytes = ReduceWorkspace::bytes_for(
            &cubecl::test_device().client(),
            &SHAPE,
            AXIS,
            ReduceOperation::Max,
            max_elements(),
            ReduceOutputMode::WithIndices,
        );
        assert_eq!(
            bytes,
            bound(ReduceOperation::ArgMax, ReduceOutputMode::WithIndices)
        );
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_workspace_along_an_axis_past_the_rank_panics() {
        ReduceWorkspace::bytes_for(
            &cubecl::test_device().client(),
            &SHAPE,
            SHAPE.len(),
            ReduceOperation::Max,
            max_elements(),
            ReduceOutputMode::Single,
        );
    }

    #[test]
    fn a_workspace_holds_as_many_cells_as_its_buffers() {
        let client = cubecl::test_device().client();
        let workspace = ReduceWorkspace {
            partials: client.empty(64),
            partial_indices: client.empty(32),
            arrivals: client.empty(8),
        };
        let capacity = workspace.capacity_in(ElemType::Float(FloatKind::F64));
        assert_eq!(
            capacity,
            ReduceWorkspaceCapacity {
                value_count: 8,
                index_count: 8,
                arrival_count: 2,
                partials_start_bytes: 0,
                partial_indices_start_bytes: 0,
                arrivals_start_bytes: 0,
            }
        );
    }

    #[test]
    fn a_workspace_records_scratch_start_byte_offsets() {
        let client = cubecl::test_device().client();
        let workspace = ReduceWorkspace {
            partials: client.empty(64).offset_start(4),
            partial_indices: client.empty(32).offset_start(8),
            arrivals: client.empty(8).offset_start(2),
        };
        let capacity = workspace.capacity_in(ElemType::Float(FloatKind::F32));
        assert_eq!(capacity.partials_start_bytes, 4);
        assert_eq!(capacity.partial_indices_start_bytes, 8);
        assert_eq!(capacity.arrivals_start_bytes, 2);
    }

    #[test]
    fn bytes_for_covers_transposed_non_last_axis_with_unit_stride() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let shape = [70001, 4];
        let axis = 0;
        let bytes = ReduceWorkspace::bytes_for(
            &client,
            &shape,
            axis,
            ReduceOperation::Max,
            max_elements(),
            ReduceOutputMode::Single,
        );
        let transposed = ReduceRoutineProblem {
            contiguous: Some(axis),
            ..ReduceRoutineProblem::of_shape(
                &shape,
                axis,
                ReduceOperation::Max,
                max_elements(),
                ReduceOutputMode::Single,
            )
        };
        let needed = HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &transposed);
        assert!(bytes.partials_bytes >= needed.value_count as u64 * 4);
        assert!(bytes.arrivals_bytes >= needed.arrival_count as u64 * 4);
    }
}
