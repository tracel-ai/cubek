//! The caller's scratch memory an attention launch keeps its partials, counters and converted
//! query in ([`AttentionWorkspace`]), and what a launch asks of it ([`AttentionWorkspaceBytes`]).

use crate::kernels::AttentionRoutineProblem;
use cubecl::client::Client;
use cubecl::server::Handle;
use cubecl::tile::launch::Decline;

/// What a routine that keeps partials, counters or a converted query in the caller's workspace
/// declines where none is attached.
pub const ATTENTION_WORKSPACE_ABSENT: Decline = Decline::Unserved {
    why: "this routine keeps partials, counters or a converted query in a caller workspace, and \
          none is attached",
};

/// What a routine that keeps partials, counters or a converted query in the caller's workspace
/// declines where the attached one is too small.
pub const ATTENTION_WORKSPACE_SHORT: Decline = Decline::Unserved {
    why: "the attached workspace holds fewer bytes than this launch's partials, counters or \
          converted query",
};

/// What a routine that keeps partials, counters or a converted query in the caller's workspace
/// declines where one of its buffers exceeds the device's largest single allocation.
pub const ATTENTION_WORKSPACE_PAST_DEVICE: Decline = Decline::DeviceLacks {
    why: "this launch's partials, counters or converted query exceed the device's largest single \
          allocation",
};

/// Bytes each region of the partials starts at a multiple of: a binding's offset into its buffer
/// is aligned so on every backend.
const PARTIALS_ALIGNMENT_BYTES: u64 = 256;

/// The bytes a launch keeps in each buffer of an [`AttentionWorkspace`], or the bytes a workspace
/// holds: a requirement and a capacity alike.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AttentionWorkspaceBytes {
    /// The partials of the cubes sharing a box: each query's output, max and sum, in the sum's
    /// element.
    pub partials_bytes: u64,
    /// The `u32` counters the cubes of a box count themselves in at.
    pub arrivals_bytes: u64,
    /// The query converted to the element its microkernel reads.
    pub query_bytes: u64,
}

impl AttentionWorkspaceBytes {
    /// No byte in any buffer: what a launch keeping nothing asks.
    pub const ZERO: Self = Self {
        partials_bytes: 0,
        arrivals_bytes: 0,
        query_bytes: 0,
    };

    /// Every byte in every buffer: the capacity a preparation sizing its workspace assumes.
    pub const UNBOUNDED: Self = Self {
        partials_bytes: u64::MAX,
        arrivals_bytes: u64::MAX,
        query_bytes: u64::MAX,
    };

    /// Whether this capacity holds `required` in every buffer.
    ///
    /// # Guarantees
    ///
    /// Holds exactly where no buffer of `required` takes more bytes than this one's.
    pub fn fits(self, required: Self) -> bool {
        self.partials_bytes >= required.partials_bytes
            && self.arrivals_bytes >= required.arrivals_bytes
            && self.query_bytes >= required.query_bytes
    }

    /// The larger of this and `other` in every buffer: what serves both.
    ///
    /// # Guarantees
    ///
    /// The covering [`fits`](Self::fits) both, and no smaller capacity does.
    pub fn covering(self, other: Self) -> Self {
        Self {
            partials_bytes: self.partials_bytes.max(other.partials_bytes),
            arrivals_bytes: self.arrivals_bytes.max(other.arrivals_bytes),
            query_bytes: self.query_bytes.max(other.query_bytes),
        }
    }

    /// Nothing, where `capacity` holds what a launch requires in this, or where it requires
    /// nothing: what a routine keeping anything in the workspace checks as it prepares.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_WORKSPACE_ABSENT`] where the launch keeps something and no workspace is
    /// attached, and [`ATTENTION_WORKSPACE_SHORT`] where the attached one is too small.
    pub fn held_by(self, capacity: Option<Self>) -> Result<(), Decline> {
        match (self == Self::ZERO, capacity) {
            (true, _) => Ok(()),
            (false, None) => Err(ATTENTION_WORKSPACE_ABSENT),
            (false, Some(capacity)) if capacity.fits(self) => Ok(()),
            (false, Some(_)) => Err(ATTENTION_WORKSPACE_SHORT),
        }
    }

    /// Nothing, where every buffer this launch requires fits within `max_allocation_bytes`.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_WORKSPACE_PAST_DEVICE`] where any required buffer exceeds
    /// `max_allocation_bytes`.
    pub fn fits_allocation_limit(self, max_allocation_bytes: u64) -> Result<(), Decline> {
        let within = self.partials_bytes <= max_allocation_bytes
            && self.arrivals_bytes <= max_allocation_bytes
            && self.query_bytes <= max_allocation_bytes;
        match within {
            true => Ok(()),
            false => Err(ATTENTION_WORKSPACE_PAST_DEVICE),
        }
    }
}

/// The caller's scratch memory for attention launches: sized once with
/// [`Attention::workspace_bytes`](crate::Attention::workspace_bytes) and attached with
/// [`AttentionTensors::with_workspace`](crate::AttentionTensors::with_workspace), so no launch
/// allocates.
///
/// # Assumptions
///
/// - Every handle lives on the client of the tensors it is attached to, and aliases neither
///   another handle nor an operand.
/// - Every handle starts on a 256-byte boundary of its buffer, as [`allocate`](Self::allocate)'s
///   do: the partials' regions start at multiples of 256 bytes past it.
/// - `arrivals` holds zeroed `u32` words when a launch starts: true after
///   [`allocate`](Self::allocate), and kept by every launch that returns `Ok`. The caller zeroes it
///   again after a launch that failed on the device.
/// - No other launch in flight writes it.
#[derive(Clone, Debug)]
pub struct AttentionWorkspace {
    /// The partials of the cubes sharing a box, in the sum's element.
    pub partials: Handle,
    /// The `u32` counters the cubes of a box count themselves in at, zeroed.
    pub arrivals: Handle,
    /// The query converted to the element its microkernel reads.
    pub query: Handle,
}

impl AttentionWorkspace {
    /// A workspace on `client` holding at least `bytes` in every buffer, its arrivals zeroed.
    ///
    /// # Assumptions
    ///
    /// Every byte count in `bytes` fits in `usize`.
    ///
    /// # Panics
    ///
    /// If any byte count in `bytes` exceeds `usize::MAX`, violating the Assumption above.
    pub fn allocate(client: &Client, bytes: AttentionWorkspaceBytes) -> Self {
        let length = |bytes: u64| {
            usize::try_from(bytes.max(4)).expect("a workspace's bytes should fit the host's usize")
        };
        Self {
            partials: client.empty(length(bytes.partials_bytes)),
            arrivals: client.create_from_slice(&vec![0u8; length(bytes.arrivals_bytes)]),
            query: client.empty(length(bytes.query_bytes)),
        }
    }

    /// The bytes each buffer holds.
    ///
    /// # Guarantees
    ///
    /// Each count is the bytes its handle spans, so a launch fitting it reads and writes inside
    /// the handles.
    pub fn capacity(&self) -> AttentionWorkspaceBytes {
        let bytes = |handle: &Handle| handle.clone().binding().size_in_used();
        AttentionWorkspaceBytes {
            partials_bytes: bytes(&self.partials),
            arrivals_bytes: bytes(&self.arrivals),
            query_bytes: bytes(&self.query),
        }
    }
}

/// What the slots of a launch whose cubes share its boxes are counted from: `split_count` slots
/// a query, one for each cube sharing its box, and boxes of `box_query_count` queries, whose cubes
/// count themselves in at a counter where the last to arrive merges the box. The bytes of a launch
/// and the views carved for it both read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSlotsShape {
    pub split_count: usize,
    pub box_query_count: usize,
}

impl AttentionSlotsShape {
    /// Counters the cubes of `problem`'s boxes count themselves in at: one a box.
    pub fn arrival_count(&self, problem: &AttentionRoutineProblem) -> usize {
        problem.batch_count
            * problem.kv_head_count
            * problem.group_count
            * problem.query_count.div_ceil(self.box_query_count)
    }

    /// Where each region of the partials starts in the workspace's partials buffer, in bytes: the
    /// outputs, the maxes and the sums, then where they end. Each region starts at a multiple of
    /// [`PARTIALS_ALIGNMENT_BYTES`]; no slot takes no byte.
    pub fn partial_starts(&self, problem: &AttentionRoutineProblem) -> [u64; 4] {
        let rows = (problem.batch_count
            * problem.kv_head_count
            * problem.group_count
            * problem.query_count) as u64;
        let element = AttentionRoutineProblem::SUM.size() as u64;
        let slots = rows * self.split_count as u64 * element;
        let max =
            (slots * problem.value_dim_count as u64).next_multiple_of(PARTIALS_ALIGNMENT_BYTES);
        let sum = max + slots.next_multiple_of(PARTIALS_ALIGNMENT_BYTES);
        [0, max, sum, sum + slots]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A capacity fits what it holds in every buffer, and a covering serves both requirements.
    #[test]
    fn a_covering_fits_both() {
        let partials = AttentionWorkspaceBytes {
            partials_bytes: 1024,
            ..AttentionWorkspaceBytes::ZERO
        };
        let arrivals = AttentionWorkspaceBytes {
            arrivals_bytes: 64,
            ..AttentionWorkspaceBytes::ZERO
        };
        let both = partials.covering(arrivals);
        assert!(both.fits(partials) && both.fits(arrivals));
        assert!(!partials.fits(arrivals));
        assert!(AttentionWorkspaceBytes::UNBOUNDED.fits(both));
        assert_eq!(
            AttentionWorkspaceBytes::default(),
            AttentionWorkspaceBytes::ZERO
        );
    }

    /// A requirement of nothing is held with no workspace; any other needs one attached that fits
    /// it in every buffer.
    #[test]
    fn a_requirement_is_held_by_a_capacity_that_fits_it() {
        let required = AttentionWorkspaceBytes {
            partials_bytes: 1024,
            ..AttentionWorkspaceBytes::ZERO
        };
        let short = AttentionWorkspaceBytes {
            partials_bytes: 1023,
            ..AttentionWorkspaceBytes::UNBOUNDED
        };

        assert_eq!(AttentionWorkspaceBytes::ZERO.held_by(None), Ok(()));
        assert_eq!(required.held_by(None), Err(ATTENTION_WORKSPACE_ABSENT));
        assert_eq!(
            required.held_by(Some(short)),
            Err(ATTENTION_WORKSPACE_SHORT)
        );
        assert_eq!(required.held_by(Some(required)), Ok(()));
    }

    /// Any required buffer above the device's largest single allocation declines; every buffer
    /// within or equal to it passes.
    #[test]
    fn a_requirement_past_the_allocation_limit_declines() {
        let limit = 1024;
        let at_limit = AttentionWorkspaceBytes {
            partials_bytes: limit,
            arrivals_bytes: limit,
            query_bytes: limit,
        };
        assert_eq!(at_limit.fits_allocation_limit(limit), Ok(()));
        assert_eq!(
            AttentionWorkspaceBytes::ZERO.fits_allocation_limit(0),
            Ok(())
        );
        for oversized in [
            AttentionWorkspaceBytes {
                partials_bytes: limit + 1,
                ..AttentionWorkspaceBytes::ZERO
            },
            AttentionWorkspaceBytes {
                arrivals_bytes: limit + 1,
                ..AttentionWorkspaceBytes::ZERO
            },
            AttentionWorkspaceBytes {
                query_bytes: limit + 1,
                ..AttentionWorkspaceBytes::ZERO
            },
        ] {
            assert_eq!(
                oversized.fits_allocation_limit(limit),
                Err(ATTENTION_WORKSPACE_PAST_DEVICE)
            );
        }
    }

    /// Each region of the partials starts aligned, past the one before it; no slot takes no byte.
    #[test]
    fn the_partials_lie_aligned_one_after_another() {
        let problem = AttentionRoutineProblem::dense((1, 4, 2), (3, 64), (32, 24), F16);
        let shape = AttentionSlotsShape {
            split_count: 5,
            box_query_count: 2,
        };
        let [out, max, sum, end] = shape.partial_starts(&problem);
        let rows = 4 * 3 * 5 * 4;
        assert_eq!(out, 0);
        assert!(max >= rows * 24 && max.is_multiple_of(PARTIALS_ALIGNMENT_BYTES));
        assert!(sum >= max + rows && sum.is_multiple_of(PARTIALS_ALIGNMENT_BYTES));
        assert_eq!(end, sum + rows);
        assert_eq!(shape.arrival_count(&problem), 2 * 2 * 2);
        let none = AttentionSlotsShape {
            split_count: 0,
            ..shape
        };
        assert_eq!(none.partial_starts(&problem), [0; 4]);
    }
}
