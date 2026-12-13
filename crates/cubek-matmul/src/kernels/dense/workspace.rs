//! Caller-owned scratch workspace and lossy reading descriptors for dense matmul launches.

use cubecl::client::Client;
use cubecl::server::Handle;
use serde::{Deserialize, Serialize};

/// Caller-explicit control over lossy input rounding during matmul contraction.
///
/// Carried explicitly on problems and tune keys so preparation is pure and autotune keys
/// distinguish exact vs. TF32-rounded runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatmulReading {
    /// Read operand values without lossy rounding.
    #[default]
    AsStored,
    /// Permit TF32 rounding of `f32` inputs where the hardware's matrix instructions support it.
    RoundedTf32,
}

impl MatmulReading {
    /// Converts to the microkernel reading flag, suppressing TF32 rounding when a launch uses an
    /// index table (where packed word bindings cannot be indexed along a line).
    pub(crate) fn for_microkernel(
        self,
        is_indexed: bool,
    ) -> cubek_microkernel::matmul::MatmulReading {
        match (self, is_indexed) {
            (Self::RoundedTf32, false) => cubek_microkernel::matmul::MatmulReading::Rounded,
            _ => cubek_microkernel::matmul::MatmulReading::AsStored,
        }
    }
}

/// Required scratch buffer byte sizes for a workspace-backed matmul launch
/// (such as [`HypercubeLastArrivalMatmulRoutine`](crate::kernels::HypercubeLastArrivalMatmulRoutine)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MatmulWorkspaceBytes {
    /// Minimum bytes required in [`MatmulWorkspace::partials`].
    pub partials_bytes: u64,
    /// Minimum bytes required in [`MatmulWorkspace::arrivals`].
    pub arrivals_bytes: u64,
}

/// Capacity facts of a caller-owned [`MatmulWorkspace`] inspected during `prepare` without
/// touching any GPU handle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MatmulWorkspaceCapacity {
    /// Available bytes in the partials buffer.
    pub partials_bytes: u64,
    /// Available bytes in the arrival-counters buffer.
    pub arrivals_bytes: u64,
    /// Byte offset where the partials view starts past its allocation's start.
    pub partials_start_bytes: u64,
}

impl MatmulWorkspaceCapacity {
    /// Capacity matching an aligned allocation of `bytes`.
    pub const fn from_bytes(bytes: MatmulWorkspaceBytes) -> Self {
        Self {
            partials_bytes: bytes.partials_bytes,
            arrivals_bytes: bytes.arrivals_bytes,
            partials_start_bytes: 0,
        }
    }

    /// Whether this capacity holds at least `required` bytes in both buffers.
    pub const fn fits(self, required: MatmulWorkspaceBytes) -> bool {
        self.partials_bytes >= required.partials_bytes
            && self.arrivals_bytes >= required.arrivals_bytes
    }
}

impl MatmulWorkspaceCapacity {
    /// Unbounded aligned capacity used internally when probing required workspace sizes.
    pub(crate) const UNBOUNDED: Self = Self {
        partials_bytes: u64::MAX,
        arrivals_bytes: u64::MAX,
        partials_start_bytes: 0,
    };
}

/// Caller-owned scratch buffers for last-arrival matmul launches.
///
/// Sized up front via [`Matmul::workspace_bytes`](crate::Matmul::workspace_bytes) so the routine
/// performs zero per-launch GPU allocations.
///
/// # Assumptions
///
/// - Both handles live on the same device client as the matmul operands and do not alias the
///   operands or each other.
/// - `arrivals` holds zeroed `u32` words before every launch (and is reset to zero by the last
///   arriving cube of each box during execution, or cleared by the caller before reuse after a
///   failed/aborted launch).
#[derive(Debug, Clone)]
pub struct MatmulWorkspace {
    /// Scratch buffer holding partial cube-box sums in the product's accumulation element.
    pub partials: Handle,
    /// Zeroed `u32` arrival counters, one per output box.
    pub arrivals: Handle,
}

impl MatmulWorkspace {
    /// Allocates a [`MatmulWorkspace`] on `client` holding at least `bytes`, with `arrivals`
    /// initialized to zero.
    ///
    /// # Panics
    ///
    /// If `bytes.partials_bytes` or `bytes.arrivals_bytes` exceeds `usize::MAX`.
    pub fn allocate(client: &Client, bytes: MatmulWorkspaceBytes) -> Self {
        let partials_len = usize::try_from(bytes.partials_bytes.max(4))
            .expect("workspace partials bytes fit in usize");
        let arrivals_len = usize::try_from(bytes.arrivals_bytes.max(4))
            .expect("workspace arrivals bytes fit in usize");
        let partials = client.empty(partials_len);
        let zeros = vec![0u8; arrivals_len];
        let arrivals = client.create_from_slice(&zeros);
        Self { partials, arrivals }
    }

    /// Capacity facts read by routine preparation.
    pub fn capacity(&self) -> MatmulWorkspaceCapacity {
        let partials_binding = self.partials.clone().binding();
        let arrivals_binding = self.arrivals.clone().binding();
        MatmulWorkspaceCapacity {
            partials_bytes: partials_binding.size_in_used(),
            arrivals_bytes: arrivals_binding.size_in_used(),
            partials_start_bytes: partials_binding.offset_start.unwrap_or(0),
        }
    }
}
