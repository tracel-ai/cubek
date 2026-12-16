//! Caller-owned scratch workspace and lossy reading descriptors for dense matmul launches.

use crate::kernels::{
    HypercubeLastArrivalMatmulRoutine, MatmulRoutineProblem, MatmulRoutineSettings, OperandKind,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::server::Handle;
use cubek_std::Hardware;
use cubek_std::config::MatmulConfig;
use serde::{Deserialize, Serialize};

/// Minimum byte length allocated for a workspace handle so no runtime receives a zero-byte buffer.
const MIN_WORKSPACE_BYTES: u64 = size_of::<u32>() as u64;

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
    /// Apply the caller's precision policy to ordinary F32 products only.
    /// Hardware support and indexed reads are checked when preparing the routine.
    pub fn from_config(config: &MatmulConfig, inputs: [(OperandKind, ElemType); 2]) -> Self {
        let f32 = (OperandKind::Float, ElemType::Float(FloatKind::F32));
        if config.allow_tf32 && inputs == [f32; 2] {
            Self::RoundedTf32
        } else {
            Self::AsStored
        }
    }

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
    /// Byte offset where the arrival-counters view starts past its allocation's start.
    pub arrivals_start_bytes: u64,
}

impl MatmulWorkspaceCapacity {
    /// Capacity matching an aligned allocation of `bytes`.
    pub const fn from_bytes(bytes: MatmulWorkspaceBytes) -> Self {
        Self {
            partials_bytes: bytes.partials_bytes,
            arrivals_bytes: bytes.arrivals_bytes,
            partials_start_bytes: 0,
            arrivals_start_bytes: 0,
        }
    }

    /// Whether this capacity holds at least `required` bytes in both buffers with 4-byte-aligned
    /// arrival counters.
    pub const fn fits(self, required: MatmulWorkspaceBytes) -> bool {
        self.partials_bytes >= required.partials_bytes
            && self.arrivals_bytes >= required.arrivals_bytes
            && self
                .arrivals_start_bytes
                .is_multiple_of(size_of::<u32>() as u64)
    }
}

impl MatmulWorkspaceCapacity {
    /// Unbounded aligned capacity used internally when probing required workspace sizes.
    pub(crate) const UNBOUNDED: Self = Self {
        partials_bytes: u64::MAX,
        arrivals_bytes: u64::MAX,
        partials_start_bytes: 0,
        arrivals_start_bytes: 0,
    };
}

/// Caller-owned scratch buffers for last-arrival matmul launches.
///
/// Sized up front via
/// [`Matmul::workspace_bytes_for_problem`](crate::Matmul::workspace_bytes_for_problem) so the
/// routine performs zero per-launch GPU allocations.
///
/// # Assumptions
///
/// - Both handles live on the same device client as the matmul operands and do not alias the
///   operands or each other.
#[derive(Debug, Clone)]
pub struct MatmulWorkspace {
    /// Scratch buffer holding partial cube-box sums in the product's accumulation element.
    pub partials: Handle,
    /// `u32` arrival counters, one per output box, which a launch zeroes before it counts in them.
    pub arrivals: Handle,
}

impl MatmulWorkspace {
    /// Allocates an uninitialized [`MatmulWorkspace`] on `client` holding at least `bytes`.
    ///
    /// # Panics
    ///
    /// If `bytes.partials_bytes` or `bytes.arrivals_bytes` exceeds `usize::MAX`.
    pub fn allocate(client: &Client, bytes: MatmulWorkspaceBytes) -> Self {
        let partials_len = usize::try_from(bytes.partials_bytes.max(MIN_WORKSPACE_BYTES))
            .expect("workspace partials bytes fit in usize");
        let arrivals_len = usize::try_from(bytes.arrivals_bytes.max(MIN_WORKSPACE_BYTES))
            .expect("workspace arrivals bytes fit in usize");
        let partials = client.empty(partials_len);
        let arrivals = client.empty(arrivals_len);
        Self { partials, arrivals }
    }

    /// Allocates a [`MatmulWorkspace`] on `client` for `problem` only when `settings` is a
    /// workspace-backed routine that admits `problem` on `hw`.
    ///
    /// # Assumptions
    ///
    /// - `hw` describes `client`'s device.
    ///
    /// # Guarantees
    ///
    /// - Returns `None` in O(1) without allocating GPU memory when `settings` does not use a
    ///   workspace.
    /// - Returns `Some(workspace)` sized for `settings` when `settings` is a last-arrival routine
    ///   that admits `problem` on `hw`, with zeroed `arrivals`.
    pub fn allocate_for_setting(
        client: &Client,
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Option<Self> {
        let last_arrival = settings.last_arrival()?;
        let bytes = HypercubeLastArrivalMatmulRoutine::workspace_bytes(hw, problem, &last_arrival)?;
        Some(Self::allocate(client, bytes))
    }

    /// Capacity facts read by routine preparation.
    pub fn capacity(&self) -> MatmulWorkspaceCapacity {
        let partials_binding = self.partials.clone().binding();
        let arrivals_binding = self.arrivals.clone().binding();
        MatmulWorkspaceCapacity {
            partials_bytes: partials_binding.size_in_used(),
            arrivals_bytes: arrivals_binding.size_in_used(),
            partials_start_bytes: partials_binding.offset_start.unwrap_or(0),
            arrivals_start_bytes: arrivals_binding.offset_start.unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_rounding_requires_permission_and_two_plain_f32_inputs() {
        let f32 = (OperandKind::Float, ElemType::Float(FloatKind::F32));
        let f16 = (OperandKind::Float, ElemType::Float(FloatKind::F16));
        let codes = (OperandKind::Quantized(Default::default()), f32.1);
        let config = MatmulConfig::default();
        assert_eq!(
            MatmulReading::from_config(&config, [f32; 2]),
            MatmulReading::RoundedTf32
        );
        assert_eq!(
            MatmulReading::from_config(&MatmulConfig { allow_tf32: false }, [f32; 2]),
            MatmulReading::AsStored
        );
        for inputs in [[f32, f16], [codes, f32]] {
            assert_eq!(
                MatmulReading::from_config(&config, inputs),
                MatmulReading::AsStored
            );
        }
    }
}
