//! Caller-owned scratch workspace and lossy reading descriptors for dense matmul launches.

use crate::definition::MatmulElems;
use crate::kernels::{
    HypercubeLastArrivalMatmulRoutineSettings, HypercubeShuffleLastArrivalMatmulRoutineSettings,
    MatmulRoutineProblem, MatmulRoutineSettings, OperandKind,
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

    /// This reading, or [`RoundedTf32`](Self::RoundedTf32) where both input registers of `dtypes`
    /// are tf32.
    pub fn or_asked_by(self, dtypes: &MatmulElems) -> Self {
        let tf32 = ElemType::Float(FloatKind::TF32);
        match [dtypes.lhs_register, dtypes.rhs_register] == [tf32; 2] {
            true => Self::RoundedTf32,
            false => self,
        }
    }

    pub fn is_as_stored(&self) -> bool {
        *self == Self::AsStored
    }

    /// Converts to the microkernel reading flag, suppressing TF32 rounding when a launch uses an
    /// index table (where packed word bindings cannot be indexed along a line).
    pub fn for_microkernel(self, is_indexed: bool) -> cubek_microkernel::matmul::MatmulReading {
        match (self, is_indexed) {
            (Self::RoundedTf32, false) => cubek_microkernel::matmul::MatmulReading::Rounded,
            _ => cubek_microkernel::matmul::MatmulReading::AsStored,
        }
    }
}

/// Required scratch buffer byte sizes for a workspace-backed matmul launch
/// (such as [`HypercubeLastArrivalMatmulRoutineSettings`](crate::kernels::HypercubeLastArrivalMatmulRoutineSettings)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MatmulWorkspaceBytes {
    /// Minimum bytes required in [`MatmulWorkspace::partials`].
    pub partials_bytes: u64,
    /// Minimum bytes required in [`MatmulWorkspace::arrivals`].
    pub arrivals_bytes: u64,
}

impl MatmulWorkspaceBytes {
    /// Component-wise upper bound over `self` and `other`.
    pub const fn max(self, other: Self) -> Self {
        Self {
            partials_bytes: if self.partials_bytes >= other.partials_bytes {
                self.partials_bytes
            } else {
                other.partials_bytes
            },
            arrivals_bytes: if self.arrivals_bytes >= other.arrivals_bytes {
                self.arrivals_bytes
            } else {
                other.arrivals_bytes
            },
        }
    }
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
/// - `arrivals` starts holding `0u32` across the launch's arrival counter count.
/// - A workspace created by [`MatmulWorkspace::allocate`] may share a stream-retained `arrivals`
///   buffer and is bound to its allocation submission stream: launches using it must execute on
///   that stream and must not run concurrently on another stream.
#[derive(Debug, Clone)]
pub struct MatmulWorkspace {
    /// Scratch buffer holding partial cube-box sums in the product's accumulation element.
    pub partials: Handle,
    /// `u32` arrival counters, one per output box, starting at zero and reset to zero by each
    /// last-arrival launch.
    pub arrivals: Handle,
}

impl MatmulWorkspace {
    /// Allocates a [`MatmulWorkspace`] on `client` holding at least `bytes`, with `arrivals`
    /// initialized to `0u32`.
    ///
    /// # Assumptions
    ///
    /// - The returned workspace is bound to the submission stream on which it was allocated and
    ///   must not be launched concurrently on another stream, because `arrivals` may share a
    ///   stream-retained buffer.
    ///
    /// # Guarantees
    ///
    /// - `partials` holds at least `bytes.partials_bytes.max(4)` bytes.
    /// - `arrivals` is 4-byte aligned, holds at least `bytes.arrivals_bytes.max(4)` bytes, and
    ///   starts holding `0u32` across every counter it covers.
    /// - Reuses the stream's retained arrival counters
    ///   ([`cubek_std::launch::ArrivalCounters::kept`]) when available without launching a zeroing
    ///   kernel, and falls back to a device-zeroed local buffer on a cache miss during capture.
    ///
    /// # Panics
    ///
    /// If `bytes.partials_bytes` or `bytes.arrivals_bytes` (rounded up to a 4-byte `u32` counter
    /// word) exceeds `usize::MAX`.
    pub fn allocate(client: &Client, bytes: MatmulWorkspaceBytes) -> Self {
        let partials_len = usize::try_from(bytes.partials_bytes.max(MIN_WORKSPACE_BYTES))
            .expect("workspace partials bytes fit in usize");
        let arrivals_bytes = bytes.arrivals_bytes.max(MIN_WORKSPACE_BYTES);
        let counter_count = usize::try_from(arrivals_bytes.div_ceil(size_of::<u32>() as u64))
            .expect("workspace arrival counter count fits in usize");
        let arrivals_len = counter_count
            .checked_mul(size_of::<u32>())
            .expect("workspace arrivals bytes fit in usize");
        let partials = client.empty(partials_len);
        let arrivals =
            cubek_std::launch::ArrivalCounters::kept(client, partials.stream, counter_count)
                .unwrap_or_else(|| zeroed_local_arrivals(client, counter_count, arrivals_len));
        Self { partials, arrivals }
    }

    /// Required workspace bytes for `settings` on `hw` for `problem`, or `None` when `settings`
    /// does not use a workspace or declines `problem`.
    pub(crate) fn bytes_for_setting(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Option<MatmulWorkspaceBytes> {
        match settings {
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                HypercubeLastArrivalMatmulRoutineSettings::workspace_bytes(hw, problem, &s)
            }
            MatmulRoutineSettings::HypercubeShuffleLastArrival(s) => {
                HypercubeShuffleLastArrivalMatmulRoutineSettings::workspace_bytes(hw, problem, &s)
            }
            _ => None,
        }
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
        let bytes = Self::bytes_for_setting(hw, problem, settings)?;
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

/// Allocates and device-zeroes a launch-local arrival-counter buffer when the retained cache
/// misses inside a capture window.
fn zeroed_local_arrivals(client: &Client, counter_count: usize, arrivals_len: usize) -> Handle {
    let local = client.empty(arrivals_len);
    let _ = cubek_std::tensor::ArrivalCounters::new(local.clone(), counter_count)
        .into_zeroed_arg(client);
    local
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::CubeElement;

    #[test]
    fn allocate_zeroes_arrivals_and_reuses_kept_buffer() {
        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let first_bytes = MatmulWorkspaceBytes {
                partials_bytes: 37,
                arrivals_bytes: 13,
            };
            let first = MatmulWorkspace::allocate(&client, first_bytes);
            assert!(first.capacity().fits(first_bytes));

            let bytes = client
                .read_one(first.arrivals.clone())
                .expect("arrival counters read back");
            assert_eq!(u32::from_bytes(&bytes)[..4], [0u32; 4]);

            let smaller = MatmulWorkspace::allocate(
                &client,
                MatmulWorkspaceBytes {
                    partials_bytes: 16,
                    arrivals_bytes: 8,
                },
            );
            assert_eq!(
                smaller.arrivals.binding().memory.id(),
                first.arrivals.binding().memory.id()
            );
        })
        .join()
        .expect("workspace allocation check should finish");
    }

    #[test]
    fn allocate_falls_back_to_device_zeroed_arrivals_on_cold_capture_miss() {
        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let bytes = MatmulWorkspaceBytes {
                partials_bytes: 32,
                arrivals_bytes: 20,
            };
            let Ok((graph, workspace)) =
                client.capture(|| MatmulWorkspace::allocate(&client, bytes))
            else {
                return;
            };
            assert!(workspace.capacity().fits(bytes));
            unsafe { graph.replay() }.expect("captured fallback replays");
            let read = client
                .read_one(workspace.arrivals)
                .expect("fallback arrival counters read back");
            assert_eq!(u32::from_bytes(&read)[..5], [0u32; 5]);
        })
        .join()
        .expect("cold capture fallback check should finish");
    }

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
