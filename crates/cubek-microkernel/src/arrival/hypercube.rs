//! Cross-cube last-arrival barrier ([`HypercubeArrivalGate`]) ordering global partial writes
//! across participating cubes without a second launch.

use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_std::Hardware;

/// Synchronization facade coordinating cubes that publish independent partials and hand the final
/// merge to the last-arriving cube.
///
/// # Assumptions
///
/// - The executing device satisfies [`runs_on`](Self::runs_on).
/// - `arrivals[counter_index]` equals `0` before the first participating cube calls
///   [`arrive`](Self::arrive).
/// - `part_count >= 1`, and every unit of every participating cube reaches [`arrive`](Self::arrive)
///   uniformly after writing its global partial slot.
///
/// # Guarantees
///
/// - When `part_count == 1`, `arrivals` is not read or modified and [`arrive`](Self::arrive)
///   returns `true`.
/// - When `part_count > 1`, [`arrive`](Self::arrive) returns `true` for every unit of exactly one
///   participating cube after acquiring all prior cubes' global storage writes at device scope,
///   and leaves `arrivals[counter_index]` unchanged until [`reset`](Self::reset) is called.
/// - [`reset`](Self::reset) sets `arrivals[counter_index]` back to `0` from unit 0 alone when
///   `part_count > 1`.
#[derive(CubeType, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HypercubeArrivalGate {}

impl HypercubeArrivalGate {
    /// Decline returned when the device cannot exchange storage writes between cubes through a
    /// `u32` atomic counter.
    pub const CUBE_MEETING_UNSUPPORTED: Decline = Decline::DeviceLacks {
        why: "hypercube arrival gate requires device-scope memory visibility and u32 atomic add/load-store",
    };

    /// Creates a gate instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Checks whether `hw` can execute this gate safely.
    ///
    /// # Errors
    ///
    /// Returns [`CUBE_MEETING_UNSUPPORTED`](Self::CUBE_MEETING_UNSUPPORTED) when
    /// [`Hardware::supports_cube_meeting`] is `false`.
    pub fn runs_on(hw: &Hardware) -> Result<(), Decline> {
        match hw.supports_cube_meeting() {
            true => Ok(()),
            false => Err(Self::CUBE_MEETING_UNSUPPORTED),
        }
    }
}

#[cube]
impl HypercubeArrivalGate {
    /// Publishes this cube's prior global writes, increments `arrivals[counter_index]` from unit 0,
    /// broadcasts the prior count through the first element of `scratch`, and returns whether this
    /// cube is the last of `part_count` to arrive.
    ///
    /// Callers must call [`reset`](Self::reset) only after the last-arriving cube finishes reading
    /// every peer's scratch slot.
    pub fn arrive(
        &self,
        arrivals: &[Atomic<u32>],
        counter_index: usize,
        part_count: usize,
        scratch: &mut Shared<[u32]>,
    ) -> bool {
        hypercube_arrive(arrivals, counter_index, part_count, scratch)
    }

    /// Resets `arrivals[counter_index]` to zero from unit 0 when `part_count > 1`.
    pub fn reset(&self, arrivals: &[Atomic<u32>], counter_index: usize, part_count: usize) {
        hypercube_reset(arrivals, counter_index, part_count);
    }
}

/// Fast-paths `part_count == 1` without touching `arrivals`; otherwise counts this cube in at
/// device scope and returns whether it was the last of `part_count`.
#[cube]
fn hypercube_arrive(
    arrivals: &[Atomic<u32>],
    counter_index: usize,
    part_count: usize,
    scratch: &mut Shared<[u32]>,
) -> bool {
    if part_count == 1usize {
        true
    } else {
        arrive_multi_cube(arrivals, counter_index, part_count, scratch)
    }
}

/// Releases the cube's prior global writes at device scope, atomically increments the shared
/// counter once per cube, and acquires prior cubes' global writes on the last-arriving cube.
#[cube]
fn arrive_multi_cube(
    arrivals: &[Atomic<u32>],
    counter_index: usize,
    part_count: usize,
    scratch: &mut Shared<[u32]>,
) -> bool {
    // Device-scope storage sync serves as both the cube barrier (ensuring every unit's partial
    // write is complete before unit 0 announces) and the device-scope release, and compiles on
    // Metal as well as CUDA/ROCm/CPU (unlike `fence`, which Metal and WebGPU reject).
    sync_storage();
    record_arrival(arrivals, counter_index, scratch);
    sync_cube();
    let is_last = scratch[0] as usize + 1 == part_count;
    acquire_when_last(is_last);
    is_last
}

/// Increments `arrivals[counter_index]` on unit 0 and stores the previous count in `scratch[0]`.
#[cube]
fn record_arrival(arrivals: &[Atomic<u32>], counter_index: usize, scratch: &mut Shared<[u32]>) {
    if UNIT_POS == 0 {
        scratch[0] = arrivals[counter_index].fetch_add(1u32);
    }
}

/// Acquires all prior cubes' global storage writes when `is_last` holds uniformly across the cube.
#[cube]
fn acquire_when_last(is_last: bool) {
    if is_last {
        sync_storage();
    }
}

/// Resets `arrivals[counter_index]` to zero on unit 0 when more than one cube participated.
#[cube]
fn hypercube_reset(arrivals: &[Atomic<u32>], counter_index: usize, part_count: usize) {
    if part_count > 1usize && UNIT_POS == 0 {
        arrivals[counter_index].store(0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::HypercubeArrivalGate;
    use cubecl::features::AtomicUsage;
    use cubecl::ir::{ElemType, Type, UIntKind};
    use cubek_std::devices;

    #[test]
    fn runs_on_devices_with_device_memory_scope_and_u32_atomics() {
        assert_eq!(HypercubeArrivalGate::runs_on(&devices::h100()), Ok(()));
        assert_eq!(
            HypercubeArrivalGate::runs_on(&devices::strix_halo()),
            Ok(())
        );
        assert_eq!(HypercubeArrivalGate::runs_on(&devices::m2_pro()), Ok(()));
    }

    #[test]
    fn declines_without_device_memory_scope() {
        assert_eq!(
            HypercubeArrivalGate::runs_on(&devices::wgpu_no_subgroups()),
            Err(HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED)
        );
        assert_eq!(
            HypercubeArrivalGate::runs_on(&devices::lacking_every_feature(devices::h100())),
            Err(HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED)
        );
    }

    #[test]
    fn declines_without_required_u32_atomic_ops() {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        for usage in [AtomicUsage::Add, AtomicUsage::LoadStore] {
            let mut hw = devices::lacking_every_feature(devices::h100());
            devices::features(&mut hw).device_memory_scope = true;
            std::sync::Arc::make_mut(&mut hw.properties)
                .register_atomic_type_usage(u32_atomic, usage);
            assert_eq!(
                HypercubeArrivalGate::runs_on(&hw),
                Err(HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED)
            );
        }
    }
}
