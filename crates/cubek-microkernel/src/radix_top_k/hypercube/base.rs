use cubecl::tile::Tile;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

use super::microkernel::hypercube_radix_top_k_microkernel;
use super::settings::HypercubeRadixTopKMicrokernelSettings;
use crate::arrival::HypercubeArrivalGate;
use crate::radix_top_k::cube::CubeRadixTopKMicrokernel;
use crate::radix_top_k::{RadixTopKOperand, RadixTopKWorkItem, SelectScan};

const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

/// Hypercube-scope multi-cube radix-histogram top-`k` selection microkernel.
///
/// Splits each row across `part_count` cooperating cubes. Each cube selects its slice's local
/// top-`k` `(value, original_index)` pairs in ascending original-index order into its dedicated
/// partial slot, synchronizes via [`HypercubeArrivalGate`], and the last-arriving cube merges all
/// slices' partial pools into `out` (and `indices` when `ReduceWrites::Both`) before resetting the
/// arrival counter back to zero.
///
/// # Assumptions
///
/// - The executing device satisfies [`runs_on`](Self::runs_on) and its shared-memory budget fits
///   [`shared_memory_bytes`](Self::shared_memory_bytes).
/// - `arrivals[counter]` equals `0` before the first cube of the row arrives, and exactly
///   `part_count >= 1` cubes with distinct `part in 0..part_count` participate per row.
/// - `partials` and `partial_indices` hold at least `part_count * slot_cap` cells for this row,
///   non-aliasing any other row's partial pool or `out`.
///
/// # Guarantees
///
/// - Produces the exact global top-`k` with deterministic lowest-index tie-breaking across all
///   slices, matching [`CubeRadixTopKMicrokernel`].
/// - Leaves `arrivals[counter]` reset to `0` after the last-arriving cube finishes reading every
///   peer slice's partial slots, so repeated launches reuse the same arrival buffer.
/// - All cube barriers execute uniformly even when `k == 0` or a slice is empty.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeRadixTopKMicrokernel {
    #[cube(comptime)]
    cube: CubeRadixTopKMicrokernel,
}

impl HypercubeRadixTopKMicrokernel {
    /// Checks whether `hw` supports both shared-memory `Atomic<u32>` histograms and cross-cube
    /// last-arrival synchronization ([`HypercubeArrivalGate::runs_on`]).
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks shared `u32` atomics, global `u32` atomics,
    /// or `device_memory_scope`.
    pub fn runs_on(hw: &Hardware) -> Result<(), Decline> {
        CubeRadixTopKMicrokernel::runs_on(hw)?;
        HypercubeArrivalGate::runs_on(hw)
    }

    /// Returns the work item this microkernel was resolved for.
    pub const fn item(&self) -> RadixTopKWorkItem {
        self.cube.item()
    }

    /// Returns the resolved power-of-two cube unit count (`<= 256`).
    pub const fn units_count(&self) -> u32 {
        self.cube.units_count()
    }

    /// Returns the prefix-scan strategy chosen for the target hardware.
    pub const fn scan(&self) -> SelectScan {
        self.cube.scan()
    }

    /// Returns the shared-memory rank cap used during the last-arriving merge.
    pub const fn shared_rank_cap_count(&self) -> usize {
        self.cube.shared_rank_cap_count()
    }

    /// Returns the per-cube shared-memory footprint including the arrival broadcast slot, in bytes.
    pub fn shared_memory_bytes(&self) -> usize {
        self.cube.shared_memory_bytes() + ARRIVAL_SLOT_BYTES
    }
}

#[cube]
impl HypercubeRadixTopKMicrokernel {
    /// Executes one slice's local radix top-`k` selection into `(partials, partial_indices)`,
    /// arrives on `arrivals[counter]`, and merges all `part_count` slices on the last-arriving
    /// cube before resetting `arrivals[counter]` to zero.
    #[allow(clippy::too_many_arguments)]
    pub fn top_k<In: Numeric, Out: Numeric, Idx: Numeric>(
        &self,
        input: &Tile,
        out: &mut Tile,
        indices: &ComptimeOption<Tile>,
        partials: &mut Tile,
        partial_indices: &mut Tile,
        arrivals: &[Atomic<u32>],
        counter: usize,
        part: usize,
        part_count: usize,
        part_origin: usize,
        k: u32,
    ) {
        hypercube_radix_top_k_microkernel::<In, Out, Idx>(
            input,
            out,
            indices,
            partials,
            partial_indices,
            arrivals,
            counter,
            part,
            part_count,
            part_origin,
            k,
            comptime!(self.cube.item()),
            comptime!(self.cube.units_count()),
            comptime!(self.cube.scan()),
            comptime!(self.cube.shared_rank_cap_count()),
        );
    }
}

impl Microkernel for HypercubeRadixTopKMicrokernel {
    type WorkItem = RadixTopKWorkItem;
    type Settings = HypercubeRadixTopKMicrokernelSettings;
    type Operand = RadixTopKOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "hypercube radix top-k requires shared/global u32 atomics and device_memory_scope";

    fn admits(item: &RadixTopKWorkItem) -> Result<(), Decline> {
        CubeRadixTopKMicrokernel::admits(item)
    }

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![HypercubeRadixTopKMicrokernelSettings::DEFAULT]
    }

    fn candidates(
        hw: &Hardware,
        item: &RadixTopKWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        Self::best(hw, item, settings).ok().into_iter()
    }

    fn best(
        hw: &Hardware,
        item: &RadixTopKWorkItem,
        settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        let cube = CubeRadixTopKMicrokernel::best(hw, item, &settings.cube)?;
        HypercubeArrivalGate::runs_on(hw)?;
        let required = cube.shared_memory_bytes() + ARRIVAL_SLOT_BYTES;
        let budget = hw.shared_memory_budget();
        if required > budget {
            return Err(Decline::SharedMemoryPastDevice {
                bytes: required,
                most: budget,
            });
        }
        Ok(Self { cube })
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RadixTopKOperand>) {
        vectorization.require(VectorRequirement::Elementwise {
            operand: RadixTopKOperand::Input,
        });
        vectorization.require(VectorRequirement::Elementwise {
            operand: RadixTopKOperand::Out,
        });
    }

    fn estimate(
        &self,
        item: &RadixTopKWorkItem,
        cube_space: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, cube_space, planes, estimate);
    }
}

#[cfg(test)]
mod tests {
    use cubecl::features::AtomicUsage;
    use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::algebra::{NanOrder, TopKOrder};
    use cubek_std::devices;
    use cubek_std::microkernel::Microkernel;

    use super::{HypercubeRadixTopKMicrokernel, HypercubeRadixTopKMicrokernelSettings};
    use crate::radix_top_k::{RadixTopKWorkItem, SelectScan};
    use crate::reduce::ReduceWrites;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn f32_item() -> RadixTopKWorkItem {
        RadixTopKWorkItem {
            input_elem: F32,
            out_elem: F32,
            index_elem: U32,
            writes: ReduceWrites::Both,
            order: TopKOrder::Score,
            nan_order: NanOrder::Highest,
            row_len_count: 16_384,
        }
    }

    #[test]
    fn prepares_on_cube_meeting_devices_and_declines_without_meeting_or_atomics() {
        let item = f32_item();
        let settings = HypercubeRadixTopKMicrokernelSettings::DEFAULT;

        for (name, hw, expected_scan) in [
            (
                "rtx_pro_6000",
                devices::rtx_pro_6000(),
                SelectScan::Planes { width_count: 32 },
            ),
            (
                "h100",
                devices::h100(),
                SelectScan::Planes { width_count: 32 },
            ),
            (
                "cdna_wave64",
                devices::cdna_wave64(),
                SelectScan::Planes { width_count: 64 },
            ),
            ("rdna_range", devices::rdna_range(), SelectScan::Shared),
        ] {
            let mk = HypercubeRadixTopKMicrokernel::best(&hw, &item, &settings)
                .unwrap_or_else(|e| panic!("{name}: expected Ok, got {e:?}"));
            assert_eq!(mk.scan(), expected_scan, "{name}");
            assert!(mk.shared_memory_bytes() <= hw.shared_memory_budget());
        }

        for (name, hw) in [
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("cpu_12", devices::cpu_12()),
            (
                "lacking_every_feature",
                devices::lacking_every_feature(devices::h100()),
            ),
        ] {
            let err = HypercubeRadixTopKMicrokernel::best(&hw, &item, &settings)
                .expect_err(&format!("{name} must decline hypercube radix top-k"));
            assert!(matches!(err, Decline::Unserved { .. }), "{name}: {err:?}");
        }

        // Missing global u32 atomics (even with device_memory_scope and shared u32 atomics).
        let mut no_global = devices::h100();
        devices::features(&mut no_global)
            .types
            .atomic
            .remove(&Type::atomic(U32));
        assert!(matches!(
            HypercubeRadixTopKMicrokernel::best(&no_global, &item, &settings),
            Err(Decline::Unserved { .. })
        ));

        // Missing shared u32 atomics (even with device_memory_scope and global u32 atomics).
        let mut no_shared = devices::h100();
        devices::features(&mut no_shared)
            .types
            .shared_atomic
            .remove(&Type::atomic(U32));
        assert!(matches!(
            HypercubeRadixTopKMicrokernel::best(&no_shared, &item, &settings),
            Err(Decline::Unserved { .. })
        ));

        // Only partial shared u32 atomics.
        let mut partial_shared = devices::h100();
        devices::features(&mut partial_shared)
            .types
            .shared_atomic
            .insert(Type::atomic(U32), AtomicUsage::Add.into());
        assert!(matches!(
            HypercubeRadixTopKMicrokernel::best(&partial_shared, &item, &settings),
            Err(Decline::Unserved { .. })
        ));
    }
}
