use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::Tile;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::algebra::TopKOrder;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

use super::microkernel::cube_radix_top_k_microkernel;
use super::settings::CubeRadixTopKMicrokernelSettings;
use crate::radix_top_k::base::MAX_RADIX_UNITS_COUNT;
use crate::radix_top_k::selector::RadixSelector;
use crate::radix_top_k::{RadixTopKOperand, RadixTopKWorkItem, SelectScan};

const ZERO_UNITS: &str = "cube radix top-k requires at least one unit per cube";
const SHARED_U32_ATOMICS_UNSUPPORTED: &str =
    "radix top-k microkernel requires shared u32 atomic add and load/store";
const REGISTER_COUNT: u32 = 16;

/// Cube-scope 256-bin radix-histogram top-`k` selection microkernel supporting runtime `k`.
///
/// Selects the `k` largest elements of one row per cube using MSB-first 8-bit histogram passes
/// with deterministic lowest-index tie-breaking via chunked prefix-compaction gather. Uses
/// [`SelectScan::Planes`] on devices with a committed plane width dividing `256` and the cube's
/// unit count, and falls back to [`SelectScan::Shared`] (zero subgroup intrinsics) on WebGPU,
/// ranged-wave RDNA, and CPU runtimes.
///
/// # Assumptions
///
/// - The executing device satisfies [`runs_on`](Self::runs_on) and its shared-memory budget fits
///   [`shared_memory_bytes`](Self::shared_memory_bytes).
/// - The cube spawns exactly [`units_count`](Self::units_count) units in uniform control flow.
/// - `indices` is `Some` if and only if `item.writes == ReduceWrites::Both`.
///
/// # Guarantees
///
/// - `k == 0` writes nothing safely while executing all cube barriers uniformly.
/// - `k > row_len` clamps selection to `row_len` and fills remaining output slots up to the
///   output tile's `SLOTS` extent with deterministic sentinels (`-inf` for floats, `MIN` for
///   signed integers, `0` for unsigned integers, and `u32::MAX` for indices).
/// - Ties (including `-0.0` and `+0.0`, and multiple NaNs) break deterministically by lowest
///   source index with zero global atomic contention.
/// - Under [`TopKOrder::Score`], runtime `k` exceeding [`shared_rank_cap_count`](Self::shared_rank_cap_count)
///   falls back to an in-place global-memory sort rather than truncating.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRadixTopKMicrokernel {
    #[cube(comptime)]
    item: RadixTopKWorkItem,
    #[cube(comptime)]
    units_count: u32,
    #[cube(comptime)]
    scan: SelectScan,
    #[cube(comptime)]
    shared_rank_cap_count: usize,
}

impl CubeRadixTopKMicrokernel {
    /// Checks whether `hw` supports the shared-memory `Atomic<u32>` operations required by this
    /// microkernel.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks shared `Atomic<u32>` `Add | LoadStore`.
    pub fn runs_on(hw: &Hardware) -> Result<(), Decline> {
        Self::check_shared_u32_atomics(hw)
    }

    /// Returns the work item this microkernel was resolved for.
    pub const fn item(&self) -> RadixTopKWorkItem {
        self.item
    }

    /// Returns the resolved power-of-two cube unit count (`<= 256`).
    pub const fn units_count(&self) -> u32 {
        self.units_count
    }

    /// Returns the prefix-scan strategy chosen for the target hardware.
    pub const fn scan(&self) -> SelectScan {
        self.scan
    }

    /// Returns the shared-memory rank cap for [`TopKOrder::Score`] before switching to the
    /// in-place global-memory fallback sort.
    pub const fn shared_rank_cap_count(&self) -> usize {
        self.shared_rank_cap_count
    }

    /// Returns the per-cube shared-memory footprint of this resolved microkernel, in bytes.
    pub fn shared_memory_bytes(&self) -> usize {
        shared_memory_bytes_for(
            self.item,
            self.units_count,
            self.scan,
            self.shared_rank_cap_count,
        )
    }
}

impl CubeRadixTopKMicrokernel {
    fn check_shared_u32_atomics(hw: &Hardware) -> Result<(), Decline> {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .shared_atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(Decline::Unserved {
                why: SHARED_U32_ATOMICS_UNSUPPORTED,
            });
        }
        Ok(())
    }

    fn resolve_units_count(hw: &Hardware, requested_units_count: u32) -> u32 {
        let limits = &hw.properties.hardware;
        let cap = requested_units_count
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .clamp(1, MAX_RADIX_UNITS_COUNT);
        1u32 << cap.ilog2()
    }
}

#[cube]
impl CubeRadixTopKMicrokernel {
    /// Selects the top `k` elements from one row window `input` into `out` (and `indices` when
    /// `ReduceWrites::Both`).
    pub fn top_k<In: Numeric, Out: Numeric, Idx: Numeric>(
        &self,
        input: &Tile,
        out: &mut Tile,
        indices: &ComptimeOption<Tile>,
        k: u32,
    ) {
        cube_radix_top_k_microkernel::<In, Out, Idx>(
            input,
            out,
            indices,
            k,
            self.item,
            self.units_count,
            self.scan,
            self.shared_rank_cap_count,
        );
    }
}

impl Microkernel for CubeRadixTopKMicrokernel {
    type WorkItem = RadixTopKWorkItem;
    type Settings = CubeRadixTopKMicrokernelSettings;
    type Operand = RadixTopKOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "cube radix top-k requires shared u32 atomics and sufficient shared memory";

    fn admits(item: &RadixTopKWorkItem) -> Result<(), Decline> {
        item.admits()
    }

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeRadixTopKMicrokernelSettings::DEFAULT]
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
        Self::admits(item)?;
        Self::runs_on(hw)?;
        if settings.units_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_UNITS });
        }
        let units_count = Self::resolve_units_count(hw, settings.units_per_cube_count);
        let scan = SelectScan::choose(hw, units_count);
        let required =
            shared_memory_bytes_for(*item, units_count, scan, settings.shared_rank_cap_count);
        let budget = hw.shared_memory_budget();
        if required > budget {
            return Err(Decline::SharedMemoryPastDevice {
                bytes: required,
                most: budget,
            });
        }
        Ok(Self {
            item: *item,
            units_count,
            scan,
            shared_rank_cap_count: settings.shared_rank_cap_count,
        })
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
        _item: &RadixTopKWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: REGISTER_COUNT,
        });
    }
}

fn shared_memory_bytes_for(
    item: RadixTopKWorkItem,
    units_count: u32,
    scan: SelectScan,
    shared_rank_cap_count: usize,
) -> usize {
    let selector_bytes =
        RadixSelector::new(units_count, scan, item.nan_order).shared_memory_bytes();
    let rank_bytes = match item.order {
        TopKOrder::Index => 0,
        TopKOrder::Score => {
            let cap = shared_rank_cap_count.max(1);
            let entry_bytes = size_of::<u32>() + item.input_elem.size() + size_of::<u32>();
            cap.saturating_mul(entry_bytes)
        }
    };
    selector_bytes.saturating_add(rank_bytes)
}

#[cfg(test)]
mod tests {
    use cubecl::features::AtomicUsage;
    use cubecl::ir::{ElemType, FloatKind, IntKind, Type, UIntKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::algebra::{NanOrder, TopKOrder};
    use cubek_std::devices;
    use cubek_std::microkernel::Microkernel;

    use super::{CubeRadixTopKMicrokernel, CubeRadixTopKMicrokernelSettings};
    use crate::radix_top_k::{RadixTopKWorkItem, SelectScan};
    use crate::reduce::ReduceWrites;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn f32_item(order: TopKOrder) -> RadixTopKWorkItem {
        RadixTopKWorkItem {
            input_elem: F32,
            out_elem: F32,
            index_elem: U32,
            writes: ReduceWrites::Both,
            order,
            nan_order: NanOrder::Highest,
        }
    }

    #[test]
    fn prepares_across_all_seven_synthetic_hardware_profiles_with_expected_scan() {
        let settings = CubeRadixTopKMicrokernelSettings::DEFAULT;
        let item = f32_item(TopKOrder::Score);

        let fixed_plane_profiles = [
            ("rtx_pro_6000", devices::rtx_pro_6000(), 32u32),
            ("h100", devices::h100(), 32u32),
            ("cdna_wave64", devices::cdna_wave64(), 64u32),
            ("m2_pro", devices::m2_pro(), 32u32),
        ];
        for (name, hw, expected_width) in fixed_plane_profiles {
            let mk = CubeRadixTopKMicrokernel::best(&hw, &item, &settings)
                .unwrap_or_else(|e| panic!("{name}: expected Ok, got {e:?}"));
            assert_eq!(mk.units_count(), 256, "{name}");
            assert_eq!(
                mk.scan(),
                SelectScan::Planes {
                    width_count: expected_width
                },
                "{name}"
            );
            assert!(mk.shared_memory_bytes() <= hw.shared_memory_budget());
        }

        let shared_fallback_profiles = [
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups(), 256u32),
            ("rdna_range", devices::rdna_range(), 256u32),
            ("cpu_12", devices::cpu_12(), 8u32),
        ];
        for (name, hw, expected_units) in shared_fallback_profiles {
            let mk = CubeRadixTopKMicrokernel::best(&hw, &item, &settings)
                .unwrap_or_else(|e| panic!("{name}: expected Ok, got {e:?}"));
            assert_eq!(mk.units_count(), expected_units, "{name}");
            assert_eq!(mk.scan(), SelectScan::Shared, "{name}");
            assert!(mk.shared_memory_bytes() <= hw.shared_memory_budget());
        }

        let lacking = devices::lacking_every_feature(devices::h100());
        let err = CubeRadixTopKMicrokernel::best(&lacking, &item, &settings)
            .expect_err("lacking_every_feature must decline without shared u32 atomics");
        assert!(matches!(err, Decline::Unserved { .. }), "{err:?}");
    }

    #[test]
    fn declines_when_shared_u32_atomics_miss_add_or_load_store() {
        let u32_atomic = Type::atomic(U32);
        let item = f32_item(TopKOrder::Score);
        let settings = CubeRadixTopKMicrokernelSettings::DEFAULT;

        for usage in [AtomicUsage::Add, AtomicUsage::LoadStore] {
            let mut hw = devices::lacking_every_feature(devices::h100());
            std::sync::Arc::make_mut(&mut hw.properties)
                .register_shared_atomic_type_usage(u32_atomic, usage);
            let err = CubeRadixTopKMicrokernel::best(&hw, &item, &settings)
                .expect_err("partial shared u32 atomic usage must decline");
            assert!(matches!(err, Decline::Unserved { .. }), "{err:?}");
        }
    }

    #[test]
    fn declines_unsupported_elements_zero_units_and_oversized_rank_cap() {
        let hw = devices::wgpu_no_subgroups();
        let settings = CubeRadixTopKMicrokernelSettings::DEFAULT;

        let f64_item = RadixTopKWorkItem {
            input_elem: ElemType::Float(FloatKind::F64),
            out_elem: ElemType::Float(FloatKind::F64),
            ..f32_item(TopKOrder::Score)
        };
        assert!(CubeRadixTopKMicrokernel::best(&hw, &f64_item, &settings).is_err());

        let i64_item = RadixTopKWorkItem {
            input_elem: ElemType::Int(IntKind::I64),
            out_elem: ElemType::Int(IntKind::I64),
            ..f32_item(TopKOrder::Score)
        };
        assert!(CubeRadixTopKMicrokernel::best(&hw, &i64_item, &settings).is_err());

        let zero_units = CubeRadixTopKMicrokernelSettings {
            units_per_cube_count: 0,
            ..settings
        };
        assert!(
            CubeRadixTopKMicrokernel::best(&hw, &f32_item(TopKOrder::Score), &zero_units).is_err()
        );

        let huge_cap = CubeRadixTopKMicrokernelSettings {
            shared_rank_cap_count: 4096,
            ..settings
        };
        let err = CubeRadixTopKMicrokernel::best(&hw, &f32_item(TopKOrder::Score), &huge_cap)
            .expect_err("oversized shared rank cap must decline SharedMemoryPastDevice");
        assert!(matches!(err, Decline::SharedMemoryPastDevice { .. }));

        // TopKOrder::Index uses O(1) shared memory beyond histogram regardless of rank cap.
        let index_mk = CubeRadixTopKMicrokernel::best(&hw, &f32_item(TopKOrder::Index), &huge_cap)
            .expect("TopKOrder::Index needs no shared rank buffer");
        assert!(index_mk.shared_memory_bytes() <= hw.shared_memory_budget());
    }
}
