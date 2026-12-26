use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::operand::FftLayout;

use super::microkernel::cube_fft_microkernel;
use super::{CubeFftMicrokernelSettings, CubeFftWorkItem};
use crate::fft::{FftCubeStage, FftKind, FftOperand};

const NON_FLOAT_ELEMENT: &str = "cube FFT microkernel requires a floating-point element";
const INVALID_FFT_LEN: &str = "cube FFT microkernel requires a power-of-two length at least 2";
const INVALID_FOUR_STEP_KIND: &str = "four-step cube FFT stages require FftKind::Complex";
const INVALID_RADIX2_LAYOUT: &str = "four-step radix-2 stage operates on planar scratch buffers";
const REGISTER_COUNT: u32 = 12;

/// Cube-scope portable shared-memory radix-2 FFT microkernel.
///
/// Uses exclusively per-cube shared memory (`2 * fft_len * elem.size()` bytes) and `sync_cube()`
/// barriers with zero subgroup intrinsics, so it runs across every device including adapters
/// without subgroup support and CPU runtimes.
///
/// # Assumptions
///
/// - `fft_len_count` is a power of two at least `2` whose shared-memory footprint fits within the
///   active device's shared-memory budget.
/// - `axis_dim < rank` for all bound input and output tensors.
/// - Input and output buffers matching [`has_separate_input0`](Self::has_separate_input0),
///   [`has_separate_input1`](Self::has_separate_input1), and [`has_output1`](Self::has_output1)
///   are present and carry floating-point type `F`.
///
/// # Guarantees
///
/// - Never shifts buffer base offsets by 4 bytes for interleaved views; imaginary components are
///   indexed strictly in scalar arithmetic (`base + idx * stride + 1`).
/// - Preserves uniform cube-wide control flow around every `sync_cube()` barrier.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeFftMicrokernel {
    #[cube(comptime)]
    kind: FftKind,
    #[cube(comptime)]
    stage: FftCubeStage,
    #[cube(comptime)]
    layout: FftLayout,
    #[cube(comptime)]
    inverse: bool,
    #[cube(comptime)]
    fft_len_count: usize,
    #[cube(comptime)]
    threads_per_cube_count: usize,
    #[cube(comptime)]
    axis_dim: usize,
}

impl CubeFftMicrokernel {
    /// Largest power-of-two transform length whose dual `(real, imag)` shared buffers fit within
    /// `hw`'s shared-memory budget for scalar `elem`.
    pub fn max_shared_fft_len(hw: &Hardware, elem: ElemType) -> usize {
        let elem_bytes = elem.size().max(1);
        let max_elems = hw.shared_memory_budget() / (2 * elem_bytes);
        floor_power_of_two(max_elems)
    }

    /// Bytes of per-cube shared memory required for a transform of length `fft_len_count` in
    /// `elem`.
    pub fn shared_memory_bytes_for(fft_len_count: usize, elem: ElemType) -> usize {
        fft_len_count.saturating_mul(2 * elem.size())
    }

    /// Number of units spawned per cube (`(fft_len / 2).clamp(1, max_units)`).
    pub const fn threads_per_cube_count(&self) -> usize {
        self.threads_per_cube_count
    }

    /// Power-of-two radix-2 transform length staged in shared memory.
    pub const fn fft_len_count(&self) -> usize {
        self.fft_len_count
    }

    /// Mathematical transform family executed by this microkernel.
    pub const fn kind(&self) -> FftKind {
        self.kind
    }

    /// Cube-scope FFT stage executed by this microkernel.
    pub const fn stage(&self) -> FftCubeStage {
        self.stage
    }

    /// Complex operand memory layout handled by this microkernel.
    pub const fn layout(&self) -> FftLayout {
        self.layout
    }

    /// Whether this stage uses the inverse twiddle sign (`+2pi`).
    pub const fn is_inverse(&self) -> bool {
        self.inverse
    }

    /// Zero-based tensor axis index along which the transform runs.
    pub const fn axis_dim(&self) -> usize {
        self.axis_dim
    }

    /// Whether this stage reads from a separate read-only input slot 0 (`false` for in-place
    /// [`FftCubeStage::FourStepRadix2`]).
    pub const fn has_separate_input0(&self) -> bool {
        !matches!(self.stage, FftCubeStage::FourStepRadix2)
    }

    /// Whether this stage reads a second separate planar imaginary input in slot 1.
    pub const fn has_separate_input1(&self) -> bool {
        matches!(
            (self.stage, self.kind, self.layout),
            (
                FftCubeStage::Direct,
                FftKind::Complex | FftKind::RealInverse,
                FftLayout::Planar,
            ) | (
                FftCubeStage::FourStepRadix1,
                FftKind::Complex,
                FftLayout::Planar,
            )
        )
    }

    /// Whether this stage writes a second planar imaginary output in output slot 1.
    pub const fn has_output1(&self) -> bool {
        matches!(
            (self.stage, self.kind, self.layout),
            (
                FftCubeStage::Direct,
                FftKind::Complex | FftKind::RealForward,
                FftLayout::Planar,
            ) | (
                FftCubeStage::FourStepRadix1 | FftCubeStage::FourStepRadix2,
                _,
                _
            )
        )
    }
}

#[cube]
impl CubeFftMicrokernel {
    /// Runs this cube-scope radix-2 FFT stage across every work item assigned to this cube in
    /// `partitioning`.
    #[allow(clippy::too_many_arguments)]
    pub fn fft<F: Float>(
        &self,
        partitioning: &Partitioning,
        in0: &ComptimeOption<&Tensor<F>>,
        in1: &ComptimeOption<&Tensor<F>>,
        out0: &mut Tensor<F>,
        out1: ComptimeOption<&mut Tensor<F>>,
        total_work: u32,
        runtime_param: u32,
        scale: f32,
        #[comptime] work_dim: Dimension,
        #[comptime] items_per_cube: usize,
        #[comptime] rank: usize,
    ) {
        cube_fft_microkernel::<F>(
            partitioning,
            in0,
            in1,
            out0,
            out1,
            total_work,
            runtime_param,
            scale,
            self.kind,
            self.stage,
            self.layout,
            self.inverse,
            self.fft_len_count,
            self.threads_per_cube_count,
            work_dim,
            items_per_cube,
            self.axis_dim,
            rank,
        );
    }
}

impl Microkernel for CubeFftMicrokernel {
    type WorkItem = CubeFftWorkItem;
    type Settings = CubeFftMicrokernelSettings;
    type Operand = FftOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "cube FFT transform length exceeds device shared-memory budget";

    fn admits(item: &CubeFftWorkItem) -> Result<(), Decline> {
        if !item.element.is_float() {
            return Err(Decline::Unserved {
                why: NON_FLOAT_ELEMENT,
            });
        }
        if item.fft_len_count < 2 || !item.fft_len_count.is_power_of_two() {
            return Err(Decline::Unserved {
                why: INVALID_FFT_LEN,
            });
        }
        if matches!(
            item.stage,
            FftCubeStage::FourStepRadix1 | FftCubeStage::FourStepRadix2
        ) && item.kind != FftKind::Complex
        {
            return Err(Decline::Unserved {
                why: INVALID_FOUR_STEP_KIND,
            });
        }
        if item.stage == FftCubeStage::FourStepRadix2 && item.layout != FftLayout::Planar {
            return Err(Decline::Unserved {
                why: INVALID_RADIX2_LAYOUT,
            });
        }
        Ok(())
    }

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeFftMicrokernelSettings::default()]
    }

    fn candidates(
        hw: &Hardware,
        item: &CubeFftWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let valid = Self::admits(item).is_ok()
            && Self::shared_memory_bytes_for(item.fft_len_count, item.element)
                <= hw.shared_memory_budget();
        valid.then(|| build_cube_fft(hw, item)).into_iter()
    }

    fn best(
        hw: &Hardware,
        item: &CubeFftWorkItem,
        _settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        Self::admits(item)?;
        let required = Self::shared_memory_bytes_for(item.fft_len_count, item.element);
        let budget = hw.shared_memory_budget();
        if required > budget {
            return Err(Decline::SharedMemoryPastDevice {
                bytes: required,
                most: budget,
            });
        }
        Ok(build_cube_fft(hw, item))
    }

    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<FftOperand>) {}

    fn estimate(
        &self,
        _item: &CubeFftWorkItem,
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

fn floor_power_of_two(n: usize) -> usize {
    match n == 0 {
        true => 0,
        false => 1usize << (usize::BITS - 1 - n.leading_zeros()),
    }
}

fn build_cube_fft(hw: &Hardware, item: &CubeFftWorkItem) -> CubeFftMicrokernel {
    let limits = &hw.properties.hardware;
    let max_units = limits.max_units_per_cube.min(limits.max_cube_dim.0).max(1) as usize;
    let threads_per_cube_count = (item.fft_len_count / 2).clamp(1, max_units);
    CubeFftMicrokernel {
        kind: item.kind,
        stage: item.stage,
        layout: item.layout,
        inverse: item.inverse,
        fft_len_count: item.fft_len_count,
        threads_per_cube_count,
        axis_dim: item.axis_dim,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, IntKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;
    use cubek_std::microkernel::Microkernel;
    use cubek_std::operand::FftLayout;

    use super::{
        CubeFftMicrokernel, CubeFftMicrokernelSettings, CubeFftWorkItem, floor_power_of_two,
    };
    use crate::fft::{FftCubeStage, FftKind};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn floor_power_of_two_rounds_down_and_handles_zero() {
        assert_eq!(floor_power_of_two(0), 0);
        assert_eq!(floor_power_of_two(1), 1);
        assert_eq!(floor_power_of_two(2), 2);
        assert_eq!(floor_power_of_two(3), 2);
        assert_eq!(floor_power_of_two(6144), 4096);
        assert_eq!(floor_power_of_two(8192), 8192);
        assert_eq!(floor_power_of_two(12672), 8192);
    }

    fn direct_item(fft_len_count: usize) -> CubeFftWorkItem {
        CubeFftWorkItem {
            kind: FftKind::Complex,
            stage: FftCubeStage::Direct,
            layout: FftLayout::Planar,
            inverse: false,
            fft_len_count,
            axis_dim: 0,
            element: F32,
        }
    }

    #[test]
    fn cube_fft_runs_across_all_target_device_profiles() {
        let profiles = [
            (
                "lacking_every_feature",
                devices::lacking_every_feature(devices::h100()),
            ),
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("rdna_range", devices::rdna_range()),
            ("cdna_wave64", devices::cdna_wave64()),
            ("rtx_pro_6000", devices::rtx_pro_6000()),
            ("cpu_12", devices::cpu_12()),
        ];
        let settings = CubeFftMicrokernelSettings::default();
        for (name, hw) in profiles {
            let max_len = CubeFftMicrokernel::max_shared_fft_len(&hw, F32);
            assert!(
                max_len >= 2048,
                "{name}: expected max_len >= 2048, got {max_len}"
            );
            let mk = CubeFftMicrokernel::best(&hw, &direct_item(max_len), &settings)
                .unwrap_or_else(|e| panic!("{name}: expected max_len={max_len} to prepare: {e:?}"));
            assert!(
                CubeFftMicrokernel::shared_memory_bytes_for(mk.fft_len_count(), F32)
                    <= hw.shared_memory_budget()
            );
            assert!(
                mk.threads_per_cube_count() <= hw.properties.hardware.max_units_per_cube as usize
            );
        }
    }

    #[test]
    fn cube_fft_declines_shared_memory_past_device_budget() {
        let hw = devices::wgpu_no_subgroups();
        let max_len = CubeFftMicrokernel::max_shared_fft_len(&hw, F32);
        let too_big = max_len * 2;
        let err = CubeFftMicrokernel::best(
            &hw,
            &direct_item(too_big),
            &CubeFftMicrokernelSettings::default(),
        )
        .expect_err("transform exceeding shared memory budget must decline");
        assert!(
            matches!(
                err,
                Decline::SharedMemoryPastDevice { bytes, most }
                    if bytes == too_big * 2 * F32.size() && most == hw.shared_memory_budget()
            ),
            "unexpected decline: {err:?}"
        );
    }

    #[test]
    fn cube_fft_declines_invalid_items() {
        let hw = devices::rtx_pro_6000();
        let settings = CubeFftMicrokernelSettings::default();

        let non_float = CubeFftWorkItem {
            element: ElemType::Int(IntKind::I32),
            ..direct_item(16)
        };
        assert!(CubeFftMicrokernel::best(&hw, &non_float, &settings).is_err());

        for bad_len in [0, 1, 3, 6] {
            assert!(CubeFftMicrokernel::best(&hw, &direct_item(bad_len), &settings).is_err());
        }

        let bad_four_step_kind = CubeFftWorkItem {
            kind: FftKind::RealForward,
            stage: FftCubeStage::FourStepRadix1,
            ..direct_item(16)
        };
        assert!(CubeFftMicrokernel::best(&hw, &bad_four_step_kind, &settings).is_err());

        let bad_radix2_layout = CubeFftWorkItem {
            stage: FftCubeStage::FourStepRadix2,
            layout: FftLayout::Interleaved,
            ..direct_item(16)
        };
        assert!(CubeFftMicrokernel::best(&hw, &bad_radix2_layout, &settings).is_err());
    }
}
