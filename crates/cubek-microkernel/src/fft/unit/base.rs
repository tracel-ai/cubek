use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::operand::FftLayout;

use super::microkernel::unit_fft_microkernel;
use super::{UnitFftMicrokernelSettings, UnitFftWorkItem};
use crate::fft::{FftOperand, FftUnitStage};

const NON_FLOAT_ELEMENT: &str = "unit FFT microkernel requires a floating-point element";
const REAL_PACK_UNPACK_PLANAR: &str = "real pack and unpack stages operate on planar buffers";
const REGISTER_COUNT: u32 = 10;

/// Unit-scope elementwise FFT microkernel for four-step transpose and packed-real pack, post,
/// pre, and unpack stages.
///
/// Requires zero optional device features and zero shared memory, so it runs across every device.
///
/// # Assumptions
///
/// - `axis_dim < rank` for all bound input and output tensors.
/// - Input and output buffers matching [`has_input1`](Self::has_input1) and
///   [`has_output1`](Self::has_output1) are present and carry floating-point type `F`.
///
/// # Guarantees
///
/// - Never references `ABSOLUTE_POS`; coordinates derive solely from `unit.origin(work_dim)`.
/// - Never shifts buffer base offsets by 4 bytes for interleaved views.
/// - Issues no barriers and performs bounds-checked axis reads and writes.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitFftMicrokernel {
    #[cube(comptime)]
    stage: FftUnitStage,
    #[cube(comptime)]
    layout: FftLayout,
    #[cube(comptime)]
    axis_dim: usize,
}

impl UnitFftMicrokernel {
    /// Unit-scope FFT stage executed by this microkernel.
    pub const fn stage(&self) -> FftUnitStage {
        self.stage
    }

    /// Complex operand memory layout handled by this microkernel.
    pub const fn layout(&self) -> FftLayout {
        self.layout
    }

    /// Zero-based tensor axis index along which the transform runs.
    pub const fn axis_dim(&self) -> usize {
        self.axis_dim
    }

    /// Whether this stage reads a second planar imaginary input in input slot 1.
    pub const fn has_input1(&self) -> bool {
        matches!(
            (self.stage, self.layout),
            (
                FftUnitStage::FourStepTranspose | FftUnitStage::RealPost | FftUnitStage::RealUnpack,
                _,
            ) | (FftUnitStage::RealPre, FftLayout::Planar)
        )
    }

    /// Whether this stage writes a second planar imaginary output in output slot 1.
    pub const fn has_output1(&self) -> bool {
        matches!(
            (self.stage, self.layout),
            (FftUnitStage::RealPack | FftUnitStage::RealPre, _)
                | (
                    FftUnitStage::FourStepTranspose | FftUnitStage::RealPost,
                    FftLayout::Planar,
                )
        )
    }
}

#[cube]
impl UnitFftMicrokernel {
    /// Runs this unit-scope FFT stage across every unit coordinate in `partitioning`.
    #[allow(clippy::too_many_arguments)]
    pub fn fft<F: Float>(
        &self,
        partitioning: &Partitioning,
        in0: &Tensor<F>,
        in1: &ComptimeOption<&Tensor<F>>,
        out0: &mut Tensor<F>,
        out1: ComptimeOption<&mut Tensor<F>>,
        total: u32,
        param0: u32,
        param1: u32,
        scale: f32,
        #[comptime] work_dim: Dimension,
        #[comptime] items_per_unit: usize,
        #[comptime] rank: usize,
    ) {
        unit_fft_microkernel::<F>(
            partitioning,
            in0,
            in1,
            out0,
            out1,
            total,
            param0,
            param1,
            scale,
            self.stage,
            self.layout,
            work_dim,
            items_per_unit,
            self.axis_dim,
            rank,
        );
    }
}

impl Microkernel for UnitFftMicrokernel {
    type WorkItem = UnitFftWorkItem;
    type Settings = UnitFftMicrokernelSettings;
    type Operand = FftOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "unit FFT runs on every device";

    fn admits(item: &UnitFftWorkItem) -> Result<(), Decline> {
        if !item.element.is_float() {
            return Err(Decline::Unserved {
                why: NON_FLOAT_ELEMENT,
            });
        }
        if matches!(
            item.stage,
            FftUnitStage::RealPack | FftUnitStage::RealUnpack
        ) && item.layout != FftLayout::Planar
        {
            return Err(Decline::Unserved {
                why: REAL_PACK_UNPACK_PLANAR,
            });
        }
        Ok(())
    }

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitFftMicrokernelSettings::default()]
    }

    fn candidates(
        _hw: &Hardware,
        item: &UnitFftWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        Self::admits(item)
            .is_ok()
            .then_some(Self {
                stage: item.stage,
                layout: item.layout,
                axis_dim: item.axis_dim,
            })
            .into_iter()
    }

    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<FftOperand>) {}

    fn estimate(
        &self,
        _item: &UnitFftWorkItem,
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

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, IntKind};
    use cubek_std::devices;
    use cubek_std::microkernel::Microkernel;
    use cubek_std::operand::FftLayout;

    use super::{UnitFftMicrokernel, UnitFftMicrokernelSettings, UnitFftWorkItem};
    use crate::fft::FftUnitStage;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn unit_fft_runs_across_all_target_device_profiles_and_stages() {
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
        let cases = [
            (
                FftUnitStage::FourStepTranspose,
                FftLayout::Planar,
                true,
                true,
            ),
            (
                FftUnitStage::FourStepTranspose,
                FftLayout::Interleaved,
                true,
                false,
            ),
            (FftUnitStage::RealPack, FftLayout::Planar, false, true),
            (FftUnitStage::RealPost, FftLayout::Planar, true, true),
            (FftUnitStage::RealPost, FftLayout::Interleaved, true, false),
            (FftUnitStage::RealPre, FftLayout::Planar, true, true),
            (FftUnitStage::RealPre, FftLayout::Interleaved, false, true),
            (FftUnitStage::RealUnpack, FftLayout::Planar, true, false),
        ];
        let settings = UnitFftMicrokernelSettings::default();
        for (name, hw) in profiles {
            for (stage, layout, expect_in1, expect_out1) in cases {
                let item = UnitFftWorkItem {
                    stage,
                    layout,
                    axis_dim: 1,
                    element: F32,
                };
                let mk = UnitFftMicrokernel::best(&hw, &item, &settings)
                    .unwrap_or_else(|e| panic!("{name}/{stage:?}/{layout:?} failed: {e:?}"));
                assert_eq!(mk.has_input1(), expect_in1);
                assert_eq!(mk.has_output1(), expect_out1);
            }
        }
    }

    #[test]
    fn unit_fft_declines_non_float_and_interleaved_pack_unpack() {
        let hw = devices::rtx_pro_6000();
        let settings = UnitFftMicrokernelSettings::default();
        let non_float = UnitFftWorkItem {
            stage: FftUnitStage::FourStepTranspose,
            layout: FftLayout::Planar,
            axis_dim: 0,
            element: ElemType::Int(IntKind::I32),
        };
        assert!(UnitFftMicrokernel::best(&hw, &non_float, &settings).is_err());

        for stage in [FftUnitStage::RealPack, FftUnitStage::RealUnpack] {
            let item = UnitFftWorkItem {
                stage,
                layout: FftLayout::Interleaved,
                axis_dim: 0,
                element: F32,
            };
            assert!(UnitFftMicrokernel::best(&hw, &item, &settings).is_err());
        }
    }
}
