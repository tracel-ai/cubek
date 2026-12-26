use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Partitioning, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::operand::PrngDistribution;

use super::microkernel::{
    unit_dequantize_native_microkernel, unit_dequantize_packed_microkernel,
    unit_generate_microkernel, unit_quantize_native_microkernel, unit_quantize_packed_microkernel,
};
use super::{UnitMapMicrokernelSettings, UnitMapMode, UnitMapWorkItem};
use crate::map::{MapGenerator, QuantCodecKind, TranscendentalForm};

/// Lower bound on live registers per component (four generator states plus the written line).
const DRAW_REGISTER_COUNT: u32 = 5;

/// Unit-scope pointwise map microkernel for coordinate-seeded pseudorandom draws and symmetric
/// quantization codecs.
///
/// Requires no subgroup features and no shared memory, so it runs on every device including
/// devices lacking all optional hardware features.
///
/// # Assumptions
///
/// - When running [`map_generate`](Self::map_generate), `out` is this unit's disjoint window of
///   the output along `dim` and `E` matches the element `out` is bound in.
///
/// # Guarantees
///
/// - Never references `ABSOLUTE_POS`; streams are seeded solely from `unit.origin(dim)` and the
///   four runtime `u32` seeds.
/// - Issues no barriers and writes no cell past `out`'s bounds.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitMapMicrokernel {
    #[cube(comptime)]
    mode: UnitMapMode,
    #[cube(comptime)]
    form: TranscendentalForm,
}

impl UnitMapMicrokernel {
    /// Constructs a unit map microkernel directly for `mode` and `form`.
    pub const fn new(mode: UnitMapMode, form: TranscendentalForm) -> Self {
        Self { mode, form }
    }

    /// Returns the mode executed by this microkernel.
    pub const fn mode(&self) -> UnitMapMode {
        self.mode
    }

    /// Returns the transcendental evaluation form selected for Box-Muller draws.
    pub const fn transcendental_form(&self) -> TranscendentalForm {
        self.form
    }

    /// Returns the number of output vector lines written per draw iteration.
    pub const fn lines_per_draw_count(&self) -> usize {
        self.mode.lines_per_draw_count()
    }
}

#[cube]
impl UnitMapMicrokernel {
    /// Generates pseudorandom values into `out` across `unit`'s contiguous run along `dim`.
    ///
    /// # Assumptions
    ///
    /// - `self.mode` is [`UnitMapMode::Generate`].
    /// - `E` matches the element type `out` is bound in.
    #[allow(clippy::too_many_arguments)]
    pub fn map_generate<E: Numeric>(
        &self,
        unit: &Region,
        out: &mut Tile,
        #[comptime] dim: Dimension,
        param0: f32,
        param1: f32,
        seed0: u32,
        seed1: u32,
        seed2: u32,
        seed3: u32,
    ) {
        let generator = comptime!(match self.mode {
            UnitMapMode::Generate(distribution) => {
                MapGenerator::from_distribution(distribution, self.form)
            }
            UnitMapMode::Codec(_) => {
                panic!("UnitMapMicrokernel::map_generate requires UnitMapMode::Generate")
            }
        });
        let size!(N) = out.vector_size();
        unit_generate_microkernel::<E, N>(
            unit, out, dim, param0, param1, seed0, seed1, seed2, seed3, generator,
        );
    }

    /// Quantizes floating-point values into natively stored quantized elements and writes rounded
    /// scales across `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `self.mode` is [`UnitMapMode::Codec`] with [`QuantCodecKind::Quantize`] and native store.
    #[allow(clippy::too_many_arguments)]
    pub fn map_quantize_native<F: Float, N: Size, FS: Numeric, Q: Numeric>(
        &self,
        partitioning: &Partitioning,
        input: &Tensor<Vector<F, N>>,
        scale: &Tensor<F>,
        coarser: &ComptimeOption<&Tensor<f32>>,
        output: &mut Tensor<Vector<Q, N>>,
        out_scale: &mut Tensor<FS>,
        out_coarser: ComptimeOption<&mut Tensor<f32>>,
        range_min: f32,
        range_max: f32,
        #[comptime] dim: Dimension,
        #[comptime] items_per_unit: usize,
        #[comptime] rank: usize,
        #[comptime] input_contiguous: bool,
        #[comptime] output_contiguous: bool,
    ) {
        let scheme = comptime!(match self.mode {
            UnitMapMode::Codec(QuantCodecKind::Quantize { scheme, .. }) => scheme,
            _ =>
                panic!("UnitMapMicrokernel::map_quantize_native requires QuantCodecKind::Quantize"),
        });
        unit_quantize_native_microkernel::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            output,
            out_scale,
            out_coarser,
            range_min,
            range_max,
            scheme,
            dim,
            items_per_unit,
            rank,
            input_contiguous,
            output_contiguous,
        );
    }

    /// Quantizes floating-point values into packed integer words (`QS`) and writes rounded scales
    /// across `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `self.mode` is [`UnitMapMode::Codec`] with [`QuantCodecKind::Quantize`] and packed store.
    #[allow(clippy::too_many_arguments)]
    pub fn map_quantize_packed<F: Float, N: Size, FS: Numeric, QS: Int>(
        &self,
        partitioning: &Partitioning,
        input: &Tensor<Vector<F, N>>,
        scale: &Tensor<F>,
        coarser: &ComptimeOption<&Tensor<f32>>,
        output: &mut Tensor<QS>,
        out_scale: &mut Tensor<FS>,
        out_coarser: ComptimeOption<&mut Tensor<f32>>,
        range_min: f32,
        range_max: f32,
        #[comptime] dim: Dimension,
        #[comptime] items_per_unit: usize,
        #[comptime] in_rank: usize,
        #[comptime] input_contiguous: bool,
        #[comptime] out_rank: usize,
        #[comptime] output_contiguous: bool,
    ) {
        let scheme = comptime!(match self.mode {
            UnitMapMode::Codec(QuantCodecKind::Quantize { scheme, .. }) => scheme,
            _ =>
                panic!("UnitMapMicrokernel::map_quantize_packed requires QuantCodecKind::Quantize"),
        });
        unit_quantize_packed_microkernel::<F, N, FS, QS>(
            partitioning,
            input,
            scale,
            coarser,
            output,
            out_scale,
            out_coarser,
            range_min,
            range_max,
            scheme,
            dim,
            items_per_unit,
            in_rank,
            input_contiguous,
            out_rank,
            output_contiguous,
        );
    }

    /// Dequantizes natively stored quantized elements into floating-point vectors across
    /// `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `self.mode` is [`UnitMapMode::Codec`] with [`QuantCodecKind::Dequantize`] and native
    ///   store.
    #[allow(clippy::too_many_arguments)]
    pub fn map_dequantize_native<F: Float, N: Size, FS: Numeric, Q: Numeric>(
        &self,
        partitioning: &Partitioning,
        input: &Tensor<Vector<Q, N>>,
        scale: &Tensor<FS>,
        coarser: &ComptimeOption<&Tensor<f32>>,
        output: &mut Tensor<Vector<F, N>>,
        #[comptime] dim: Dimension,
        #[comptime] items_per_unit: usize,
        #[comptime] rank: usize,
        #[comptime] input_contiguous: bool,
        #[comptime] output_contiguous: bool,
    ) {
        let scheme = comptime!(match self.mode {
            UnitMapMode::Codec(QuantCodecKind::Dequantize { scheme, .. }) => scheme,
            _ => panic!(
                "UnitMapMicrokernel::map_dequantize_native requires QuantCodecKind::Dequantize"
            ),
        });
        unit_dequantize_native_microkernel::<F, N, FS, Q>(
            partitioning,
            input,
            scale,
            coarser,
            output,
            scheme,
            dim,
            items_per_unit,
            rank,
            input_contiguous,
            output_contiguous,
        );
    }

    /// Dequantizes packed integer words (`QS`) into floating-point vectors across `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `self.mode` is [`UnitMapMode::Codec`] with [`QuantCodecKind::Dequantize`] and packed
    ///   store.
    #[allow(clippy::too_many_arguments)]
    pub fn map_dequantize_packed<F: Float, NF: Size, FS: Numeric, QS: Int, NQ: Size>(
        &self,
        partitioning: &Partitioning,
        input: &Tensor<Vector<QS, NQ>>,
        scale: &Tensor<FS>,
        coarser: &ComptimeOption<&Tensor<f32>>,
        output: &mut Tensor<Vector<F, NF>>,
        #[comptime] dim: Dimension,
        #[comptime] items_per_unit: usize,
        #[comptime] in_rank: usize,
        #[comptime] input_contiguous: bool,
        #[comptime] out_rank: usize,
        #[comptime] output_contiguous: bool,
    ) {
        let scheme = comptime!(match self.mode {
            UnitMapMode::Codec(QuantCodecKind::Dequantize { scheme, .. }) => scheme,
            _ => panic!(
                "UnitMapMicrokernel::map_dequantize_packed requires QuantCodecKind::Dequantize"
            ),
        });
        unit_dequantize_packed_microkernel::<F, NF, FS, QS, NQ>(
            partitioning,
            input,
            scale,
            coarser,
            output,
            scheme,
            dim,
            items_per_unit,
            in_rank,
            input_contiguous,
            out_rank,
            output_contiguous,
        );
    }
}

impl Microkernel for UnitMapMicrokernel {
    type WorkItem = UnitMapWorkItem;
    type Settings = UnitMapMicrokernelSettings;
    type Operand = ();
    type CubeSpace = ();

    const DECLINE: &'static str = "unit map runs on every device";

    fn admits(item: &UnitMapWorkItem) -> Result<(), Decline> {
        match item.mode {
            UnitMapMode::Generate(PrngDistribution::Uniform) => {
                MapGenerator::Uniform.admits_element(item.element)
            }
            UnitMapMode::Generate(PrngDistribution::Normal | PrngDistribution::Bernoulli) => Ok(()),
            UnitMapMode::Codec(codec) => codec.admits(item.element),
        }
    }

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        TranscendentalForm::from_hardware(hw)
            .map(|form| UnitMapMicrokernelSettings { form })
            .to_vec()
    }

    fn candidates(
        _hw: &Hardware,
        item: &UnitMapWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self {
            mode: item.mode,
            form: settings.form,
        })
    }

    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<()>) {}

    fn estimate(
        &self,
        _item: &UnitMapWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: DRAW_REGISTER_COUNT,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    #[test]
    fn unit_map_runs_on_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::h100());
        let item = UnitMapWorkItem {
            mode: UnitMapMode::Generate(PrngDistribution::Normal),
            element: ElemType::Float(FloatKind::F32),
        };
        let settings = UnitMapMicrokernel::settings(&hw);
        assert_eq!(settings.len(), 2);
        let mk = UnitMapMicrokernel::best(&hw, &item, &settings[0])
            .expect("unit map runs without device features");
        assert_eq!(mk.lines_per_draw_count(), 2);
    }

    #[test]
    fn unit_map_declines_bool_and_narrow_floats_for_uniform() {
        let hw = devices::h100();
        let settings = UnitMapMicrokernelSettings::default();
        for elem in [
            ElemType::Bool,
            ElemType::Float(FloatKind::E4M3),
            ElemType::Float(FloatKind::E5M2),
            ElemType::Float(FloatKind::E2M1),
        ] {
            let item = UnitMapWorkItem {
                mode: UnitMapMode::Generate(PrngDistribution::Uniform),
                element: elem,
            };
            assert!(UnitMapMicrokernel::best(&hw, &item, &settings).is_err());
        }
        let ok_item = UnitMapWorkItem {
            mode: UnitMapMode::Generate(PrngDistribution::Uniform),
            element: ElemType::Float(FloatKind::F16),
        };
        assert!(UnitMapMicrokernel::best(&hw, &ok_item, &settings).is_ok());
    }

    #[test]
    fn unit_map_declines_packed_native_and_unsupported_codec_values() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

        let hw = devices::h100();
        let settings = UnitMapMicrokernelSettings::default();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let one_level = |value, store| {
            QuantScheme::new(value, store).with_levels([BlockScale::per_tensor(ScaleDtype::F32)])
        };
        for scheme in [
            one_level(QuantValue::Q8S, QuantStore::PackedNative(0)),
            one_level(QuantValue::Q4S, QuantStore::Native),
            one_level(QuantValue::F32, QuantStore::PackedU32(0)),
            one_level(QuantValue::Index4, QuantStore::PackedU32(0)),
        ] {
            for codec in [
                QuantCodecKind::Quantize {
                    scheme,
                    has_coarser: false,
                },
                QuantCodecKind::Dequantize {
                    scheme,
                    has_coarser: false,
                },
            ] {
                let item = UnitMapWorkItem {
                    mode: UnitMapMode::Codec(codec),
                    element: f32_elem,
                };
                assert!(
                    matches!(
                        UnitMapMicrokernel::best(&hw, &item, &settings),
                        Err(Decline::Unserved { .. })
                    ),
                    "expected Decline::Unserved for {scheme:?}"
                );
            }
        }
    }
}
