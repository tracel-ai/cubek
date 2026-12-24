//! NVFP4 layout and output descriptors for fused gated SwiGLU + NVFP4 quantization.

use crate::kernels::GatedQuantizedLayout;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::server::Handle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::swiglu::cube::{
    Nvfp4OutputLayoutArgs, RowsNvfp4LayoutLaunch, TileOrderNvfp4LayoutLaunch,
};

/// Declined when a cube's role column extent is not a multiple of 64 (4 NVFP4 blocks = 1 `u32`
/// scale word).
pub const GATED_NVFP4_BOX_N_UNALIGNED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires each cube's role width to be a multiple of 64",
};

/// Declined when the output width or layout cannot hold whole 64-element NVFP4 scale words.
pub const GATED_NVFP4_LAYOUT_UNSERVED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires columns to be a multiple of 64 and aligned output tiles",
};

/// Declined when the product is written in an element other than `f32`, `f16` or `bf16`, the
/// floats the NVFP4 sink gates.
pub const GATED_NVFP4_OUT_ELEMENT_UNSERVED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 gates a product written in f32, f16 or bf16",
};

/// Declined on a device that does not convert to `e2m1x2`, which the NVFP4 sink stores its values
/// in.
pub const GATED_NVFP4_NEEDS_E2M1_CONVERSION: Decline = Decline::DeviceLacks {
    why: "fused gated SwiGLU + NVFP4 converts its values to e2m1x2, and this device has no such conversion",
};

/// Declined on a device that does not convert to `e4m3`, which the NVFP4 sink stores its block
/// scales in.
pub const GATED_NVFP4_NEEDS_E4M3_CONVERSION: Decline = Decline::DeviceLacks {
    why: "fused gated SwiGLU + NVFP4 converts its block scales to e4m3, and this device has no such conversion",
};

/// Declined when the launch's planes are not whole groups of the lanes that quantize one
/// 64-value group (8), which meet through the plane.
pub const GATED_NVFP4_PLANE_WIDTH_UNALIGNED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 quantizes each 64-value group across 8 lanes of one plane, so its plane width is a positive multiple of 8",
};

/// Declined when an NVFP4 output or calibration-bound buffer is misaligned or too small for the
/// declared layout, or when the bound is stated in an element other than `f32`, `f16` or `bf16`.
pub const GATED_NVFP4_BUFFER_MISSTATED: Decline = Decline::Broken {
    condition: "NVFP4 output and bound buffers must be aligned and hold enough usable bytes for the declared layout, and the bound must be stated in f32, f16 or bf16",
    cause: None,
};

/// Host-side descriptor of how packed NVFP4 words and block-scale words are laid out in global
/// memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Nvfp4LayoutSpec {
    /// Row-major packed `u32` words and `u32` block-scale words.
    Rows {
        rows: usize,
        n_half: usize,
        row_words: usize,
        row_scale_words: usize,
    },
    /// Row-by-row tile order `(tile_k, tile_rows)` with optional strip stagger.
    TileOrder {
        rows: usize,
        n_half: usize,
        tile_k: usize,
        tile_rows: usize,
        strip_words: usize,
        strip_scale_words: usize,
    },
}

impl Nvfp4LayoutSpec {
    /// Dense row-major layout with contiguous row strides.
    pub fn dense_rows(rows: usize, n_half: usize) -> Self {
        Self::Rows {
            rows,
            n_half,
            row_words: n_half / 8,
            row_scale_words: n_half / 64,
        }
    }

    pub fn rows(self) -> usize {
        match self {
            Self::Rows { rows, .. } | Self::TileOrder { rows, .. } => rows,
        }
    }

    pub fn n_half(self) -> usize {
        match self {
            Self::Rows { n_half, .. } | Self::TileOrder { n_half, .. } => n_half,
        }
    }

    /// Minimum `u32` word count required in `out_words` for this layout, or `None` on overflow.
    pub fn min_words(self) -> Option<usize> {
        match self {
            Self::Rows {
                rows, row_words, ..
            } => rows.checked_mul(row_words),
            Self::TileOrder {
                rows,
                tile_rows,
                strip_words,
                ..
            } => (tile_rows > 0)
                .then(|| (rows / tile_rows).checked_mul(strip_words))
                .flatten(),
        }
    }

    /// Minimum `u32` scale-word count required in `out_scales` for this layout, or `None` on
    /// overflow.
    pub fn min_scale_words(self) -> Option<usize> {
        match self {
            Self::Rows {
                rows,
                row_scale_words,
                ..
            } => rows.checked_mul(row_scale_words),
            Self::TileOrder {
                rows,
                tile_rows,
                strip_scale_words,
                ..
            } => (tile_rows > 0)
                .then(|| (rows / tile_rows).checked_mul(strip_scale_words))
                .flatten(),
        }
    }

    /// The order this layout lays the words and block scales in, which tells two gated products
    /// apart in their key ([`GatedProductKey`](crate::kernels::GatedProductKey)).
    pub fn to_quantized_layout(self) -> GatedQuantizedLayout {
        match self {
            Self::Rows { .. } => GatedQuantizedLayout::Rows,
            Self::TileOrder {
                tile_k, tile_rows, ..
            } => GatedQuantizedLayout::TileOrder { tile_k, tile_rows },
        }
    }

    /// Validates layout invariants against the problem shape and kernel `u32` stride limits.
    ///
    /// # Errors
    ///
    /// [`GATED_NVFP4_LAYOUT_UNSERVED`] where columns, tile dimensions, or strides cannot hold
    /// whole 64-element NVFP4 scale words or exceed `u32` indexing limits.
    pub fn validate(self) -> Result<(), Decline> {
        let (rows, n_half) = (self.rows(), self.n_half());
        if n_half == 0
            || !n_half.is_multiple_of(64)
            || u32::try_from(rows).is_err()
            || u32::try_from(n_half).is_err()
        {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        match self {
            Self::Rows {
                row_words,
                row_scale_words,
                ..
            } => self.validate_rows(n_half, row_words, row_scale_words),
            Self::TileOrder {
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
                ..
            } => self.validate_tile_order(
                rows,
                n_half,
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
            ),
        }
    }
}

impl Nvfp4LayoutSpec {
    fn validate_rows(
        self,
        n_half: usize,
        row_words: usize,
        row_scale_words: usize,
    ) -> Result<(), Decline> {
        let valid = row_words >= n_half / 8
            && row_scale_words >= n_half / 64
            && u32::try_from(row_words).is_ok()
            && u32::try_from(row_scale_words).is_ok()
            && self
                .min_words()
                .and_then(|n| u32::try_from(n).ok())
                .is_some()
            && self
                .min_scale_words()
                .and_then(|n| u32::try_from(n).ok())
                .is_some();
        match valid {
            true => Ok(()),
            false => Err(GATED_NVFP4_LAYOUT_UNSERVED),
        }
    }

    fn validate_tile_order(
        self,
        rows: usize,
        n_half: usize,
        tile_k: usize,
        tile_rows: usize,
        strip_words: usize,
        strip_scale_words: usize,
    ) -> Result<(), Decline> {
        Self::validate_tile_order_dims(rows, n_half, tile_k, tile_rows)?;
        let k_tiles = n_half / tile_k;
        let min_strip_words = k_tiles
            .checked_mul(tile_rows)
            .and_then(|v| v.checked_mul(tile_k / 8));
        let min_strip_scale_words = k_tiles
            .checked_mul(tile_rows)
            .and_then(|v| v.checked_mul(tile_k / 64));
        let valid = min_strip_words.is_some_and(|min| strip_words >= min)
            && min_strip_scale_words.is_some_and(|min| strip_scale_words >= min)
            && u32::try_from(tile_k).is_ok()
            && u32::try_from(tile_rows).is_ok()
            && u32::try_from(strip_words).is_ok()
            && u32::try_from(strip_scale_words).is_ok()
            && self
                .min_words()
                .and_then(|n| u32::try_from(n).ok())
                .is_some()
            && self
                .min_scale_words()
                .and_then(|n| u32::try_from(n).ok())
                .is_some();
        match valid {
            true => Ok(()),
            false => Err(GATED_NVFP4_LAYOUT_UNSERVED),
        }
    }

    /// Validates that `TileOrder` tile extents are positive, `tile_k` is a multiple of 64, and
    /// `tile_k`/`tile_rows` evenly divide `n_half`/`rows`.
    pub(crate) fn validate_tile_order_dims(
        rows: usize,
        n_half: usize,
        tile_k: usize,
        tile_rows: usize,
    ) -> Result<(), Decline> {
        if tile_k == 0
            || !tile_k.is_multiple_of(64)
            || tile_rows == 0
            || !n_half.is_multiple_of(tile_k)
            || !rows.is_multiple_of(tile_rows)
        {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        Ok(())
    }

    pub(crate) fn into_launch_args(self) -> Nvfp4OutputLayoutArgs {
        match self {
            Self::Rows {
                row_words,
                row_scale_words,
                ..
            } => Nvfp4OutputLayoutArgs::Rows(RowsNvfp4LayoutLaunch::new(
                u32::try_from(row_words).expect("validated row_words fits in u32"),
                u32::try_from(row_scale_words).expect("validated row_scale_words fits in u32"),
            )),
            Self::TileOrder {
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
                ..
            } => Nvfp4OutputLayoutArgs::TileOrder(TileOrderNvfp4LayoutLaunch::new(
                tile_k,
                tile_rows,
                u32::try_from(strip_words).expect("validated strip_words fits in u32"),
                u32::try_from(strip_scale_words).expect("validated strip_scale_words fits in u32"),
            )),
        }
    }
}

/// The float element an NVFP4 sink's calibration bound holds, which picks the
/// [`BoundScalar`](cubek_microkernel::swiglu::cube::BoundScalar) its launch binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundElement {
    F32,
    F16,
    Bf16,
}

impl TryFrom<ElemType> for BoundElement {
    type Error = Decline;

    /// # Errors
    ///
    /// [`GATED_NVFP4_BUFFER_MISSTATED`] for an element other than `f32`, `f16` and `bf16`.
    fn try_from(element: ElemType) -> Result<Self, Decline> {
        match element {
            ElemType::Float(FloatKind::F32) => Ok(Self::F32),
            ElemType::Float(FloatKind::F16) => Ok(Self::F16),
            ElemType::Float(FloatKind::BF16) => Ok(Self::Bf16),
            _ => Err(GATED_NVFP4_BUFFER_MISSTATED),
        }
    }
}

impl From<BoundElement> for ElemType {
    fn from(element: BoundElement) -> Self {
        match element {
            BoundElement::F32 => ElemType::Float(FloatKind::F32),
            BoundElement::F16 => ElemType::Float(FloatKind::F16),
            BoundElement::Bf16 => ElemType::Float(FloatKind::BF16),
        }
    }
}

/// A gated product's output, quantized in registers under `scheme`: its packed words, its
/// block-scale words and its scale over the whole tensor, derived from a calibration bound, laid
/// out as `layout`.
#[derive(Clone)]
pub struct GatedQuantizedOutput {
    /// The scheme the output is quantized under, which only NVFP4 serves.
    pub scheme: QuantScheme,
    pub out_words: Handle,
    pub out_words_len: usize,
    pub out_scales: Handle,
    pub out_scales_len: usize,
    pub out_global_scale: Handle,
    pub bound: Handle,
    /// The float `bound` holds one element of, which the launch binds it at.
    pub bound_elem: BoundElement,
    pub layout: Nvfp4LayoutSpec,
}

impl GatedQuantizedOutput {
    /// Validates alignment and usable byte capacity of all four GPU handles against `self.layout`
    /// and `self.bound_elem` before constructing unchecked raw buffer launch arguments.
    ///
    /// # Errors
    ///
    /// [`GATED_NVFP4_BUFFER_MISSTATED`] if any buffer is misaligned or undersized.
    pub fn validate_handles(&self) -> Result<(), Decline> {
        let word_bytes = core::mem::size_of::<u32>() as u64;
        let bound_bytes = ElemType::from(self.bound_elem).size() as u64;
        let min_words = self
            .layout
            .min_words()
            .ok_or(GATED_NVFP4_BUFFER_MISSTATED)?;
        let min_scale_words = self
            .layout
            .min_scale_words()
            .ok_or(GATED_NVFP4_BUFFER_MISSTATED)?;
        let words_bytes = (self.out_words_len as u64)
            .checked_mul(word_bytes)
            .ok_or(GATED_NVFP4_BUFFER_MISSTATED)?;
        let scales_bytes = (self.out_scales_len as u64)
            .checked_mul(word_bytes)
            .ok_or(GATED_NVFP4_BUFFER_MISSTATED)?;
        let ok = self.out_words_len >= min_words
            && self.out_scales_len >= min_scale_words
            && Self::handle_fits(&self.out_words, words_bytes, word_bytes)
            && Self::handle_fits(&self.out_scales, scales_bytes, word_bytes)
            && Self::handle_fits(&self.out_global_scale, word_bytes, word_bytes)
            && Self::handle_fits(&self.bound, bound_bytes, bound_bytes);
        match ok {
            true => Ok(()),
            false => Err(GATED_NVFP4_BUFFER_MISSTATED),
        }
    }
}

impl GatedQuantizedOutput {
    /// Whether `handle` is aligned to `align_bytes` and has at least `min_bytes` usable bytes.
    pub(crate) fn handle_fits(handle: &Handle, min_bytes: u64, align_bytes: u64) -> bool {
        let offset_start = handle.offset_start.unwrap_or(0);
        let offset_end = handle.offset_end.unwrap_or(0);
        let usable = handle
            .size()
            .saturating_sub(offset_start)
            .saturating_sub(offset_end);
        usable >= min_bytes && offset_start.is_multiple_of(align_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_tile_order() -> Nvfp4LayoutSpec {
        Nvfp4LayoutSpec::TileOrder {
            rows: 16,
            n_half: 256,
            tile_k: 128,
            tile_rows: 8,
            strip_words: 2 * 8 * 16,
            strip_scale_words: 2 * 8 * 2,
        }
    }

    #[test]
    fn dense_rows_layout_validates_and_computes_word_counts() {
        let layout = Nvfp4LayoutSpec::dense_rows(16, 128);
        assert_eq!(layout.validate(), Ok(()));
        assert_eq!(layout.min_words(), Some(16 * 16));
        assert_eq!(layout.min_scale_words(), Some(16 * 2));
        assert_eq!(layout.to_quantized_layout(), GatedQuantizedLayout::Rows);
    }

    #[test]
    fn rows_layout_rejects_unaligned_or_zero_columns() {
        assert_eq!(
            Nvfp4LayoutSpec::dense_rows(8, 0).validate(),
            Err(GATED_NVFP4_LAYOUT_UNSERVED)
        );
        assert_eq!(
            Nvfp4LayoutSpec::dense_rows(8, 96).validate(),
            Err(GATED_NVFP4_LAYOUT_UNSERVED)
        );
    }

    #[test]
    fn rows_layout_rejects_short_strides() {
        assert_eq!(
            Nvfp4LayoutSpec::Rows {
                rows: 8,
                n_half: 128,
                row_words: 15,
                row_scale_words: 2,
            }
            .validate(),
            Err(GATED_NVFP4_LAYOUT_UNSERVED)
        );
        assert_eq!(
            Nvfp4LayoutSpec::Rows {
                rows: 8,
                n_half: 128,
                row_words: 16,
                row_scale_words: 1,
            }
            .validate(),
            Err(GATED_NVFP4_LAYOUT_UNSERVED)
        );
    }

    #[test]
    fn rows_layout_rejects_u32_word_index_overflow() {
        let huge = Nvfp4LayoutSpec::dense_rows(1_000_000, 36_000);
        assert_eq!(huge.validate(), Err(GATED_NVFP4_LAYOUT_UNSERVED));
    }

    #[test]
    fn tile_order_layout_validates_and_computes_word_counts() {
        let valid = valid_tile_order();
        assert_eq!(valid.validate(), Ok(()));
        assert_eq!(valid.min_words(), Some(512));
        assert_eq!(valid.min_scale_words(), Some(64));
        assert_eq!(
            valid.to_quantized_layout(),
            GatedQuantizedLayout::TileOrder {
                tile_k: 128,
                tile_rows: 8
            }
        );
    }

    #[test]
    fn tile_order_layout_rejects_unaligned_rows_or_tile_dims() {
        let bad_rows = Nvfp4LayoutSpec::TileOrder {
            rows: 12,
            n_half: 256,
            tile_k: 128,
            tile_rows: 8,
            strip_words: 2 * 8 * 16,
            strip_scale_words: 2 * 8 * 2,
        };
        assert_eq!(bad_rows.validate(), Err(GATED_NVFP4_LAYOUT_UNSERVED));
        let bad_tile_k = Nvfp4LayoutSpec::TileOrder {
            rows: 16,
            n_half: 256,
            tile_k: 96,
            tile_rows: 8,
            strip_words: 2 * 8 * 16,
            strip_scale_words: 2 * 8 * 2,
        };
        assert_eq!(bad_tile_k.validate(), Err(GATED_NVFP4_LAYOUT_UNSERVED));
    }

    #[test]
    fn tile_order_layout_rejects_short_strip_strides() {
        let short_strip = Nvfp4LayoutSpec::TileOrder {
            rows: 16,
            n_half: 256,
            tile_k: 128,
            tile_rows: 8,
            strip_words: 2 * 8 * 16 - 1,
            strip_scale_words: 2 * 8 * 2,
        };
        assert_eq!(short_strip.validate(), Err(GATED_NVFP4_LAYOUT_UNSERVED));
        let short_scales = Nvfp4LayoutSpec::TileOrder {
            rows: 16,
            n_half: 256,
            tile_k: 128,
            tile_rows: 8,
            strip_words: 2 * 8 * 16,
            strip_scale_words: 2 * 8 * 2 - 1,
        };
        assert_eq!(short_scales.validate(), Err(GATED_NVFP4_LAYOUT_UNSERVED));
    }

    #[test]
    fn bound_element_reads_the_floats_a_bound_holds() {
        for (element, bound) in [
            (ElemType::Float(FloatKind::F32), BoundElement::F32),
            (ElemType::Float(FloatKind::F16), BoundElement::F16),
            (ElemType::Float(FloatKind::BF16), BoundElement::Bf16),
        ] {
            assert_eq!(BoundElement::try_from(element), Ok(bound));
            assert_eq!(ElemType::from(bound), element);
        }
    }

    #[test]
    fn bound_element_declines_any_other_element_as_misstated() {
        for element in [
            ElemType::Float(FloatKind::F64),
            ElemType::Float(FloatKind::E4M3),
            ElemType::UInt(cubecl::ir::UIntKind::U32),
        ] {
            assert_eq!(
                BoundElement::try_from(element),
                Err(GATED_NVFP4_BUFFER_MISSTATED),
                "{element:?}"
            );
        }
    }

    fn dummy_output() -> GatedQuantizedOutput {
        let client = cubecl::test_device().client();
        let layout = Nvfp4LayoutSpec::dense_rows(8, 128);
        GatedQuantizedOutput {
            scheme: QuantScheme::nvfp4(),
            out_words: client.empty(layout.min_words().unwrap() * 4),
            out_words_len: layout.min_words().unwrap(),
            out_scales: client.empty(layout.min_scale_words().unwrap() * 4),
            out_scales_len: layout.min_scale_words().unwrap(),
            out_global_scale: client.empty(4),
            bound: client.empty(4),
            bound_elem: BoundElement::F32,
            layout,
        }
    }

    #[test]
    fn validate_handles_accepts_well_sized_buffers() {
        assert_eq!(dummy_output().validate_handles(), Ok(()));
    }

    #[test]
    fn validate_handles_rejects_undersized_word_or_scale_buffers() {
        let mut short_words = dummy_output();
        short_words.out_words_len -= 1;
        assert_eq!(
            short_words.validate_handles(),
            Err(GATED_NVFP4_BUFFER_MISSTATED)
        );
        let mut short_scales = dummy_output();
        short_scales.out_scales_len -= 1;
        assert_eq!(
            short_scales.validate_handles(),
            Err(GATED_NVFP4_BUFFER_MISSTATED)
        );
    }

    #[test]
    fn validate_handles_rejects_misaligned_scales() {
        let mut misaligned = dummy_output();
        misaligned.out_scales = misaligned.out_scales.offset_start(2);
        assert_eq!(
            misaligned.validate_handles(),
            Err(GATED_NVFP4_BUFFER_MISSTATED)
        );
    }

    /// The bound's buffer holds one element of the float it is stated in: two bytes hold an
    /// `f16` or a `bf16`, and not an `f32`.
    #[test]
    fn validate_handles_sizes_the_bound_by_its_element() {
        let client = cubecl::test_device().client();
        let accepted = [BoundElement::F32, BoundElement::F16, BoundElement::Bf16].map(|bound| {
            let output = GatedQuantizedOutput {
                bound: client.empty(2),
                bound_elem: bound,
                ..dummy_output()
            };
            output.validate_handles().is_ok()
        });
        assert_eq!(accepted, [false, true, true]);
    }
}
