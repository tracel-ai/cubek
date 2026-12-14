use core::num::NonZeroU8;
use cubecl::quant::scheme::{
    BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::tile::kind::Field;

/// [`QuantScheme::nvfp4`], written out so the host reads it without building its block size on
/// every call: `e2m1` values in blocks of sixteen along the row under `ue4m3` block scales, under
/// one `f32` scale over the whole tensor.
const NVFP4: QuantScheme = QuantScheme {
    value: QuantValue::E2M1,
    store: QuantStore::PackedNative(0),
    levels: [
        Some(BlockScale {
            size: BlockSize {
                extents: [
                    BlockExtent::Values(NonZeroU8::new(16).expect("a block holds a value")),
                    BlockExtent::VALUE,
                    BlockExtent::VALUE,
                    BlockExtent::VALUE,
                    BlockExtent::VALUE,
                ],
                rest: BlockExtent::VALUE,
            },
            dtype: ScaleDtype::UE4M3,
        }),
        Some(BlockScale {
            size: BlockSize::TENSOR,
            dtype: ScaleDtype::F32,
        }),
        None,
        None,
    ],
};

/// What the NVFP4 scheme fixes for a cube that gates a Region into it
/// ([`CubeRegionNvfp4SwigluMicrokernel`](super::CubeRegionNvfp4SwigluMicrokernel)), each lane
/// quantizing one `u32` word of a row's values.
///
/// # Guarantees
///
/// - A block spans two lanes, and its partner-lane mask is the one exchange between them.
/// - A word of block scales holds four, so a group spans four blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4Packing {
    largest_value: f32,
    largest_block_scale: f32,
    value_bits: usize,
    scale_bits: usize,
    block_value_count: usize,
    group_value_count: usize,
    group_lane_count: usize,
    block_lane_count: usize,
    block_partner_lane_mask: usize,
}

impl Nvfp4Packing {
    /// The packing of [`QuantScheme::nvfp4`].
    ///
    /// # Guarantees
    ///
    /// - Allocates nothing: it reads the scheme written out, where building
    ///   [`QuantScheme::nvfp4`] collects its block size.
    pub fn nvfp4() -> Self {
        Self::from_scheme(&NVFP4)
    }

    /// The packing of `scheme` where it is [`QuantScheme::nvfp4`], the one scheme the cube
    /// quantizes into, and `None` for any other.
    ///
    /// # Guarantees
    ///
    /// - The packing is [`nvfp4`](Self::nvfp4)'s.
    /// - Allocates nothing: it compares `scheme` with the scheme written out.
    pub fn try_from_scheme(scheme: &QuantScheme) -> Option<Self> {
        (*scheme == NVFP4).then(Self::nvfp4)
    }

    /// The largest magnitude a value holds.
    pub fn largest_value(&self) -> f32 {
        self.largest_value
    }

    /// The largest block scale under the scale over the whole tensor.
    pub fn largest_block_scale(&self) -> f32 {
        self.largest_block_scale
    }

    /// Bits one block scale takes.
    pub fn scale_bits(&self) -> usize {
        self.scale_bits
    }

    /// Values of a row one word of block scales covers: a group.
    pub fn group_value_count(&self) -> usize {
        self.group_value_count
    }

    /// Lanes that quantize one group.
    pub fn group_lane_count(&self) -> usize {
        self.group_lane_count
    }

    /// Lanes that quantize one block, which meet to take its largest magnitude.
    pub fn block_lane_count(&self) -> usize {
        self.block_lane_count
    }

    /// The mask a lane's index is exchanged under to meet the other lane of its block.
    pub fn block_partner_lane_mask(&self) -> usize {
        self.block_partner_lane_mask
    }

    /// Bytes `value_count` values take packed, with the block scales of their blocks.
    ///
    /// # Guarantees
    ///
    /// - Both counts floor: values short of a whole byte add no byte, and values short of a whole
    ///   block add no block scale.
    pub fn stored_bytes_of_value_count(&self, value_count: usize) -> usize {
        packed_bytes(
            value_count,
            self.value_bits,
            self.block_value_count,
            self.scale_bits,
        )
    }
}

impl Nvfp4Packing {
    /// The packing of `scheme`, whose innermost level scales blocks of values along the row.
    fn from_scheme(scheme: &QuantScheme) -> Self {
        let blocks = scheme.levels[0].expect("an NVFP4 scheme scales its values in blocks");
        let BlockExtent::Values(block) = blocks.size.extents[0] else {
            panic!("an NVFP4 scheme's blocks hold a count of values along the row");
        };
        let value = Field::from(scheme.value);
        let scale = Field::of_scale(blocks.dtype);
        let block_value_count = block.get() as usize;
        let word_value_count = value.per_word();
        let word_scale_count = scale.per_word();
        let group_value_count = block_value_count * word_scale_count;
        let block_lane_count = block_value_count / word_value_count;
        Self {
            largest_value: scheme.value.range().1,
            largest_block_scale: blocks.dtype.largest_under_coarser(scheme.value),
            value_bits: value.size_bits(),
            scale_bits: scale.size_bits(),
            block_value_count,
            group_value_count,
            group_lane_count: group_value_count / word_value_count,
            block_lane_count,
            block_partner_lane_mask: block_lane_count / 2,
        }
    }
}

/// Bytes `value_count` values of `value_bits` bits take packed whole bytes at a time, with a block
/// scale of `scale_bits` bits for each whole block of `block_value_count` values; `value_bits`
/// divides a byte, `scale_bits` is a whole number of bytes, and a block holds at least one value.
fn packed_bytes(
    value_count: usize,
    value_bits: usize,
    block_value_count: usize,
    scale_bits: usize,
) -> usize {
    let byte_bits = u8::BITS as usize;
    value_count / (byte_bits / value_bits)
        + value_count / block_value_count * (scale_bits / byte_bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::layout::tile_order;

    #[test]
    fn the_scheme_written_out_is_nvfp4() {
        assert_eq!(NVFP4, QuantScheme::nvfp4());
    }

    #[test]
    fn the_nvfp4_scheme_reads_as_the_nvfp4_packing() {
        assert_eq!(
            Nvfp4Packing::try_from_scheme(&QuantScheme::nvfp4()),
            Some(Nvfp4Packing::nvfp4())
        );
    }

    /// Every other scheme reads as none, the tile order's NVFP4 schemes too: they store the same
    /// values and block scales in `u32` words, under another store.
    #[test]
    fn any_other_scheme_reads_as_no_packing() {
        for scheme in [
            tile_order::nvfp4_scheme(),
            tile_order::nvfp4_row_scheme(),
            QuantScheme::mxfp4_row_factored(),
            QuantScheme::fp8_per_row(),
        ] {
            assert_eq!(Nvfp4Packing::try_from_scheme(&scheme), None, "{scheme:?}");
        }
    }

    /// The values the microkernel and the gated product's admission rely on, which hold the
    /// packing's Guarantees: a block of two lanes met under the mask `1`, and a group of four
    /// blocks.
    #[test]
    fn nvfp4_packing_holds_the_values_the_microkernel_and_the_admission_rely_on() {
        let packing = Nvfp4Packing::nvfp4();
        assert_eq!(packing.largest_value(), 6.0f32);
        assert_eq!(packing.largest_block_scale(), 448.0f32);
        assert_eq!(packing.value_bits, 4usize);
        assert_eq!(packing.scale_bits(), 8usize);
        assert_eq!(packing.block_value_count, 16usize);
        assert_eq!(packing.group_value_count(), 64usize);
        assert_eq!(packing.group_lane_count(), 8usize);
        assert_eq!(packing.block_lane_count(), 2usize);
        assert_eq!(packing.block_partner_lane_mask(), 1usize);
    }

    /// Half a byte a value and a byte a whole block, as the gated product counts them.
    #[test]
    fn stored_bytes_are_half_a_byte_a_value_and_a_byte_a_block() {
        let packing = Nvfp4Packing::nvfp4();
        let large = [
            u32::MAX as usize,
            usize::MAX / 3,
            usize::MAX - 1,
            usize::MAX,
        ];
        for value_count in (0..=4096).chain(large) {
            assert_eq!(
                packing.stored_bytes_of_value_count(value_count),
                value_count / 2 + value_count / 16,
                "{value_count} values"
            );
        }
    }

    /// The tile order the NVFP4 output is laid out in agrees on the values a block scale covers
    /// and on those a word of block scales covers.
    #[test]
    fn the_tile_order_agrees_on_the_block_and_the_scale_word() {
        let packing = Nvfp4Packing::nvfp4();
        assert_eq!(cubek_std::NVFP4_BLOCK, packing.block_value_count);
        assert_eq!(
            tile_order::NVFP4_SCALE_WORD_SPAN,
            packing.group_value_count()
        );
    }
}
