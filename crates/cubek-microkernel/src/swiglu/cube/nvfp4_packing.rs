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
/// ([`CubeRegionSwigluNvfp4Microkernel`](super::CubeRegionSwigluNvfp4Microkernel)), each lane
/// quantizing one `u32` word of a row's values: the largest value and block scale, the bits and
/// the words its values and block scales take, and the lanes that hold a block and a group, the
/// values one word of block scales covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4Packing {
    /// The largest magnitude a value holds.
    pub largest_value: f32,
    /// The largest block scale under the scale over the whole tensor.
    pub largest_block_scale: f32,
    /// Bits one value takes.
    pub value_bits: usize,
    /// Bits one block scale takes.
    pub scale_bits: usize,
    /// Values of a row one block scale covers.
    pub block_value_count: usize,
    /// Values one `u32` word packs.
    pub word_value_count: usize,
    /// Block scales one `u32` word packs.
    pub word_scale_count: usize,
    /// Values of a row one word of block scales covers: a group.
    pub group_value_count: usize,
    /// Lanes that quantize one group.
    pub group_lane_count: usize,
    /// Lanes that quantize one block, which meet to take its largest magnitude.
    pub block_lane_count: usize,
    /// The mask a lane's lane index is exchanged under to meet the other lane of its block.
    pub block_partner_lane_mask: usize,
}

impl Nvfp4Packing {
    /// The packing of [`QuantScheme::nvfp4`].
    pub fn nvfp4() -> Self {
        Self::from_scheme(&NVFP4)
    }

    /// Bytes `value_count` values of a row take packed, with the block scales of their whole
    /// blocks.
    pub fn stored_bytes_of_values(&self, value_count: usize) -> usize {
        let byte_bits = u8::BITS as usize;
        value_count / (byte_bits / self.value_bits)
            + value_count / self.block_value_count * (self.scale_bits / byte_bits)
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
            word_value_count,
            word_scale_count,
            group_value_count,
            group_lane_count: group_value_count / word_value_count,
            block_lane_count,
            block_partner_lane_mask: block_lane_count / 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scheme_written_out_is_nvfp4() {
        assert_eq!(NVFP4, QuantScheme::nvfp4());
    }

    /// The values the microkernel and the gated product's admission were written with.
    #[test]
    fn nvfp4_packing_keeps_the_values_it_was_written_with() {
        let packing = Nvfp4Packing::nvfp4();
        assert_eq!(packing.largest_value, 6.0f32);
        assert_eq!(packing.largest_block_scale, 448.0f32);
        assert_eq!(
            packing.largest_value * packing.largest_block_scale,
            2688.0f32
        );
        assert_eq!(packing.value_bits, 4usize);
        assert_eq!(packing.scale_bits, 8usize);
        assert_eq!(packing.block_value_count, 16usize);
        assert_eq!(packing.word_value_count, 8usize);
        assert_eq!(packing.word_scale_count, 4usize);
        assert_eq!(packing.group_value_count, 64usize);
        assert_eq!(packing.group_lane_count, 8usize);
        assert_eq!(packing.block_lane_count, 2usize);
        assert_eq!(packing.block_partner_lane_mask, 1usize);
    }

    /// Half a byte a value and a byte a whole block, as the gated product counted them.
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
                packing.stored_bytes_of_values(value_count),
                value_count / 2 + value_count / 16,
                "{value_count} values"
            );
        }
    }
}
