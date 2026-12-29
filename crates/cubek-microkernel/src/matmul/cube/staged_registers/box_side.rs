use crate::matmul::MatmulBlocks;
use core::num::NonZeroUsize;
use cubecl::tile::Dimension;
use cubek_std::matmul_dimensions::blocked;

/// How a cube's box lies along one dimension of the output: the values one unit sums, the units of
/// a plane and the planes that share it.
///
/// Where scales split the dimension into blocks, the box is cut on their edges: units and planes
/// share one block, and further planes take a block each once those before them fill one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoxSide {
    /// The dimension, the inside of its blocks where the product's space is split into them.
    pub inside: Dimension,
    /// Its blocks, where scales cut it into more than one.
    pub blocks: Option<Dimension>,
    pub unit_value_count: usize,
    pub unit_count: usize,
    pub plane_count: usize,
    /// Planes along [`blocks`](Self::blocks), each on whole blocks of its own.
    pub block_plane_count: usize,
}

impl BoxSide {
    /// The side along `dimension`, which `inside` names in the product's space, of a box whose
    /// units sum `unit_value_count` values each, `unit_count` units a plane and `plane_count`
    /// planes: each narrowed to what whole blocks hold a whole number of.
    ///
    /// # Assumptions
    ///
    /// - `blocks`, where any input is packed, split `dimension`, one of `M` and `N`.
    pub fn new(
        dimension: Dimension,
        inside: Dimension,
        blocks: Option<MatmulBlocks>,
        unit_value_count: NonZeroUsize,
        unit_count: NonZeroUsize,
        plane_count: NonZeroUsize,
    ) -> Self {
        let whole = Self {
            inside,
            blocks: None,
            unit_value_count: unit_value_count.get(),
            unit_count: unit_count.get(),
            plane_count: plane_count.get(),
            block_plane_count: 1,
        };
        match blocks.map(|blocks| blocks.dimensions(dimension)) {
            Some([(_, block_count), (_, block_values)]) if block_count > 1 => {
                whole.cut_on_blocks_of(block_values, dimension)
            }
            _ => whole,
        }
    }

    /// Its values that lie in one block, or in the whole box where no scale splits it.
    pub fn inside_value_count(&self) -> usize {
        self.unit_value_count * self.unit_count * self.plane_count
    }

    /// The counts its planes are laid out over.
    pub fn planes(&self) -> impl Iterator<Item = (Dimension, usize)> {
        self.blocks
            .map(|blocks| (blocks, self.block_plane_count))
            .into_iter()
            .chain([(self.inside, self.plane_count)])
    }
}

impl BoxSide {
    /// This side in blocks of `block_value_count` values of `dimension`.
    fn cut_on_blocks_of(self, block_value_count: usize, dimension: Dimension) -> Self {
        let unit_value_count = common_divisor(self.unit_value_count, block_value_count);
        let units_in_block = block_value_count / unit_value_count;
        let unit_count = common_divisor(self.unit_count, units_in_block);
        let planes_in_block = units_in_block / unit_count;
        let plane_count = common_divisor(self.plane_count, planes_in_block);
        let block_plane_count = match plane_count == planes_in_block {
            true => self.plane_count / plane_count,
            false => 1,
        };
        Self {
            blocks: Some(blocked(dimension).0),
            unit_value_count,
            unit_count,
            plane_count,
            block_plane_count,
            ..self
        }
    }
}

/// The greatest divisor `left` and `right`, neither zero, share.
fn common_divisor(left: usize, right: usize) -> usize {
    match right {
        0 => left,
        _ => common_divisor(right, left % right),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::MatmulOperands;
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::matmul_dimensions::{K, N, NB, NI};

    /// An rhs of four scale blocks of `scaled` columns, in 8-bit values.
    fn scaled_along_n(scaled: u8) -> MatmulBlocks {
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([scaled], ScaleDtype::F16)]);
        MatmulBlocks {
            packings: MatmulOperands {
                rhs: Some(Packing {
                    operand: Operand::of_scheme(&scheme, N, [K, N]).expect("words along n"),
                    scheme,
                }),
                ..MatmulOperands::all(None)
            },
            m: 64,
            n: 4 * scaled as usize,
            k: 64,
        }
    }

    fn side(blocks: Option<MatmulBlocks>) -> BoxSide {
        let [four, eight] = [4, 8].map(|count| NonZeroUsize::new(count).unwrap());
        BoxSide::new(N, NI, blocks, four, eight, four)
    }

    #[test]
    fn an_unsplit_side_is_as_its_counts_say() {
        assert_eq!(side(None).inside_value_count(), 128);
        assert_eq!(side(None).planes().collect::<Vec<_>>(), [(NI, 4)]);
    }

    #[test]
    fn planes_past_one_block_take_a_block_each() {
        let side = side(Some(scaled_along_n(32)));
        assert_eq!(side.inside_value_count(), 32);
        assert_eq!(side.planes().collect::<Vec<_>>(), [(NB, 4), (NI, 1)]);
    }

    #[test]
    fn units_are_narrowed_to_a_block_they_overrun() {
        let side = side(Some(scaled_along_n(16)));
        assert_eq!((side.unit_value_count, side.unit_count), (4, 4));
        assert_eq!(side.planes().collect::<Vec<_>>(), [(NB, 4), (NI, 1)]);
    }

    #[test]
    fn a_block_the_planes_do_not_fill_is_left_to_the_cubes() {
        let side = side(Some(scaled_along_n(192)));
        assert_eq!(side.inside_value_count(), 64);
        assert_eq!(side.planes().collect::<Vec<_>>(), [(NB, 1), (NI, 2)]);
    }
}
