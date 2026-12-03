use crate::Hardware;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Delivery;
use cubecl::tile::{Dimension, FactorStage, Space, StageSource, StageStorage, stage::Prefetch};

/// Bits one load of a stage's fill is counted to move: the widest load every target issues. A
/// [`KernelEstimate`](crate::microkernel::KernelEstimate) is counted before any device is known,
/// so the device's own load width cannot reach it.
pub const PREFETCH_LOAD_BITS: usize = 128;

/// 32-bit registers one unit holds while it fills its share of a stage
/// ([`StagedOperand::fill_registers`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FillRegisters {
    /// The lines it loads, as they arrive: a decoding fill's packed words and scale words.
    pub fetched_registers: usize,
    /// The values a decoding fill decodes them into before storing them, nothing for a copy.
    pub decoded_registers: usize,
    /// One address per load, which a walk prefetching into registers hoists out of its loop.
    pub address_registers: usize,
}

impl FillRegisters {
    /// This fill and `other` held by one unit at once, as a stage of two operands is filled.
    pub fn beside(self, other: FillRegisters) -> FillRegisters {
        FillRegisters {
            fetched_registers: self.fetched_registers + other.fetched_registers,
            decoded_registers: self.decoded_registers + other.decoded_registers,
            address_registers: self.address_registers + other.address_registers,
        }
    }

    /// This fill repeated over `blocks` blocks of `K`, as a stage of several scale blocks is
    /// filled one block's lines after another.
    pub fn over_blocks(self, blocks: usize) -> FillRegisters {
        FillRegisters {
            fetched_registers: self.fetched_registers * blocks,
            decoded_registers: self.decoded_registers * blocks,
            address_registers: self.address_registers * blocks,
        }
    }

    /// Registers held at once while the stage is decoded: its lines and what they decode into.
    pub fn decoding(&self) -> usize {
        self.fetched_registers + self.decoded_registers
    }
}

/// One operand's box of a stage, as the ring that holds it reads it: what a stage of it costs in
/// shared memory, and in registers where the next one waits there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedOperand {
    /// The element the stage holds it in.
    pub element: ElemType,
    /// Its box of one stage, over its own dimensions.
    pub space: Space,
    /// The dimension it is bound innermost along, which the stage's rows run along.
    pub innermost: Dimension,
    /// What its fill does to it on the way into the stage.
    pub fill: StageFill,
    /// The contraction it is a factor of, where a matrix instruction's fragments read its stage:
    /// what the tile lays such a stage out by.
    pub contraction: Option<StagedContraction>,
}

/// The contraction a staged operand is a factor of: what the tile lays its stage out by where a
/// matrix instruction's fragments read it ([`StageStorage::ordered_for_fragments`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedContraction {
    /// The dimension the contraction sums the operand along.
    pub contracted: Dimension,
    /// Who moves the operand's lines into its stage.
    pub delivery: Delivery,
}

/// What a fill does to an operand on its way into the stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageFill {
    /// Copies it as it is bound, at its own width.
    AsStored,
    /// Converts it: rounds tf32 or decodes e2m1 stored as its own element. The register prefetch
    /// does not carry that.
    Converted,
    /// Decodes a packed input of `value_bits` a value under block scales stored as packed words
    /// or a scale alone, which the register prefetch carries: it holds the packed loads and the
    /// word of each line's block scale across a contraction and decodes them into the stage after
    /// ([`Prefetch::decoded_registers`]).
    Decoded { value_bits: usize },
}

impl StageFill {
    /// The fill of a stage of `operands`: one that decodes where any operand's fill decodes, the
    /// first such operand's, else one that converts where any converts, else one that copies.
    pub fn of_stage(operands: &[StagedOperand]) -> Self {
        let decoded = operands
            .iter()
            .map(|operand| operand.fill)
            .find(|fill| matches!(fill, StageFill::Decoded { .. }));
        let converted = operands
            .iter()
            .any(|operand| operand.fill == StageFill::Converted);
        match (decoded, converted) {
            (Some(fill), _) => fill,
            (None, true) => StageFill::Converted,
            (None, false) => StageFill::AsStored,
        }
    }
}

impl StagedOperand {
    /// An operand stored in `element` whose fill converts it only where no buffer stores
    /// `element`, e2m1 or tf32.
    pub fn new(element: ElemType, space: Space, innermost: Dimension) -> Self {
        let in_words = [FloatKind::E2M1, FloatKind::TF32]
            .map(ElemType::Float)
            .contains(&element);
        Self {
            element,
            space,
            innermost,
            fill: match in_words {
                true => StageFill::Converted,
                false => StageFill::AsStored,
            },
            contraction: None,
        }
    }

    /// This operand as a factor of a contraction summing it along `contracted`, its lines moved
    /// into its stage by `delivery`.
    pub fn contracted_along(self, contracted: Dimension, delivery: Delivery) -> Self {
        Self {
            contraction: Some(StagedContraction {
                contracted,
                delivery,
            }),
            ..self
        }
    }

    /// This operand with a fill that decodes it from values of `value_bits` packed into words,
    /// under block scales stored as packed words or a scale alone.
    pub fn decoded_by_fill(self, value_bits: usize) -> Self {
        Self {
            fill: StageFill::Decoded { value_bits },
            ..self
        }
    }

    /// This operand with a fill that converts it, as one rounding it to tf32 or reading it at
    /// another element does.
    pub fn converted_by_fill(self) -> Self {
        Self {
            fill: StageFill::Converted,
            ..self
        }
    }

    /// Elements one stage holds of it.
    pub fn cells(&self) -> usize {
        self.space
            .dimensions()
            .map(|dimension| self.space.extent(dimension))
            .product()
    }

    /// Bytes one stage holds of it on `hw`, laid out as `storage`, at its most over every width it
    /// could bind at: the powers of two up to the widest line `hw` reads that its rows hold whole
    /// lines of, each line whole bytes. Asked before the operands' widths are settled. A factor
    /// of a contraction copied as it lies is sized as the tile lays it out for the fragments of
    /// `hw`'s target ([`StageStorage::bytes_read_by_fragments`]).
    pub fn bytes(&self, hw: &Hardware, storage: &StageStorage) -> usize {
        let rows = self.rows();
        let row = self.space.extent(self.innermost);
        let bits = self.element.size_bits();
        let read_by_fragments = self
            .contraction
            .filter(|_| self.fill == StageFill::AsStored);
        let laid = |width: usize| match read_by_fragments {
            Some(contraction) => storage.bytes_read_by_fragments(
                &FactorStage {
                    space: rows.clone(),
                    contracted: Some(contraction.contracted),
                    elem_bits: bits,
                    vector_value_count: width,
                    delivery: contraction.delivery,
                    // A fill that copies the operand as stored copies its values as they lie.
                    source: StageSource {
                        served: true,
                        plain: true,
                        own_width: true,
                        memory: true,
                        direct: true,
                    },
                },
                &hw.target.mma,
            ),
            None => storage.bytes(&rows, width, bits),
        };
        self.widths(hw)
            .filter(|&width| row.is_multiple_of(width) && (width * bits).is_multiple_of(8))
            .map(laid)
            .max()
            .expect("a row holds whole bytes")
    }

    /// Its box with the dimension it is bound innermost along last, which the stage's rows run
    /// along.
    fn rows(&self) -> Space {
        let dimensions: Vec<(Dimension, usize)> = self
            .space
            .dimensions()
            .filter(|&dimension| dimension != self.innermost)
            .chain([self.innermost])
            .map(|dimension| (dimension, self.space.extent(dimension)))
            .collect();
        Space::new(&dimensions)
    }

    /// 32-bit registers one of `units` units holds of a stage of it fetched into registers, as
    /// the tile DSL counts them ([`Prefetch`]). Asked before the operands' widths are settled: a
    /// fill copying it as it lies at its most over every width it could bind at on `hw`, the
    /// powers of two up to the widest line `hw` reads; a decoding fill at the widest line of the
    /// element it is decoded into, which its stage binds at, each load landing one line.
    pub fn most_prefetched(&self, hw: &Hardware, units: usize) -> usize {
        let units = units.max(1);
        match self.fill {
            StageFill::Decoded { value_bits } => {
                let line = hw.vector_ceiling(self.element);
                let turns = Prefetch::turns(self.cells(), units, line);
                Prefetch::decoded_registers(turns, line, value_bits, line)
            }
            StageFill::AsStored | StageFill::Converted => self
                .widths(hw)
                .map(|width| {
                    let turns = Prefetch::turns(self.cells(), units, width);
                    Prefetch::straight_registers(turns, width, self.element.size_bits())
                })
                .max()
                .expect("the widths hold one element"),
        }
    }

    /// What one of `units` units holds while it fills its share of a stage of it, each load a
    /// line of [`PREFETCH_LOAD_BITS`] of the element its stage holds: the lines it loads, as
    /// [`most_prefetched`](Self::most_prefetched) counts them; what a decoding fill turns them
    /// into, every line at once before it stores them; and the address of each load, two a line
    /// for a decoding fill, whose words and scale word load apart.
    pub fn fill_registers(&self, units: usize) -> FillRegisters {
        let width = (PREFETCH_LOAD_BITS / self.element.size_bits()).max(1);
        let turns = Prefetch::turns(self.cells(), units.max(1), width);
        let decoded = Prefetch::straight_registers(turns, width, self.element.size_bits());
        match self.fill {
            StageFill::Decoded { value_bits } => FillRegisters {
                fetched_registers: Prefetch::decoded_registers(turns, width, value_bits, width),
                decoded_registers: decoded,
                address_registers: 2 * turns,
            },
            StageFill::AsStored | StageFill::Converted => FillRegisters {
                fetched_registers: decoded,
                decoded_registers: 0,
                address_registers: turns,
            },
        }
    }

    /// Every width it could bind at on `hw`: the powers of two up to the widest line `hw` reads.
    fn widths(&self, hw: &Hardware) -> impl Iterator<Item = usize> {
        (0..=hw.vector_ceiling(self.element).ilog2()).map(|power| 1 << power)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul_dimensions::{K, M};

    fn operand(fill: StageFill) -> StagedOperand {
        StagedOperand {
            fill,
            ..StagedOperand::new(
                ElemType::Float(FloatKind::F16),
                Space::new(&[(M, 16), (K, 32)]),
                K,
            )
        }
    }

    #[test]
    fn a_stage_of_copies_is_filled_as_stored() {
        let operands = [operand(StageFill::AsStored), operand(StageFill::AsStored)];
        assert_eq!(StageFill::of_stage(&operands), StageFill::AsStored);
    }

    #[test]
    fn a_stage_with_a_converted_operand_is_converted() {
        let operands = [operand(StageFill::AsStored), operand(StageFill::Converted)];
        assert_eq!(StageFill::of_stage(&operands), StageFill::Converted);
    }

    #[test]
    fn a_decoded_operand_outweighs_a_converted_one() {
        let decoded = StageFill::Decoded { value_bits: 4 };
        let operands = [operand(StageFill::Converted), operand(decoded)];
        assert_eq!(StageFill::of_stage(&operands), decoded);
    }

    /// 512 `f16` values over 32 units, eight a 128-bit line: two loads a unit, each held whole and
    /// addressed.
    #[test]
    fn a_copied_fill_holds_its_lines_and_their_addresses() {
        let registers = operand(StageFill::AsStored).fill_registers(32);
        assert_eq!(
            registers,
            FillRegisters {
                fetched_registers: 2 * 4,
                decoded_registers: 0,
                address_registers: 2,
            }
        );
    }

    /// The same stage decoded from 4-bit values: each line one packed word and one scale word,
    /// each loaded, and addressed, apart, and decoded into the line a copy would hold.
    #[test]
    fn a_decoded_fill_holds_its_words_what_they_decode_into_and_two_addresses_a_line() {
        let registers = operand(StageFill::Decoded { value_bits: 4 }).fill_registers(32);
        assert_eq!(
            registers,
            FillRegisters {
                fetched_registers: 2 * (1 + 1),
                decoded_registers: 2 * 4,
                address_registers: 2 * 2,
            }
        );
    }
}
