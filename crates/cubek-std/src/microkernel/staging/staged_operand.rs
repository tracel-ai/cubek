use crate::Hardware;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::launch::{CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource};
use cubecl::tile::stage::{RingFill, RingShape};
use cubecl::tile::{Dimension, FactorStage, Space, StageSource, StageStorage};

/// Bits one load of a register fetch is counted to move, where the widths an operand binds at
/// are not yet known: the widest load every target issues.
pub const PREFETCH_LOAD_BITS: usize = 128;

/// One operand's box of a stage, as the ring that holds it reads it: what a stage of it costs in
/// shared memory, and in registers where the stages after it wait there.
///
/// # Assumptions
///
/// - Whenever `fill` is `MoveFill::Decoded { value_bits }`, `value_bits` is greater than zero.
/// - Whenever `unscaled_decoded` is `true`, `fill` is `MoveFill::Decoded { .. }` and
///   `register_fetchable` is `false`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedOperand {
    /// The element the stage holds it in.
    pub element: ElemType,
    /// Its box of one stage, over its own dimensions.
    pub space: Space,
    /// The dimension it is bound innermost along, which the stage's rows run along.
    pub innermost: Dimension,
    /// What its fill does to it on the way into the stage: what the tile's register fetch holds
    /// of it, and whether an engine moving memory to memory can move it at all.
    pub fill: MoveFill,
    /// The engine that moves it into its stage, as the tile's Lowering chooses it
    /// ([`Hardware::stage_engine`](crate::Hardware::stage_engine)).
    pub engine: CopyEngine,
    /// The contraction it is a factor of, where a matrix instruction's fragments read its stage:
    /// what the tile lays such a stage out by.
    pub contraction: Option<StagedContraction>,
    /// Whether the tile layer's register fetch can hold this operand's fill across waiting stages
    /// (false where block scales are staged beside values or cannot be held as stored words).
    pub register_fetchable: bool,
    /// Whether this operand is an unscaled packed cache (no scales or codebook) decoded on load.
    pub unscaled_decoded: bool,
    /// How this operand's cells lie in its source buffer: gathered projections cannot be held in
    /// registers or moved by an async copy engine.
    pub source: OperandSource,
}

/// The contraction a staged operand is a factor of: what the tile lays its stage out by where a
/// matrix instruction's fragments read it ([`StageStorage::ordered_for_fragments`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedContraction {
    /// The dimension the contraction sums the operand along.
    pub contracted: Dimension,
}

/// 32-bit registers one unit holds while it fills its share of a stage
/// ([`StagedOperand::fill_registers`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FillRegisters {
    /// The lines it loads, as they arrive: a decoding fill's packed words and scale words.
    pub fetched: usize,
    /// The values a decoding fill decodes them into before storing them, nothing for a copy.
    pub decoded: usize,
    /// One address per load, which a walk holding stages in registers hoists out of its loop.
    pub addresses: usize,
}

impl FillRegisters {
    /// This fill and `other` held by one unit at once, as a stage of two operands is filled.
    pub fn beside(self, other: FillRegisters) -> FillRegisters {
        FillRegisters {
            fetched: self.fetched + other.fetched,
            decoded: self.decoded + other.decoded,
            addresses: self.addresses + other.addresses,
        }
    }

    /// This fill repeated over `blocks` blocks of `K`, as a stage of several scale blocks is
    /// filled one block's lines after another.
    pub fn over_blocks(self, blocks: usize) -> FillRegisters {
        FillRegisters {
            fetched: self.fetched * blocks,
            decoded: self.decoded * blocks,
            addresses: self.addresses * blocks,
        }
    }

    /// Registers held at once while the stage is decoded: its lines and what they decode into.
    pub fn decoding(&self) -> usize {
        self.fetched + self.decoded
    }

    /// 32-bit registers one unit holds for this fill under `ring`: every waiting stage's fetched
    /// lines and addresses beside what a decoding fill decodes when waiting stages sit in
    /// registers, or one stage's fetched lines otherwise.
    ///
    /// # Assumptions
    ///
    /// When `ring.held` is true, `ring.in_flight >= 1`.
    ///
    /// # Guarantees
    ///
    /// Returns `ring.register_buffer_count() * (self.fetched + self.addresses) + self.decoded`
    /// when `ring.held` is true, and `self.fetched` when `ring.held` is false.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `ring.held` is true and `ring.in_flight == 0`.
    pub fn in_ring(self, ring: RingShape) -> usize {
        match ring.held {
            true => ring.register_buffer_count() * (self.fetched + self.addresses) + self.decoded,
            false => self.fetched,
        }
    }
}

/// How an operand's cells lie in its buffer, which the tile lays a stage of it out by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandSource {
    /// Each of its dimensions stored as axes of its own.
    Direct,
    /// Gathered by a projection, as a convolution's windows are.
    Gathered,
}

impl StagedOperand {
    /// An operand stored in `element` whose fill converts it only where no buffer stores
    /// `element`, e2m1 or tf32, moved into its stage by the units until
    /// [`moved_on`](Self::moved_on) says otherwise.
    ///
    /// # Guarantees
    ///
    /// - Sets `fill` to `MoveFill::Converted` for `E2M1` and `TF32` and `MoveFill::AsStored`
    ///   otherwise, with `engine: CopyEngine::Units`, `contraction: None`,
    ///   `register_fetchable: true`, `unscaled_decoded: false`, and
    ///   `source: OperandSource::Direct`.
    pub fn new(element: ElemType, space: Space, innermost: Dimension) -> Self {
        let in_words = [FloatKind::E2M1, FloatKind::TF32]
            .map(ElemType::Float)
            .contains(&element);
        Self {
            element,
            space,
            innermost,
            fill: match in_words {
                true => MoveFill::Converted,
                false => MoveFill::AsStored,
            },
            engine: CopyEngine::Units,
            contraction: None,
            register_fetchable: true,
            unscaled_decoded: false,
            source: OperandSource::Direct,
        }
    }

    /// This operand staged as its stored values with its block scales kept beside them: copied as
    /// stored by whichever engine moves it, never held in registers across stages.
    ///
    /// # Guarantees
    ///
    /// - Sets `fill` to `MoveFill::AsStored`, `register_fetchable` to `false`, and
    ///   `unscaled_decoded` to `false`, preserving all other fields.
    pub fn with_scales_beside(self) -> Self {
        Self {
            fill: MoveFill::AsStored,
            register_fetchable: false,
            unscaled_decoded: false,
            ..self
        }
    }

    /// This operand whose fill the tile layer's register fetch cannot hold across waiting stages
    /// (for example, decoded inputs with multi-byte or spatially varying outer scales).
    pub fn without_register_fetch(self) -> Self {
        Self {
            register_fetchable: false,
            ..self
        }
    }

    /// This operand read from `source`.
    pub fn from_source(self, source: OperandSource) -> Self {
        Self { source, ..self }
    }

    /// This operand as a factor of a contraction summing it along `contracted`.
    pub fn contracted_along(self, contracted: Dimension) -> Self {
        Self {
            contraction: Some(StagedContraction { contracted }),
            ..self
        }
    }

    /// This operand with a fill that decodes it from values of `value_bits` packed into words,
    /// under block scales stored as packed words or a scale alone.
    ///
    /// # Assumptions
    ///
    /// - `value_bits` is greater than zero and holds the stored bit width of each packed value.
    ///
    /// # Guarantees
    ///
    /// - Sets `fill` to `MoveFill::Decoded { value_bits }` and clears `unscaled_decoded` to
    ///   `false`, preserving all other fields.
    ///
    /// # Panics
    ///
    /// - Panics if `value_bits` is zero.
    pub fn decoded_by_fill(self, value_bits: usize) -> Self {
        assert!(
            value_bits > 0,
            "StagedOperand: value_bits must be greater than zero"
        );
        Self {
            fill: MoveFill::Decoded { value_bits },
            unscaled_decoded: false,
            ..self
        }
    }

    /// This operand with a fill that decodes unscaled packed values of `value_bits` bits (with no
    /// scales or codebook) into the stage element.
    ///
    /// # Assumptions
    ///
    /// - `value_bits` is greater than zero and holds the stored bit width of each packed value.
    ///
    /// # Guarantees
    ///
    /// - Sets `fill` to `MoveFill::Decoded { value_bits }`, `register_fetchable` to `false`, and
    ///   `unscaled_decoded` to `true`, enabling [`StageStorage::bytes_read_by_fragments`] sizing
    ///   when contracted while preventing register-held ring pipelining, preserving all other
    ///   fields.
    ///
    /// # Panics
    ///
    /// - Panics if `value_bits` is zero.
    pub fn unscaled_decoded_from_bits(self, value_bits: usize) -> Self {
        assert!(
            value_bits > 0,
            "StagedOperand: value_bits must be greater than zero"
        );
        Self {
            fill: MoveFill::Decoded { value_bits },
            register_fetchable: false,
            unscaled_decoded: true,
            ..self
        }
    }

    /// This operand with a fill that converts it, as one rounding it to tf32 or reading it at
    /// another element does.
    ///
    /// # Guarantees
    ///
    /// - Sets `fill` to `MoveFill::Converted` and clears `unscaled_decoded` to `false`,
    ///   preserving all other fields.
    pub fn converted_by_fill(self) -> Self {
        Self {
            fill: MoveFill::Converted,
            unscaled_decoded: false,
            ..self
        }
    }

    /// This operand moved into its stage by `engine`: the TMA engine where the launch binds it as
    /// a tensor map the tile reads.
    pub fn filled_by(self, engine: CopyEngine) -> Self {
        Self { engine, ..self }
    }

    /// This operand moved by the engine the tile's Lowering chooses for it on `hw`, bound as a
    /// buffer ([`Hardware::stage_engine`]): the units where its fill converts or decodes it or its
    /// source is gathered, the copy engine where the device has it and its widest line is one the
    /// engine moves whole, the units otherwise. Asked before the operands' widths are settled and
    /// with no edge known, so it is the engine of its widest binding read inside the problem.
    ///
    /// # Guarantees
    ///
    /// - Sets `engine` to the [`CopyEngine`] selected by [`Hardware::stage_engine`] for a global
    ///   source with `lies_in_order: self.source == OperandSource::Direct` and `self.fill`,
    ///   preserving all other fields.
    pub fn moved_on(self, hw: &Hardware) -> Self {
        let line_bits = hw.vector_ceiling(self.element) * self.element.size_bits();
        let source = MoveSource {
            memory: MemoryKind::Global,
            fill: self.fill,
            line_bits,
            edge: None,
            lies_in_order: self.source == OperandSource::Direct,
            tensor_map: None,
        };
        let destination = MoveDestination {
            memory: MemoryKind::Shared,
            space: self.space.clone(),
            line_bits,
            element: self.element,
        };
        self.filled_by(hw.stage_engine(&source, &destination))
    }

    /// The fill of a stage of `operands`, their costliest: one that decodes where any operand's
    /// fill decodes, the first such operand's, else one that converts where any converts, else
    /// one that copies.
    pub fn stage_fill(operands: &[StagedOperand]) -> MoveFill {
        let decoded = operands
            .iter()
            .map(|operand| operand.fill)
            .find(|fill| matches!(fill, MoveFill::Decoded { .. }));
        let converted = operands
            .iter()
            .any(|operand| operand.fill == MoveFill::Converted);
        match (decoded, converted) {
            (Some(fill), _) => fill,
            (None, true) => MoveFill::Converted,
            (None, false) => MoveFill::AsStored,
        }
    }

    /// What the units hold of a stage of `operands` between its fill's loads and its stores, by
    /// which the tile lays out the ring of such stages ([`RingFill`]): nothing where an engine
    /// moves any of them or any is converted, gathered, unfetchable, or unscaled decoded on its
    /// way in; its packed words where any is scaled decoded; the lines they load otherwise. How
    /// the tile lays the ring out is the tile's alone; this is what a kernel selection sizes
    /// shared memory by before the kernel expands, never refusing an operand the fetch might hold.
    ///
    /// # Guarantees
    ///
    /// - Returns [`RingFill::Unheld`] if any operand uses a non-unit engine, a converted fill,
    ///   `register_fetchable == false`, or [`OperandSource::Gathered`]; [`RingFill::Decoded`] if
    ///   all operands are unit-filled, direct, and register-fetchable and at least one uses
    ///   [`MoveFill::Decoded`]; and [`RingFill::Copied`] otherwise.
    pub fn ring_fill(operands: &[StagedOperand]) -> RingFill {
        operands
            .iter()
            .map(|operand| {
                match (
                    operand.engine,
                    operand.fill,
                    operand.register_fetchable,
                    operand.source,
                ) {
                    (CopyEngine::Units, MoveFill::AsStored, true, OperandSource::Direct) => {
                        RingFill::Copied
                    }
                    (CopyEngine::Units, MoveFill::Decoded { .. }, true, OperandSource::Direct) => {
                        RingFill::Decoded
                    }
                    _ => RingFill::Unheld,
                }
            })
            .fold(RingFill::Copied, RingFill::beside)
    }

    /// The engine of a stage of `operands` whose wait the units see: the units where they fill
    /// any operand, else the engine of the first.
    pub fn stage_engine(operands: &[StagedOperand]) -> CopyEngine {
        let engines = operands.iter().map(|operand| operand.engine);
        match engines.clone().any(|engine| engine == CopyEngine::Units) {
            true => CopyEngine::Units,
            false => engines.into_iter().next().unwrap_or(CopyEngine::Units),
        }
    }

    /// Elements one stage holds of it.
    pub fn cells(&self) -> usize {
        self.space
            .dimensions()
            .map(|dimension| self.space.extent(dimension))
            .product()
    }

    /// Bytes one stage holds of it on `hw`, read from `source` and laid out as `storage`, at its
    /// most over every width it could bind at, since the widths are not yet settled. A factor of a
    /// contraction copied as it lies or decoded from unscaled packed values is sized as the tile
    /// lays it for the fragments that read it ([`StageStorage::bytes_read_by_fragments`]).
    ///
    /// # Assumptions
    ///
    /// - `self.innermost` is a dimension of `self.space`.
    /// - `storage` is a shared-memory [`StageStorage`] (`StageStorage::Tiled` or
    ///   `StageStorage::Strided`), and when `StageStorage::Tiled`, its `block` states an edge for
    ///   every dimension of `self.space` that divides that dimension's extent.
    /// - At least one power-of-two binding width of `self` on `hw` divides
    ///   `self.space.extent(self.innermost)` and forms whole bytes with `self.element.size_bits()`.
    ///
    /// # Guarantees
    ///
    /// - Returns the maximum stage byte count over all valid binding widths on `hw`.
    /// - Uses [`StageStorage::bytes_read_by_fragments`] when `self.contraction` is `Some` and
    ///   either `self.fill == MoveFill::AsStored` or `self.unscaled_decoded` is `true` (marking
    ///   `StageSource::unscaled_packed`); uses [`StageStorage::bytes`] otherwise.
    ///
    /// # Panics
    ///
    /// - Panics if `self.fill` is `MoveFill::Decoded { value_bits: 0 }`.
    /// - Panics if `self.innermost` is not a dimension of `self.space`.
    /// - Panics if `storage` is `StageStorage::Lines`, or if `storage` is `StageStorage::Tiled`
    ///   and its `block` lacks an edge for a dimension of `self.space` or an edge does not divide
    ///   that dimension's extent.
    /// - Panics if no valid binding width on `hw` divides `self.space.extent(self.innermost)` with
    ///   a whole-byte line size.
    pub fn bytes(&self, hw: &Hardware, source: OperandSource, storage: &StageStorage) -> usize {
        let rows = self.rows();
        let row = self.space.extent(self.innermost);
        let bits = self.element.size_bits();
        let read_by_fragments = self
            .contraction
            .filter(|_| self.fill == MoveFill::AsStored || self.unscaled_decoded);
        let laid = |width: usize| match read_by_fragments {
            Some(contraction) => storage.bytes_read_by_fragments(
                &FactorStage {
                    space: rows.clone(),
                    contracted: Some(contraction.contracted),
                    elem_bits: bits,
                    vector_value_count: width,
                    delivery: self.engine,
                    source: StageSource {
                        served: !self.unscaled_decoded,
                        plain: !self.unscaled_decoded,
                        unscaled_packed: self.unscaled_decoded,
                        own_width: true,
                        memory: true,
                        direct: source == OperandSource::Direct,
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

    /// What one of `units` units holds while it fills its share of one stage of it, each load a
    /// line of [`PREFETCH_LOAD_BITS`] of the element its stage holds, as the tile's register
    /// fetch counts them: the lines it loads (a scaled decoding fill's packed words and the word
    /// of each line's block scale, or an unscaled decoding fill's packed words alone); what a
    /// decoding fill turns them into, every line at once before it stores them; and the address of
    /// each load, two a line for a scaled decoding fill whose words and scale word load apart, and
    /// one a line otherwise. Nothing for an engine that moves memory to memory, which holds no
    /// line in a unit's registers.
    ///
    /// # Guarantees
    ///
    /// - Returns [`FillRegisters::default`] when `self.engine` is not [`CopyEngine::Units`].
    /// - Otherwise counts fetched, decoded, and address registers per unit across
    ///   `self.cells().div_ceil(width).div_ceil(units.max(1))` loads of width
    ///   `(PREFETCH_LOAD_BITS / self.element.size_bits()).max(1)`, omitting the scale word and
    ///   extra address register when `self.unscaled_decoded` is `true`.
    ///
    /// # Panics
    ///
    /// - Panics if `self.engine == CopyEngine::Units` and `self.fill` is
    ///   `MoveFill::Decoded { value_bits: 0 }`.
    pub fn fill_registers(&self, units: usize) -> FillRegisters {
        if self.engine != CopyEngine::Units {
            return FillRegisters::default();
        }
        assert!(
            !matches!(self.fill, MoveFill::Decoded { value_bits: 0 }),
            "StagedOperand: value_bits must be greater than zero"
        );
        let bits = self.element.size_bits();
        let width = (PREFETCH_LOAD_BITS / bits).max(1);
        // Each unit takes its turn over the stage's lines, the last turn ragged.
        let turns = self.cells().div_ceil(width).div_ceil(units.max(1));
        let lines = (turns * width * bits).div_ceil(u32::BITS as usize);
        match (self.fill, self.unscaled_decoded) {
            (MoveFill::Decoded { value_bits }, true) => FillRegisters {
                fetched: turns * (width * value_bits).div_ceil(u32::BITS as usize),
                decoded: lines,
                addresses: turns,
            },
            (MoveFill::Decoded { value_bits }, false) => FillRegisters {
                fetched: turns * ((width * value_bits).div_ceil(u32::BITS as usize) + 1),
                decoded: lines,
                addresses: 2 * turns,
            },
            (MoveFill::AsStored | MoveFill::Converted, _) => FillRegisters {
                fetched: lines,
                decoded: 0,
                addresses: turns,
            },
        }
    }
}

impl StagedOperand {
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

    /// Every width it could bind at on `hw`: the powers of two up to the widest line `hw` reads.
    /// A stage decoded from packed `u32` words can hold up to one full vector load of packed
    /// values per line (`u32` vector ceiling times values per word), which can exceed a plain
    /// vector of the decoded element.
    fn widths(&self, hw: &Hardware) -> impl Iterator<Item = usize> {
        assert!(
            !matches!(self.fill, MoveFill::Decoded { value_bits: 0 }),
            "StagedOperand: value_bits must be greater than zero"
        );
        let plain = hw.vector_ceiling(self.element);
        let packed = match self.fill {
            MoveFill::Decoded { value_bits } => {
                hw.vector_ceiling(ElemType::UInt(UIntKind::U32))
                    * (u32::BITS as usize / value_bits).max(1)
            }
            MoveFill::AsStored | MoveFill::Converted => 0,
        };
        let ceiling = plain.max(packed);
        (0..=ceiling.ilog2()).map(|power| 1 << power)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices;
    use crate::matmul_dimensions::{K, M};

    fn operand(fill: MoveFill) -> StagedOperand {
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
        let operands = [operand(MoveFill::AsStored), operand(MoveFill::AsStored)];
        assert_eq!(StagedOperand::stage_fill(&operands), MoveFill::AsStored);
    }

    #[test]
    fn a_stage_with_a_converted_operand_is_converted() {
        let operands = [operand(MoveFill::AsStored), operand(MoveFill::Converted)];
        assert_eq!(StagedOperand::stage_fill(&operands), MoveFill::Converted);
    }

    #[test]
    fn a_decoded_operand_outweighs_a_converted_one() {
        let decoded = MoveFill::Decoded { value_bits: 4 };
        let operands = [operand(MoveFill::Converted), operand(decoded)];
        assert_eq!(StagedOperand::stage_fill(&operands), decoded);
    }

    /// 512 `f16` values over 32 units, eight a 128-bit line: two loads a unit, each held whole and
    /// addressed.
    #[test]
    fn a_copied_fill_holds_its_lines_and_their_addresses() {
        let registers = operand(MoveFill::AsStored).fill_registers(32);
        assert_eq!(
            registers,
            FillRegisters {
                fetched: 2 * 4,
                decoded: 0,
                addresses: 2,
            }
        );
    }

    /// The same stage decoded from 4-bit values: each line one packed word and one scale word,
    /// each loaded, and addressed, apart, and decoded into the line a copy would hold.
    #[test]
    fn a_decoded_fill_holds_its_words_what_they_decode_into_and_two_addresses_a_line() {
        let registers = operand(MoveFill::Decoded { value_bits: 4 }).fill_registers(32);
        assert_eq!(
            registers,
            FillRegisters {
                fetched: 2 * (1 + 1),
                decoded: 2 * 4,
                addresses: 2 * 2,
            }
        );
    }

    /// An engine moving memory to memory holds no line of the fill in a unit's registers.
    #[test]
    fn a_fill_by_an_engine_holds_no_register() {
        let registers = operand(MoveFill::AsStored)
            .filled_by(CopyEngine::AsyncCopy)
            .fill_registers(32);
        assert_eq!(registers, FillRegisters::default());
    }

    /// The units fill a converted or decoded operand on every device, the copy engine an operand
    /// copied as stored where the device has one, and the units where it has none.
    #[test]
    fn an_operand_is_moved_by_the_engine_the_tile_chooses() {
        let decoded = operand(MoveFill::Decoded { value_bits: 4 });
        let stored = operand(MoveFill::AsStored);
        let h100 = devices::h100();
        assert_eq!(decoded.clone().moved_on(&h100).engine, CopyEngine::Units);
        assert_eq!(
            operand(MoveFill::Converted).moved_on(&h100).engine,
            CopyEngine::Units
        );
        assert_eq!(stored.clone().moved_on(&h100).engine, CopyEngine::AsyncCopy);
        assert_eq!(
            stored.moved_on(&devices::strix_halo()).engine,
            CopyEngine::Units
        );
    }

    /// The units hold a stage's fill only where they fill every operand and none is converted,
    /// and hold it as packed words where any operand is decoded.
    #[test]
    fn a_stage_takes_the_ring_fill_of_its_costliest_operand() {
        let decoded = operand(MoveFill::Decoded { value_bits: 4 });
        let stored = operand(MoveFill::AsStored);
        let fill = StagedOperand::ring_fill;
        assert_eq!(fill(&[stored.clone(), stored.clone()]), RingFill::Copied);
        assert_eq!(fill(&[stored.clone(), decoded.clone()]), RingFill::Decoded);
        let converted = operand(MoveFill::Converted);
        assert_eq!(fill(&[stored.clone(), converted]), RingFill::Unheld);
        let by_engine = stored.clone().filled_by(CopyEngine::AsyncCopy);
        assert_eq!(fill(&[by_engine, decoded.clone()]), RingFill::Unheld);
        let beside = stored.clone().with_scales_beside();
        assert_eq!(fill(&[stored.clone(), beside]), RingFill::Unheld);
        let unfetchable = decoded.clone().without_register_fetch();
        assert_eq!(fill(&[stored.clone(), unfetchable]), RingFill::Unheld);
        let gathered = stored.from_source(OperandSource::Gathered);
        assert_eq!(fill(&[gathered, decoded]), RingFill::Unheld);
    }

    /// An unheld ring holds only one stage's fetched lines in registers, ignoring waiting stages,
    /// addresses, and decoded scratch registers.
    #[test]
    fn an_unheld_ring_holds_one_stages_fetched_lines() {
        let fill = FillRegisters {
            fetched: 8,
            decoded: 6,
            addresses: 4,
        };
        let ring = RingShape {
            in_flight: 3,
            slot_count: 3,
            held: false,
        };
        assert_eq!(fill.in_ring(ring), 8);
    }

    /// A held ring holds fetched lines and addresses for every waiting stage beside one set of
    /// decoded registers.
    #[test]
    fn a_held_ring_holds_every_waiting_stage_and_one_decoded_set() {
        let fill = FillRegisters {
            fetched: 8,
            decoded: 6,
            addresses: 4,
        };
        let ring = RingShape {
            in_flight: 3,
            slot_count: 2,
            held: true,
        };
        assert_eq!(fill.in_ring(ring), 2 * (8 + 4) + 6);
    }

    /// A padded stage decoded from 8-bit values packed into `u32` words can carry lines of 16
    /// decoded 16-bit values (32 bytes), so row padding budgets 32 bytes per row rather than the
    /// 16-byte plain `bf16` vector ceiling.
    #[test]
    fn decoded_padded_stage_counts_packed_source_line_padding() {
        let hw = devices::h100();
        let space = Space::new(&[(M, 256), (K, 64)]);
        let storage =
            crate::microkernel::StageLayout::PaddedRows.storage(&space, vec![(M, 256), (K, 64)]);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let plain = StagedOperand::new(bf16, space, K);
        let decoded = plain.clone().decoded_by_fill(8);
        assert_eq!(
            plain.bytes(&hw, OperandSource::Direct, &storage),
            256 * (128 + 16)
        );
        assert_eq!(
            decoded.bytes(&hw, OperandSource::Direct, &storage),
            256 * (128 + 32)
        );
    }

    fn element_wise_stage() -> (Hardware, StagedOperand, StageStorage) {
        let hw = devices::strix_halo();
        let space = Space::new(&[(K, 16), (M, 64)]);
        let storage =
            crate::microkernel::StageLayout::Blocks.storage(&space, vec![(K, 16), (M, 16)]);
        let base = StagedOperand::new(ElemType::Float(FloatKind::BF16), space, M);
        (hw, base, storage)
    }

    #[test]
    fn copied_contracted_operand_sizes_along_run_on_element_wise_target() {
        let (hw, base, storage) = element_wise_stage();
        let copied = base.contracted_along(K);
        assert_eq!(
            copied.bytes(&hw, OperandSource::Direct, &storage),
            64 * (16 + 8) * 2
        );
    }

    #[test]
    fn unscaled_decoded_contracted_operand_sizes_along_run_on_element_wise_target() {
        let (hw, base, storage) = element_wise_stage();
        let unscaled = base.contracted_along(K).unscaled_decoded_from_bits(8);
        assert_eq!(
            unscaled.bytes(&hw, OperandSource::Direct, &storage),
            64 * (16 + 8) * 2
        );
    }

    #[test]
    fn scaled_decoded_contracted_operand_uses_plain_storage_bytes() {
        let (hw, base, storage) = element_wise_stage();
        let scaled = base.contracted_along(K).decoded_by_fill(8);
        assert_eq!(
            scaled.bytes(&hw, OperandSource::Direct, &storage),
            64 * 16 * 2
        );
    }

    #[test]
    fn converted_by_fill_clears_unscaled_decoded() {
        let converted = operand(MoveFill::AsStored)
            .unscaled_decoded_from_bits(8)
            .converted_by_fill();
        assert!(!converted.unscaled_decoded);
        assert_eq!(converted.fill, MoveFill::Converted);
    }

    #[test]
    fn converted_contracted_operand_uses_plain_storage_bytes() {
        let (hw, base, storage) = element_wise_stage();
        let converted = base.contracted_along(K).converted_by_fill();
        assert_eq!(
            converted.bytes(&hw, OperandSource::Direct, &storage),
            64 * 16 * 2
        );
    }

    #[test]
    fn with_scales_beside_clears_unscaled_decoded() {
        let beside = operand(MoveFill::AsStored)
            .unscaled_decoded_from_bits(8)
            .with_scales_beside();
        assert!(!beside.unscaled_decoded);
        assert_eq!(beside.fill, MoveFill::AsStored);
    }

    #[test]
    fn decoded_by_fill_clears_unscaled_decoded() {
        let decoded = operand(MoveFill::AsStored)
            .unscaled_decoded_from_bits(8)
            .decoded_by_fill(8);
        assert!(!decoded.unscaled_decoded);
        assert_eq!(decoded.fill, MoveFill::Decoded { value_bits: 8 });
    }

    #[test]
    fn uncontracted_unscaled_decoded_operand_uses_plain_storage_bytes() {
        let (hw, base, storage) = element_wise_stage();
        let unscaled = base.unscaled_decoded_from_bits(8);
        assert_eq!(
            unscaled.bytes(&hw, OperandSource::Direct, &storage),
            64 * 16 * 2
        );
    }

    #[test]
    fn unscaled_decoded_from_bits_disables_register_fetch() {
        let unscaled = operand(MoveFill::AsStored).unscaled_decoded_from_bits(8);
        assert!(!unscaled.register_fetchable);
    }

    #[test]
    fn unscaled_decoded_fill_omits_scale_word_and_scale_address() {
        let registers = operand(MoveFill::AsStored)
            .unscaled_decoded_from_bits(4)
            .fill_registers(32);
        assert_eq!(
            registers,
            FillRegisters {
                fetched: 2,
                decoded: 2 * 4,
                addresses: 2,
            }
        );
    }

    #[test]
    fn a_gathered_operand_is_moved_by_units_even_with_async_copy() {
        let gathered = operand(MoveFill::AsStored).from_source(OperandSource::Gathered);
        assert_eq!(
            gathered.moved_on(&devices::h100()).engine,
            CopyEngine::Units
        );
    }

    #[test]
    #[should_panic(expected = "value_bits must be greater than zero")]
    fn unscaled_decoded_from_bits_panics_on_zero_bits() {
        let _ = operand(MoveFill::AsStored).unscaled_decoded_from_bits(0);
    }

    #[test]
    #[should_panic(expected = "value_bits must be greater than zero")]
    fn decoded_by_fill_panics_on_zero_bits() {
        let _ = operand(MoveFill::AsStored).decoded_by_fill(0);
    }

    #[test]
    #[should_panic(expected = "value_bits must be greater than zero")]
    fn fill_registers_panics_on_zero_decoded_value_bits() {
        let _ = operand(MoveFill::Decoded { value_bits: 0 }).fill_registers(32);
    }

    #[test]
    #[should_panic(expected = "value_bits must be greater than zero")]
    fn bytes_panics_on_zero_decoded_value_bits() {
        let (hw, base, storage) = element_wise_stage();
        let zero = StagedOperand {
            fill: MoveFill::Decoded { value_bits: 0 },
            ..base
        };
        let _ = zero.bytes(&hw, OperandSource::Direct, &storage);
    }
}
