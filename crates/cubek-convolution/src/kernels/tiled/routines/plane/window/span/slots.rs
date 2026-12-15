use cubecl::{self as cubecl, cube, prelude::*};

/// The block slots of a launch over packed sequences: enough for the blocks of every span, whatever
/// their lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSlots {
    pub count: usize,
}

impl BlockSlots {
    /// The slots of at most `sequence_count` spans holding at most `row_count` rows together, cut
    /// into blocks of `box_row_count` rows: with `n` spans holding a row, their blocks are at most
    /// `n + (row_count - n) / box_row_count`, which grows with `n`.
    ///
    /// # Assumptions
    ///
    /// `box_row_count` is at least 1.
    pub fn of(sequence_count: usize, row_count: usize, box_row_count: usize) -> Self {
        let held = sequence_count.min(row_count);
        Self {
            count: held + (row_count - held) / box_row_count,
        }
    }
}

/// A column of the span table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpanField {
    /// The slot of the sequence's ring.
    Slot,
    /// The positions the ring holds.
    Held,
    /// The first packed row of the span.
    First,
    /// The rows of the span.
    Rows,
}

impl SpanField {
    const fn column(self) -> usize {
        match self {
            Self::Slot => 0,
            Self::Held => 1,
            Self::First => 2,
            Self::Rows => 3,
        }
    }
}

/// `field` of `sequence` in `table`, zero for a sequence past the `sequences` it holds.
#[cube]
pub fn span_field(
    table: &[u32],
    sequence_stride: u32,
    field_stride: u32,
    sequences: u32,
    sequence: u32,
    #[comptime] field: SpanField,
) -> u32 {
    let mut value = 0u32;
    let row = sequence * sequence_stride + field_stride * comptime!(field.column() as u32);
    if sequence < sequences {
        value = table[row as usize];
    }
    value
}

/// The sequence and the block of its span that block slot `slot` computes, the blocks of
/// `box_rows` rows counted sequence by sequence; `(sequences, 0)` for a slot past the last block.
///
/// # Assumptions
///
/// - `box_rows` is at least 1.
#[cube(harness)]
pub fn span_of_slot(
    table: &[u32],
    sequence_stride: u32,
    field_stride: u32,
    sequences: u32,
    box_rows: u32,
    slot: u32,
) -> (u32, u32) {
    let mut sequence = sequences;
    let mut block = 0u32;
    let mut passed = 0u32;
    for index in 0..sequences {
        let rows = span_field(
            table,
            sequence_stride,
            field_stride,
            sequences,
            index,
            comptime!(SpanField::Rows),
        );
        let (one_block, no_block) = (1u32, 0u32);
        #[allow(
            clippy::manual_is_multiple_of,
            reason = "a device integer has no is_multiple_of"
        )]
        let cut_short = select(rows % box_rows != 0u32, one_block, no_block);
        let blocks = rows / box_rows + cut_short;
        let holds = sequence == sequences && slot < passed + blocks;
        block = select(holds, slot - passed, block);
        sequence = select(holds, index, sequence);
        passed += blocks;
    }
    (sequence, block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The blocks of spans of `lengths` rows cut into blocks of `box_rows`.
    fn block_count(lengths: &[usize], box_rows: usize) -> usize {
        lengths.iter().map(|rows| rows.div_ceil(box_rows)).sum()
    }

    #[test]
    fn block_slots_cover_any_span_lengths() {
        const SEQUENCES: usize = 3;
        const LONGEST: usize = 7;
        for box_rows in 1..=4 {
            for code in 0..(LONGEST + 1).pow(SEQUENCES as u32) {
                let lengths: Vec<usize> = (0..SEQUENCES)
                    .map(|i| code / (LONGEST + 1).pow(i as u32) % (LONGEST + 1))
                    .collect();
                let rows = lengths.iter().sum();
                let slots = BlockSlots::of(SEQUENCES, rows, box_rows);
                assert!(
                    block_count(&lengths, box_rows) <= slots.count,
                    "{lengths:?} in blocks of {box_rows} rows"
                );
            }
        }
    }

    #[test]
    fn block_slots_at_one_row_a_span_are_the_sequences() {
        assert_eq!(BlockSlots::of(64, 64, 16).count, 64);
    }

    #[test]
    fn span_of_slot_finds_sequence_and_block() {
        // Spans of 0, 7 and 13 rows in blocks of 4: 0, 2 and 4 blocks.
        let table = [0, 0, 0, 0, 1, 0, 0, 7, 2, 0, 7, 13];
        let found = [0, 1, 2, 5, 6]
            .map(|slot| span_of_slot::harness::<TestRuntime>(&table, 4, 1, 3, 4, slot));
        assert_eq!(found, [(1, 0), (1, 1), (2, 0), (2, 3), (3, 0)]);
    }
}
