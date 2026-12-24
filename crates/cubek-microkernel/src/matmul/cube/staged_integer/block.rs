use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The bits of `1.5 · 2^23` as an `f32`: added to an integer below `2^22` in magnitude, they are
/// the bits of `1.5 · 2^23` plus that integer.
const INTEGER_ORIGIN_BITS: i32 = 0x4B40_0000;

/// The `f32` whose bits are [`INTEGER_ORIGIN_BITS`].
const INTEGER_ORIGIN: f32 = 12_582_912.0;

/// What one unit contracts at once: a run of words of `K`, inside one scale block, of its rows by
/// its columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntegerUnitBlock {
    pub row_count: usize,
    pub column_count: usize,
    pub word_count: usize,
    /// The element the block scales of the rows are staged in.
    pub row_scale: ElemType,
    /// The element the block scales of the columns are staged in.
    pub column_scale: ElemType,
}

impl IntegerUnitBlock {
    /// The most words of 8-bit codes a run may hold: its 32 products sum to `2^19` at most, which
    /// [`INTEGER_ORIGIN_BITS`] leaves room for.
    pub const MOST_WORDS: usize = 8;
}

/// One input's stage: its codes, whole words along `K`, and the scale of each of their blocks.
#[derive(CubeType)]
pub struct CodesUnderScales {
    codes: Tile,
    scales: Tile,
}

#[cube]
impl CodesUnderScales {
    /// The codes and the block scales `stage` holds beside them.
    pub fn of(stage: &Tile) -> CodesUnderScales {
        let (codes, scales) = stage.factor();
        CodesUnderScales { codes, scales }
    }
}

/// The cells of the output one unit sums, its rows one after another.
#[derive(CubeType)]
pub struct IntegerUnitSums {
    cells: Array<f32>,
    #[cube(comptime)]
    block: IntegerUnitBlock,
}

#[cube]
impl IntegerUnitSums {
    /// Every cell of `block` at zero.
    pub fn zeroed(#[comptime] block: IntegerUnitBlock) -> IntegerUnitSums {
        let count = comptime!(block.row_count * block.column_count);
        let mut cells = Array::<f32>::new(count);
        #[unroll]
        for cell in 0..count {
            cells[cell] = 0.0;
        }
        IntegerUnitSums { cells, block }
    }

    /// The cell at `row` and `column` of the unit's block.
    pub fn cell(&self, row: usize, column: usize) -> f32 {
        let column_count = comptime!(self.block.column_count);
        self.cells[row * column_count + column]
    }

    /// `self += a · b` over the run of `K` at `step`, whose regions are the cells of the units'
    /// blocks, a row's one after another: each cell one chain of dot products, brought to a float
    /// and under its two scales once.
    pub fn add_products(&mut self, step: &Region, a: &CodesUnderScales, b: &CodesUnderScales) {
        let block = comptime!(self.block);
        let (row_count, column_count) = comptime!((block.row_count, block.column_count));
        let word_count = comptime!(block.word_count);
        let cells = step.walk();

        let mut row_words = Array::<i32>::new(comptime!(row_count * word_count));
        let mut row_scales = Array::<f32>::new(row_count);
        #[unroll]
        for row in 0..row_count {
            for unit in &cells.region(comptime!(row * column_count)) {
                let first = comptime!(row * word_count);
                read_words(&mut row_words, &a.codes.at(&unit), first, word_count);
                row_scales[row] = read_scale(&a.scales.at(&unit), comptime!(block.row_scale));
            }
        }

        #[unroll]
        for column in 0..column_count {
            for unit in &cells.region(column) {
                let mut column_words = Array::<i32>::new(word_count);
                read_words(&mut column_words, &b.codes.at(&unit), 0usize, word_count);
                let column_scale = read_scale(&b.scales.at(&unit), comptime!(block.column_scale));

                #[unroll]
                for row in 0..row_count {
                    let mut dot = INTEGER_ORIGIN_BITS.runtime();
                    #[unroll]
                    for word in 0..word_count {
                        dot = dp4a(row_words[row * word_count + word], column_words[word], dot);
                    }
                    let product = small_integer_to_float(dot) * row_scales[row];
                    let cell = comptime!(row * column_count + column);
                    self.cells[cell] = fma(product, column_scale, self.cells[cell]);
                }
            }
        }
    }
}

/// The integer `from_origin` holds past [`INTEGER_ORIGIN_BITS`], as a float: one addition, where a
/// conversion runs at a fraction of the rate on many devices.
///
/// # Assumptions
///
/// - The integer is below `2^22` in magnitude.
#[cube(harness)]
fn small_integer_to_float(from_origin: i32) -> f32 {
    f32::reinterpret(from_origin) - INTEGER_ORIGIN
}

/// The `count` words of `window` in `words`, from `first` on, a line at a time.
#[cube]
fn read_words(
    words: &mut Array<i32>,
    window: &Tile,
    #[comptime] first: usize,
    #[comptime] count: usize,
) {
    let width = window.vector_size();
    let size!(W) = width;
    let lines = window.flat::<u32, W>();
    #[unroll]
    for line in 0..comptime!(count / width) {
        let read = Vector::<i32, W>::reinterpret(lines.read(line));
        #[unroll]
        for lane in 0..width {
            words[first + line * width + lane] = read.extract(lane);
        }
    }
}

/// The one scale `window` holds, stored in `element`.
#[cube]
fn read_scale(window: &Tile, #[comptime] element: ElemType) -> f32 {
    let define!(Stored) = element;
    let scale = window.flat::<Stored, Const<1>>().read(0usize);
    f32::cast_from(scale.extract(0usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The integers a run of [`IntegerUnitBlock::MOST_WORDS`] words reaches at both ends, the ones
    /// around zero, and a negative one with every low bit set come back as they are.
    #[test]
    fn an_integer_past_the_origin_is_itself_as_a_float() {
        let farthest = IntegerUnitBlock::MOST_WORDS as i32 * 4 * i32::from(i8::MIN).pow(2);
        for integer in [-farthest, -262_143, -1, 0, 1, 262_143, farthest] {
            let from_origin = INTEGER_ORIGIN_BITS + integer;
            let float = small_integer_to_float::harness::<TestRuntime>(from_origin);
            assert_eq!(float, integer as f32);
        }
    }
}
