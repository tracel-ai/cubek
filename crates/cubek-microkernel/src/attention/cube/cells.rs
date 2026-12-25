//! A unit's cells between a window of shared memory and its registers, a line at a time.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// The element two of which fill a word, each the upper half of the `f32` it is.
const HALF_WORD: ElemType = ElemType::Float(FloatKind::BF16);

/// `count` cells of zero.
#[cube]
pub fn zeroed<EA: Float>(#[comptime] count: usize) -> Array<EA> {
    let mut cells = Array::<EA>::new(count);
    #[unroll]
    for cell in 0..count {
        cells[cell] = EA::from_int(0);
    }
    cells
}

/// The `count` cells of `window`, held in `Stored`, in its order.
///
/// # Panics
///
/// As the kernel expands, where `window`'s lines do not make up `count`.
#[cube]
pub fn window_cells<EA: Float, Stored: Numeric>(
    window: &Tile,
    #[comptime] count: usize,
) -> Array<EA> {
    let width = window.vector_size();
    let element = elem_type_of::<Stored>();
    let in_words = comptime!(element == HALF_WORD && width.is_multiple_of(2));
    let line_count = comptime!(whole_lines(count, width));
    let size!(W) = width;
    let lines = window.flat::<Stored, W>();

    let mut cells = Array::<EA>::new(count);
    #[unroll]
    for line in 0..line_count {
        let first = comptime!(line * width);
        let read = lines.read(line);
        if comptime!(in_words) {
            place_half_words::<EA, Stored, W>(&mut cells, read, first);
        } else {
            place_lanes::<EA, Stored, W>(&mut cells, read, first);
        }
    }
    cells
}

/// `cells` written over the `count` cells of `window` in its order.
///
/// # Panics
///
/// As the kernel expands, where `window`'s lines do not make up `count`.
#[cube]
pub fn write_window_cells<EA: Float, Stored: Numeric>(
    window: &mut Tile,
    cells: &Array<EA>,
    #[comptime] count: usize,
) {
    let width = window.vector_size();
    let line_count = comptime!(whole_lines(count, width));
    let size!(W) = width;
    let mut lines = window.flat_mut::<Stored, W>();

    #[unroll]
    for line in 0..line_count {
        let mut written = Vector::<EA, W>::empty();
        #[unroll]
        for lane in 0..width {
            written.insert(lane, cells[line * width + lane]);
        }
        lines.write(line, Vector::cast_from(written));
    }
}

/// `line`'s lanes in `cells`, from `first` on.
#[cube]
fn place_lanes<EA: Float, Stored: Numeric, W: Size>(
    cells: &mut Array<EA>,
    line: Vector<Stored, W>,
    #[comptime] first: usize,
) {
    let width = W::value();
    let line = Vector::<EA, W>::cast_from(line);
    #[unroll]
    for lane in 0..width {
        cells[first + lane] = line.extract(lane);
    }
}

/// [`place_lanes`] of [`HALF_WORD`]s, a word at a time: the upper value of a word is that word with
/// its lower half cleared and the lower one that word shifted up, one operation each, where a cast
/// takes each value out of its word first.
#[cube]
fn place_half_words<EA: Float, Stored: Numeric, W: Size>(
    cells: &mut Array<EA>,
    line: Vector<Stored, W>,
    #[comptime] first: usize,
) {
    let width = W::value();
    let word_count = comptime!(width / 2);
    let size!(H) = word_count;
    let words = Vector::<u32, H>::reinterpret(line);
    #[unroll]
    for index in 0..word_count {
        let word = words.extract(index);
        cells[first + 2 * index] = EA::cast_from(f32::reinterpret(word << 16));
        cells[first + 2 * index + 1] = EA::cast_from(f32::reinterpret(word & 0xffff_0000));
    }
}

/// The lines of `width` that make up `count` cells.
fn whole_lines(count: usize, width: usize) -> usize {
    assert!(
        count.is_multiple_of(width),
        "a unit's {count} cells are no whole number of lines of {width}"
    );
    count / width
}
