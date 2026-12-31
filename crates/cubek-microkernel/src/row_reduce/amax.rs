use crate::map::cube::{finite_abs, raise_global_amax};
use crate::row_store::OwnerLines;
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's largest finite magnitude over what its row reduces write, held only where their
/// program records one. The caller must call its microkernel's `raise_amax` once after its row
/// loop, or the word stays as it was.
#[derive(CubeType)]
pub struct RowAmax {
    most: ComptimeOption<Array<f32>>,
}

#[cube]
impl RowAmax {
    /// Nothing recorded yet, `writes_amax` being the program's.
    pub fn new(#[comptime] writes_amax: bool) -> RowAmax {
        RowAmax {
            most: zeroed_slot(writes_amax),
        }
    }
}

#[cube]
impl RowAmax {
    /// Records `value` where line `line` of `out` lands.
    pub(crate) fn record<E: Float, N: Size>(
        &mut self,
        out: &OwnerLines,
        line: usize,
        value: Vector<E, N>,
    ) {
        record_where_held::<E, N>(&mut self.most, out, line, value);
    }

    /// Raises the first word of `word`, once a plane under `by_plane` and once a unit otherwise.
    pub(crate) fn raise(&self, word: &[Atomic<u32>], #[comptime] by_plane: bool) {
        raise_where_held(&self.most, word, by_plane);
    }
}

#[cube]
fn zeroed_slot(#[comptime] kept: bool) -> ComptimeOption<Array<f32>> {
    if kept {
        ComptimeOption::new_Some(zeroed())
    } else {
        ComptimeOption::new_None()
    }
}

#[cube]
fn zeroed() -> Array<f32> {
    let mut slot = Array::<f32>::new(1usize);
    slot[0usize] = 0.0;
    slot
}

#[cube]
fn record_where_held<E: Float, N: Size>(
    most: &mut ComptimeOption<Array<f32>>,
    out: &OwnerLines,
    line: usize,
    value: Vector<E, N>,
) {
    #[comptime]
    match most {
        ComptimeOption::Some(slot) => record_line::<E, N>(slot, out, line, value),
        ComptimeOption::None => {}
    }
}

/// `value` is the element written, so what overflowed it is skipped with the other non-finite.
#[cube]
fn record_line<E: Float, N: Size>(
    most: &mut Array<f32>,
    out: &OwnerLines,
    line: usize,
    value: Vector<E, N>,
) {
    if out.lands::<E, N>(line) {
        fold_finite::<E, N>(most, value);
    }
}

#[cube]
fn fold_finite<E: Float, N: Size>(most: &mut Array<f32>, value: Vector<E, N>) {
    let finite = finite_abs::<f32, N>(Vector::<f32, N>::cast_from(value));
    let mut largest = most[0usize];
    #[unroll]
    for lane in 0..N::value() {
        largest = max(largest, finite.extract(lane));
    }
    most[0usize] = largest;
}

#[cube]
fn raise_where_held(
    most: &ComptimeOption<Array<f32>>,
    word: &[Atomic<u32>],
    #[comptime] by_plane: bool,
) {
    #[comptime]
    match most {
        ComptimeOption::Some(slot) => raise_largest(word, slot[0usize], by_plane),
        ComptimeOption::None => {}
    }
}

#[cube]
fn raise_largest(word: &[Atomic<u32>], most: f32, #[comptime] by_plane: bool) {
    if by_plane {
        raise_for_plane(word, most);
    } else {
        raise_above(word, u32::reinterpret(most));
    }
}

#[cube]
fn raise_for_plane(word: &[Atomic<u32>], most: f32) {
    let plane_most = plane_max(most);
    if UNIT_POS_PLANE == 0 {
        raise_above(word, u32::reinterpret(plane_most));
    }
}

/// Reads before it raises, so a word already as large takes no write.
#[cube]
fn raise_above(word: &[Atomic<u32>], bits: u32) {
    if bits > word[0usize].load() {
        raise_global_amax(word, bits);
    }
}
