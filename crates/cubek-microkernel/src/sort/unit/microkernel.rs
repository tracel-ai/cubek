use crate::sort::{SortWorkItem, sorts_before};
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's row: `input`, the unit's window of the rows, copied into `values` and, where the
/// caller asks for them, its positions into `indices`, then sorted there in place by a bitonic
/// network under [`sorts_before`](crate::sort::sorts_before).
///
/// Assumes what `UnitSortMicrokernel::sort` assumes.
#[cube]
pub fn unit_sort_microkernel<E: Numeric, I: Numeric>(
    input: &Tile,
    values: &mut Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: SortWorkItem,
) {
    let handed = indices.is_some();
    comptime!(assert!(
        item.index.is_some() == handed,
        "UnitSortMicrokernel: an output of indices is handed over exactly where the item writes them"
    ));
    let read = input.flat::<E, Const<1>>();
    let row_len = read.shape();
    let mut keys = values.flat_mut::<E, Const<1>>();
    for p in 0..row_len {
        keys.write(p, read.read(p));
    }
    #[comptime]
    match indices.clone() {
        ComptimeOption::Some(mut tile) => {
            let mut positions = tile.flat_mut::<I, Const<1>>();
            for p in 0..row_len {
                positions.write(p, Vector::new(I::cast_from(p)));
            }
        }
        ComptimeOption::None => {}
    }
    let descending = item.descending;
    // The loop runs on the half of each merge: its whole size wraps a 32-bit `usize` on a row of
    // 2^31 positions.
    let mut half = 1usize;
    while half < row_len {
        let k = half * 2;
        for p in 0..row_len {
            compare_exchange::<E, I>(values, indices, p, p ^ (k - 1), row_len, descending);
        }
        let mut j = k >> 2usize;
        while j > 0 {
            for p in 0..row_len {
                compare_exchange::<E, I>(values, indices, p, p ^ j, row_len, descending);
            }
            j >>= 1usize;
        }
        half = k;
    }
}

/// Swaps slots `p < q` where `q` sorts before `p`; a `q` past the row's end sorts last.
#[cube]
fn compare_exchange<E: Numeric, I: Numeric>(
    values: &mut Tile,
    indices: &ComptimeOption<Tile>,
    p: usize,
    q: usize,
    row_len: usize,
    #[comptime] descending: bool,
) {
    if p < q && q < row_len {
        let mut keys = values.flat_mut::<E, Const<1>>();
        let a = keys.read(p);
        let b = keys.read(q);
        #[comptime]
        match indices.clone() {
            ComptimeOption::Some(mut tile) => {
                let mut positions = tile.flat_mut::<I, Const<1>>();
                let ia = positions.read(p);
                let ib = positions.read(q);
                let (a_index, b_index) = (
                    u32::cast_from(ia.extract(0usize)),
                    u32::cast_from(ib.extract(0usize)),
                );
                if sorts_before::<E>(
                    b.extract(0usize),
                    b_index,
                    a.extract(0usize),
                    a_index,
                    descending,
                ) {
                    keys.write(p, b);
                    keys.write(q, a);
                    positions.write(p, ib);
                    positions.write(q, ia);
                }
            }
            ComptimeOption::None => {
                if sorts_before::<E>(b.extract(0usize), 0u32, a.extract(0usize), 0u32, descending) {
                    keys.write(p, b);
                    keys.write(q, a);
                }
            }
        }
    }
}
