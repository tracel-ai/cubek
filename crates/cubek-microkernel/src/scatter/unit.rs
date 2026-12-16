//! Unit-scope indexed push-combine scatter microkernel.

use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::indexing::{extract_lane, insert_lane, monoid_combine_f32, monoid_identity_f32};

#[cube]
fn scatter_one<OutElem: Numeric, OutW: Size>(
    out: &mut Tile,
    dst_idx: usize,
    out_cells: usize,
    val: f32,
    #[comptime] monoid: Monoid,
) {
    if dst_idx < out_cells {
        let mut out_view = out.flat_mut::<OutElem, OutW>();
        let line = dst_idx / OutW::value();
        let lane = dst_idx % OutW::value();
        let vec = out_view.read(line);
        let cur = f32::cast_from(extract_lane::<OutElem, OutW>(vec, lane));
        let updated = insert_lane::<OutElem, OutW>(
            vec,
            lane,
            OutElem::cast_from(monoid_combine_f32(monoid, cur, val)),
        );
        out_view.write(line, updated);
    }
}

/// Compile-time facade for unit-scope indexed push-combine scatter microkernels.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitScatterMicrokernel {
    #[cube(comptime)]
    pub monoid: Monoid,
}

impl UnitScatterMicrokernel {
    /// Construct a [`UnitScatterMicrokernel`] facade.
    pub fn new(monoid: Monoid) -> Self {
        Self { monoid }
    }
}

#[cube]
impl UnitScatterMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: UnitScatterMicrokernel) -> Self {
        UnitScatterMicrokernel {
            monoid: comptime!(config.monoid),
        }
    }

    /// Execute the scatter-combine on `input` and `index` into `out`.
    pub fn run(&self, input: &Tile, index: &Tile, out: &mut Tile) {
        unit_scatter_microkernel(input, index, out, comptime!(self.monoid));
    }
}

/// Scatter each element of `input` into `out` at the flat index given by `index`, combining
/// collisions under `monoid` from one unit.
///
/// # Assumptions
///
/// - `input.space().cells() == index.space().cells()`.
/// - `out` spans the full scatter target.
///
/// # Guarantees
///
/// Initializes `out` to `monoid`'s identity, then combines every in-bounds indexed value of
/// `input` into `out` under `monoid` in `f32`.
#[cube]
pub fn unit_scatter_microkernel(
    input: &Tile,
    index: &Tile,
    out: &mut Tile,
    #[comptime] monoid: Monoid,
) {
    let define!(InElem) = input.element();
    let define!(IdxElem) = index.element();
    let define!(OutElem) = out.element();
    let size!(InW) = input.vector_size();
    let size!(IdxW) = index.vector_size();
    let size!(OutW) = out.vector_size();

    let in_cells = comptime!(input.space().cells());
    let out_cells = comptime!(out.space().cells());
    let out_w = OutW::value();
    let out_lines = comptime!(out_cells.div_ceil(out_w));
    let ident = OutElem::cast_from(monoid_identity_f32(monoid));
    {
        let mut out_view = out.flat_mut::<OutElem, OutW>();
        for line in 0..out_lines {
            out_view.write(line, Vector::new(ident));
        }
    }

    let in_view = input.flat::<InElem, InW>();
    let idx_view = index.flat::<IdxElem, IdxW>();

    for i in 0..in_cells {
        let val = f32::cast_from(extract_lane::<InElem, InW>(
            in_view.read(i / InW::value()),
            i % InW::value(),
        ));
        let dst_idx = usize::cast_from(extract_lane::<IdxElem, IdxW>(
            idx_view.read(i / IdxW::value()),
            i % IdxW::value(),
        ));
        scatter_one::<OutElem, OutW>(out, dst_idx, out_cells, val, monoid);
    }
}
