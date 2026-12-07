use crate::swiglu::gated::gated;
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// A cube gating the box a product drained into its shared memory: the box's columns lie in pairs
/// of runs, `run` columns of the gate then the same `run` of the up, and the cube writes each
/// pair's `silu(gate) ⊙ up` into its window of an output half the box's width.
///
/// The box is `box_rows` rows of `box_columns` columns, dense and in order, one element a line;
/// the half window is `box_rows` rows of `box_columns / 2`, written `width` elements a line, which
/// `run` holds whole, so a line's gate and up lie in one run each. The cube's first `units` units
/// share the half's lines, unit `u` taking lines `u + i · units`: the units a product's walk
/// computed with, the planes that only filled its stages coming after them.
///
/// Every field is a comptime decision of the kernel the product launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeBoxedSwigluMicrokernel {
    /// Columns of one run of a pair.
    pub run: usize,
    /// Rows of the box.
    pub box_rows: usize,
    /// Columns of the box: whole pairs of runs.
    pub box_columns: usize,
    /// Elements of a line of the half window.
    pub width: usize,
    /// Units sharing the half's lines.
    pub units: usize,
    /// The element the half holds. The box holds the product's output element, which may be
    /// wider: its gate and up are rounded to this one before they are gated, as a product
    /// written in this element and gated after would round them.
    pub element: ElemType,
}

impl CubeBoxedSwigluMicrokernel {
    /// Lines of the half window: its rows by its columns, `width` a line.
    pub fn half_lines(&self) -> usize {
        self.box_rows * self.box_columns / 2 / self.width
    }

    /// Lines one unit takes: every `units`-th of the half, the last units' share one short where
    /// the units do not divide it.
    pub fn lines_per_unit(&self) -> usize {
        self.half_lines().div_ceil(self.units)
    }
}

/// The box columns a column of the half reads: the gate's, in its pair's first run, and the up's,
/// `run` further.
#[derive(CubeType, Clone, Copy)]
pub struct PairColumns {
    pub gate: usize,
    pub up: usize,
}

#[cube]
impl PairColumns {
    /// The columns `half_column` reads, its pair's runs `run` wide.
    pub fn of(half_column: usize, #[comptime] run: usize) -> PairColumns {
        let gate = gate_column(half_column, run);
        PairColumns {
            gate,
            up: gate + run,
        }
    }
}

/// The gate's column of `half_column`: `(c / run) · 2 · run + c % run`.
#[cube(harness)]
fn gate_column(half_column: usize, #[comptime] run: usize) -> usize {
    (half_column / run) * 2 * run + half_column % run
}

/// The cube's `microkernel.units` first units gating `boxed`, the box its product drained into
/// shared memory in the product's output element `EB`, into `half`, the cube's window of the half
/// output, of `microkernel.element`. Each gate and up is rounded to the half's element first. The
/// cube meets before any unit reads the box, which other units wrote; a caller meets again before
/// anything writes the box after.
#[cube]
pub fn cube_boxed_swiglu_microkernel<EB: Numeric>(
    boxed: &Tile,
    half: &Tile,
    #[comptime] microkernel: CubeBoxedSwigluMicrokernel,
) {
    let define!(E) = microkernel.element;
    let size!(W) = microkernel.width;
    sync_cube();
    let (units, width) = comptime!((microkernel.units, microkernel.width));
    let half_lines = comptime!(microkernel.half_lines());
    let row_lines = comptime!(microkernel.box_columns / 2 / microkernel.width);
    let box_columns = comptime!(microkernel.box_columns);
    let unit = UNIT_POS as usize;
    let elements = boxed.flat::<EB, Const<1>>();
    let mut lines = half.clone();
    let mut out = lines.flat_mut::<E, W>();

    for i in 0..comptime!(microkernel.lines_per_unit()) {
        let line = unit + i * units;
        if unit < units && line < half_lines {
            let row = line / row_lines;
            let columns = PairColumns::of((line % row_lines) * width, microkernel.run);
            let first = row * box_columns;
            let mut gate = Vector::<E, W>::empty();
            let mut up = Vector::<E, W>::empty();
            #[unroll]
            for element in 0..width {
                let at = first + element;
                gate.insert(
                    element,
                    E::cast_from(elements.read(at + columns.gate).extract(0usize)),
                );
                up.insert(
                    element,
                    E::cast_from(elements.read(at + columns.up).extract(0usize)),
                );
            }
            out.write(line, gated::<E, W>(gate, up));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// A half column reads the gate at its place in its pair's first run, and the up a run
    /// further: at a power-of-two run and at one that is not.
    #[test]
    fn pair_columns_of_a_half_column() {
        let gate = |column, run| gate_column::harness::<TestRuntime>(column, run);
        assert_eq!(gate(0, 32), 0);
        assert_eq!(gate(31, 32), 31);
        assert_eq!(gate(32, 32), 64);
        assert_eq!(gate(70, 32), 134);
        assert_eq!(gate(23, 24), 23);
        assert_eq!(gate(24, 24), 48);
        assert_eq!(gate(50, 24), 98);
    }
}
