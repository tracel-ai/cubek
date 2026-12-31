use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// Where one owner writes the lines of its box, in the order its box lays them out: a window it
/// writes at its own positions, or a run of a cube's stage starting some lines in.
///
/// # Assumptions
///
/// - Every line written is inside the owner's box, at the width `N` its tile binds at.
///
/// # Guarantees
///
/// - A line lands at its position in the owner's box: where it lies in the window, or its index
///   past the run's first line of the stage.
#[derive(CubeType)]
pub struct OwnerLines {
    tile: Tile,
    first: usize,
}

#[cube]
impl OwnerLines {
    /// The lines of `window`, an owner's window of an output, written where they lie.
    pub fn from_window(window: Tile) -> OwnerLines {
        OwnerLines {
            tile: window,
            first: 0usize,
        }
    }

    /// The run of `stage`, a cube's stage laid out in rows, that starts `first` lines into it.
    pub fn from_stage_run(stage: Tile, first: usize) -> OwnerLines {
        OwnerLines { tile: stage, first }
    }

    /// Line `line` of the owner's box written as `value`.
    pub fn write<E: Float, N: Size>(&mut self, line: usize, value: Vector<E, N>) {
        write_line::<E, N>(&mut self.tile, self.first + line, value);
    }
}

#[cube]
impl OwnerLines {
    /// Whether a write to `line` lands: a window running past the output's end drops it.
    pub(crate) fn lands<E: Float, N: Size>(&self, line: usize) -> bool {
        self.tile.flat::<E, N>().is_in_bounds(self.first + line)
    }
}

/// Line `at` of `tile`, laid out flat, written as `value`.
#[cube]
fn write_line<E: Float, N: Size>(tile: &mut Tile, at: usize, value: Vector<E, N>) {
    let mut lines = tile.flat_mut::<E, N>();
    lines.write(at, value);
}
