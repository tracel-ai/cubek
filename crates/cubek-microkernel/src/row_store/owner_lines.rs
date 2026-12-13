use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// Where one owner writes the lines of its box, in the order its box lays them out: a window it
/// writes at its own positions, or a run of a cube's stage starting `first` lines in.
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
        let mut lines = self.tile.flat_mut::<E, N>();
        lines.write(self.first + line, value);
    }
}
