//! Device kernel for [`CubeRelayoutRoutine`](super::routine::CubeRelayoutRoutine).

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::std::tensor::layout::CoordsDyn;
use cubecl::tile::{Level, Partitioning, TileTensor};

/// Copies every logical cell from `src` to `dst`, one cube per region of `level`, with the cube's
/// units striding the region's vectorized lines.
///
/// # Operand Leaves
///
/// - `src`: logical tensor read at `level` (storage-tiled when untiling, row-major when tiling).
/// - `dst`: logical tensor written at `level` (storage-tiled when tiling, row-major when untiling).
#[cube(launch)]
pub(super) fn cube_relayout_kernel<E: Numeric, V: Size>(
    src: &TileTensor<'_>,
    dst: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[define(E)] _dtype: ElemType,
) {
    let src = src.tile(&space);
    let dst = dst.tile_mut(&space);
    let rank = comptime!(space.space().rank());
    for cube in space.over(&level) {
        let s = src.at(&cube);
        let mut d = dst.at(&cube);
        let r = s.view::<E, V>();
        let mut w = d.view_mut::<E, V>();
        let shape = r.shape();
        let mut total = 1u32;
        #[unroll]
        for p in 0..rank {
            total *= shape[p];
        }
        let mut i = UNIT_POS;
        while i < total {
            let mut pos = CoordsDyn::new();
            #[unroll]
            for p in 0..rank {
                let mut finer = 1u32;
                #[unroll]
                for q in p + 1..rank {
                    finer *= shape[q];
                }
                pos.push((i / finer) % shape[p]);
            }
            w.write(pos.clone(), r.read(pos));
            i += CUBE_DIM;
        }
    }
}
