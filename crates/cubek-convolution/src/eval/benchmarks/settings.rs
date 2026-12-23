//! The cube staged settings the benchmarks and the tests pin, named by the grid of fragments a
//! plane holds, the planes of a cube, and the rows of the instruction.

use crate::kernels::tiled::CubeStagedConvSettings;
use core::num::NonZeroUsize;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings as Fragments;

const ROW_COUNT_16: usize = 16;
const ROW_COUNT_8: usize = 8;
const FRAGMENT_COUNT_7: usize = 7;
const FRAGMENT_COUNT_2: usize = 2;
const FRAGMENT_COUNT_4: usize = 4;
const PLANE_COUNT_2: usize = 2;
const PLANE_COUNT_4: usize = 4;

/// 2x2 fragments of 16 rows on each of 2x2 planes.
pub const F2X2_P2X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(2, 2, 1),
    MatmulPlaneLayout::new(2, 2),
);

/// 2x2 fragments of 16 rows on each of 4x2 planes: a cube of 128 rows by 64 columns.
pub const F2X2_P4X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(FRAGMENT_COUNT_2, FRAGMENT_COUNT_2, 1),
    MatmulPlaneLayout::new(PLANE_COUNT_4, PLANE_COUNT_2),
);

/// 2x2 fragments of 16 rows on each of 4x4 planes: a cube of 128 rows by 128 columns.
pub const F2X2_P4X4_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(FRAGMENT_COUNT_2, FRAGMENT_COUNT_2, 1),
    MatmulPlaneLayout::new(PLANE_COUNT_4, PLANE_COUNT_4),
);

/// 4x4 fragments of 16 rows on each of 2x2 planes: a cube of 128 rows by 128 columns.
pub const F4X4_P2X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(FRAGMENT_COUNT_4, FRAGMENT_COUNT_4, 1),
    MatmulPlaneLayout::new(PLANE_COUNT_2, PLANE_COUNT_2),
);

/// 4x4 fragments of 16 rows on each of 4x1 planes, with stages of two steps: a cube of 256 rows by
/// 64 columns.
pub const F4X4_P4X1_T16_S2: CubeStagedConvSettings = CubeStagedConvSettings {
    stage_steps: NonZeroUsize::new(2).unwrap(),
    ..CubeStagedConvSettings::new(
        ROW_COUNT_16,
        Fragments::grid(FRAGMENT_COUNT_4, FRAGMENT_COUNT_4, 1),
        MatmulPlaneLayout::new(PLANE_COUNT_4, 1),
    )
};

/// 4x4 fragments of 16 rows on each of 2x1 planes, with stages of two steps: a cube of 128 rows by
/// 64 columns.
pub const F4X4_P2X1_T16_S2: CubeStagedConvSettings = CubeStagedConvSettings {
    stage_steps: NonZeroUsize::new(2).unwrap(),
    ..CubeStagedConvSettings::new(
        ROW_COUNT_16,
        Fragments::grid(FRAGMENT_COUNT_4, FRAGMENT_COUNT_4, 1),
        MatmulPlaneLayout::new(PLANE_COUNT_2, 1),
    )
};

/// 4x3 fragments of 16 rows on each of 2x2 planes, with stages of two steps: a cube of 128 rows by
/// 96 columns.
pub const F4X3_P2X2_T16_S2: CubeStagedConvSettings = CubeStagedConvSettings {
    stage_steps: NonZeroUsize::new(2).unwrap(),
    ..CubeStagedConvSettings::new(
        ROW_COUNT_16,
        Fragments::grid(FRAGMENT_COUNT_4, 3, 1),
        MatmulPlaneLayout::new(PLANE_COUNT_2, PLANE_COUNT_2),
    )
};

/// 4x2 fragments of 16 rows on each of 4x1 planes, with stages of two steps: a cube of 256 rows by
/// 32 columns.
pub const F4X2_P4X1_T16_S2: CubeStagedConvSettings = CubeStagedConvSettings {
    stage_steps: NonZeroUsize::new(2).unwrap(),
    ..CubeStagedConvSettings::new(
        ROW_COUNT_16,
        Fragments::grid(FRAGMENT_COUNT_4, FRAGMENT_COUNT_2, 1),
        MatmulPlaneLayout::new(PLANE_COUNT_4, 1),
    )
};

/// 1x2 fragments of 16 rows on each of 1x2 planes: one tile of rows.
pub const F1X2_P1X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(1, 2, 1),
    MatmulPlaneLayout::new(1, 2),
);

/// 2x2 fragments of 16 rows on each of 1x2 planes: two tiles of rows.
pub const F2X2_P1X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(2, 2, 1),
    MatmulPlaneLayout::new(1, 2),
);

/// 1x2 fragments of 16 rows on each of 2x2 planes: two tiles of rows.
pub const F1X2_P2X2_T16: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_16,
    Fragments::grid(1, 2, 1),
    MatmulPlaneLayout::new(2, 2),
);

/// Seven 8x32 instructions down each of two planes across the columns.
pub const F7X1_P1X2_T8: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_8,
    Fragments::grid(FRAGMENT_COUNT_7, 1, 1),
    MatmulPlaneLayout::new(1, 2),
);

/// One 8x32 instruction on each of two planes across the columns.
pub const F1X1_P1X2_T8: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_8,
    Fragments::grid(1, 1, 1),
    MatmulPlaneLayout::new(1, 2),
);

/// One 8x32 plane for each of seven output rows, which share each staged weight block.
pub const F1X1_P1X1_T8_A7: CubeStagedConvSettings = CubeStagedConvSettings::new(
    ROW_COUNT_8,
    Fragments::grid(1, 1, 1),
    MatmulPlaneLayout::new(1, 1),
)
.across(7);
