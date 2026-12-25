use crate::matmul::cube::{MatmulPlaneLayout, MatmulUnitLayout};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::StageLayout;

/// The knobs of a
/// [`CubeStagedIntegerMatmulMicrokernel`](crate::matmul::cube::CubeStagedIntegerMatmulMicrokernel):
/// what each unit holds, how the units and the planes lie over the box, and how its stages are held.
///
/// The box is as many rows and columns as its units hold together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerMatmulMicrokernelSettings {
    /// Rows each unit sums in its registers, whose codes it holds while it reads its columns.
    pub unit_row_count: NonZeroUsize,
    /// Columns each unit sums in its registers.
    pub unit_column_count: NonZeroUsize,
    /// How the units of a plane are laid out over its share of the box.
    pub units: MatmulUnitLayout,
    /// How the planes are laid out over the box.
    pub planes: MatmulPlaneLayout,
    /// Scale blocks of `K` one stage holds.
    pub stage_block_count: NonZeroUsize,
    /// Stages in flight while the units contract one, that one included.
    pub pipelining: Pipelining,
    /// How a stage lies in shared memory, in tiles of a plane's share of the box by one load of a
    /// unit where it is tiled, which decides the banks its units read at once.
    pub stage_layout: StageLayout,
}

impl CubeStagedIntegerMatmulMicrokernelSettings {
    /// A `64 × 32` box on 64 units, two blocks of `K` a stage and one stage at a time: cubes small
    /// enough that a device holds many at once, each computing while another loads.
    pub const DEFAULT: Self = Self {
        unit_row_count: NonZeroUsize::new(4).unwrap(),
        unit_column_count: NonZeroUsize::new(8).unwrap(),
        units: MatmulUnitLayout::new(8, 4),
        planes: MatmulPlaneLayout::new(2, 1),
        stage_block_count: NonZeroUsize::new(2).unwrap(),
        pipelining: Pipelining::SINGLE,
        stage_layout: StageLayout::Blocks,
    };

    /// A `32 × 32` box on as many units, each summing half the cells: twice the cubes, for a
    /// product with too few cells to fill the device or too few rows to fill the default's box.
    pub const SMALL: Self = Self {
        unit_column_count: NonZeroUsize::new(4).unwrap(),
        planes: MatmulPlaneLayout::new(1, 2),
        ..Self::DEFAULT
    };

    /// The default, then the smaller box.
    pub const RACED: [Self; 2] = [Self::DEFAULT, Self::SMALL];
}

impl core::fmt::Display for CubeStagedIntegerMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "block={}x{} {} {} stage_blocks={} stages={}{}",
            self.unit_row_count,
            self.unit_column_count,
            self.units,
            self.planes,
            self.stage_block_count,
            self.pipelining.stage_count(),
            self.stage_layout,
        )
    }
}
