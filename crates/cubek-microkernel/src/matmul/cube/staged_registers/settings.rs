use super::unit_layout::MatmulUnitLayout;
use crate::matmul::cube::MatmulPlaneLayout;
use crate::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::StageLayout;

/// The knobs of a
/// [`CubeStagedRegistersMatmulMicrokernel`](crate::matmul::cube::CubeStagedRegistersMatmulMicrokernel):
/// what each unit holds, how the units and the planes lie over the box, and how its stages are held.
///
/// The box is as many rows and columns as its units hold together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulMicrokernelSettings {
    /// The rows and columns each unit sums in its registers, and how deep one step of its walk
    /// reads. A larger block reads each staged value for more products and leaves registers for
    /// fewer units.
    pub unit: UnitRegistersMatmulMicrokernelSettings,
    /// How the units of a plane are laid out over its share of the box.
    pub units: MatmulUnitLayout,
    /// How the planes are laid out over the box.
    pub planes: MatmulPlaneLayout,
    /// Values of `K` one stage holds.
    pub stage_depth: NonZeroUsize,
    /// Stages in flight while the units contract one, that one included.
    pub pipelining: Pipelining,
    /// How a stage lies in shared memory, in tiles of a plane's share of the box where it is
    /// tiled, which decides the banks its units read at once.
    pub stage_layout: StageLayout,
}

impl CubeStagedRegistersMatmulMicrokernelSettings {
    /// A `128 × 128` box on 512 units, eight deep: rows of eight values put the four rows a plane
    /// reads at once on distinct banks with no padding.
    pub const DEFAULT: Self = Self {
        unit: Self::block(8, 4, 2),
        units: MatmulUnitLayout::new(4, 8),
        planes: MatmulPlaneLayout::new(4, 4),
        stage_depth: NonZeroUsize::new(8).unwrap(),
        pipelining: Pipelining::DOUBLE,
        stage_layout: StageLayout::Strided,
    };

    /// The default's box in stages twice as deep, their rows padded off the banks they would
    /// share: half the barriers, for twice the shared memory.
    pub const DEEP: Self = Self {
        stage_depth: NonZeroUsize::new(16).unwrap(),
        stage_layout: StageLayout::PaddedRows,
        ..Self::DEFAULT
    };

    /// A `64 × 128` box on 256 units: twice the cubes, for a product with too few boxes to fill the
    /// device, and for a device whose cubes hold no more units.
    pub const SMALL: Self = Self {
        planes: MatmulPlaneLayout::new(2, 4),
        ..Self::DEFAULT
    };

    /// The default, then the deeper stages and the smaller box.
    pub const RACED: [Self; 3] = [Self::DEFAULT, Self::DEEP, Self::SMALL];
}

impl CubeStagedRegistersMatmulMicrokernelSettings {
    const fn block(
        rows: usize,
        columns: usize,
        depth: usize,
    ) -> UnitRegistersMatmulMicrokernelSettings {
        UnitRegistersMatmulMicrokernelSettings {
            rows: NonZeroUsize::new(rows).unwrap(),
            columns: NonZeroUsize::new(columns).unwrap(),
            depth: NonZeroUsize::new(depth).unwrap(),
        }
    }
}

impl core::fmt::Display for CubeStagedRegistersMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {} {} stage_depth={} stages={}{}",
            self.unit,
            self.units,
            self.planes,
            self.stage_depth,
            self.pipelining.stage_count(),
            self.stage_layout,
        )
    }
}
