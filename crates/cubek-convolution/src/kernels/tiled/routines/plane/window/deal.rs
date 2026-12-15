use crate::kernels::tiled::{ConvProblem, ConvRoles};
use cubecl::tile::Dimension;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::{Hardware, UnitDispatch};

/// A count along the rows and a count along the across dimension: of planes a cube holds, or of
/// tiles they cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcrossCounts {
    pub row_count: usize,
    pub across_count: usize,
}

impl AcrossCounts {
    /// The tiles, or the planes, in all.
    pub fn count(self) -> usize {
        self.row_count * self.across_count
    }

    /// The tile each plane takes along `roles`' rows, columns (`along_n`) and the dimension
    /// across, where they have one.
    pub fn tiles(
        self,
        roles: &ConvRoles,
        along_n: usize,
    ) -> impl Iterator<Item = (Dimension, usize)> {
        let dimensions = roles.dimensions();
        [(dimensions.m, self.row_count), (dimensions.n, along_n)]
            .into_iter()
            .chain(roles.free.across.map(|across| (across, self.across_count)))
    }

    /// The cubes of these planes that cover `tiles`, a tile to each plane of a cube.
    pub fn cubes_over(self, tiles: AcrossCounts) -> usize {
        tiles.row_count.div_ceil(self.row_count) * tiles.across_count.div_ceil(self.across_count)
    }

    /// The planes of a cube, of at most `plane_count`, that cover these tiles in the fewest cubes, for
    /// cubes spread over the device's workers. Of those it takes the fewest planes, then the most
    /// along the rows, whose tiles are contiguous.
    pub fn spread_split_of_plane_count(self, plane_count: usize) -> AcrossCounts {
        (1..=plane_count)
            .flat_map(|row_count| {
                (1..=plane_count / row_count).map(move |across_count| AcrossCounts {
                    row_count,
                    across_count,
                })
            })
            .min_by_key(|split| {
                (
                    split.cubes_over(self),
                    split.count(),
                    std::cmp::Reverse(split.row_count),
                )
            })
            .unwrap_or(AcrossCounts {
                row_count: 1,
                across_count: 1,
            })
    }
}

/// How the planes of a cube take the launch's tiles, which the way the device runs a launch's
/// units decides ([`Hardware::unit_dispatch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneDeal {
    /// A box of planes, rows by across, each cube one box of tiles, for cubes spread over the
    /// device's workers.
    Boxed(AcrossCounts),
    /// `units` one-unit planes a cube, the launch's planes taking the tiles in row order. A unit
    /// sweeping every cube then takes every `units`-th tile, so no unit sweeps more than one tile
    /// past another, and a run of edge tiles along that order falls to the units in turn.
    InTurns { units: usize },
}

impl PlaneDeal {
    /// The deal `dispatch` runs over `tiles` along the rows and the across dimension and
    /// `launch_tiles` in all, in cubes of at most the planes of `planes`.
    pub fn of(
        dispatch: UnitDispatch,
        tiles: AcrossCounts,
        launch_tiles: usize,
        planes: MatmulPlaneLayout,
    ) -> Self {
        match dispatch {
            UnitDispatch::Sweeping { cores } => Self::in_turns(cores, launch_tiles, planes),
            UnitDispatch::Spread => {
                Self::Boxed(tiles.spread_split_of_plane_count(planes.along_m.get()))
            }
        }
    }

    /// The order the launch's planes take the tiles of `roles`' plane dimensions in, a box's taken
    /// in `cube_order` with `along_n` planes along the columns.
    pub fn order(self, roles: &ConvRoles, along_n: usize, cube_order: CubeOrder) -> PlaneOrder {
        match self {
            Self::Boxed(split) => {
                PlaneOrder::new(&split.tiles(roles, along_n).collect::<Vec<_>>(), cube_order)
            }
            Self::InTurns { units } => PlaneOrder::new(&[], CubeOrder::RowMajor).cubes_of(units),
        }
    }
}

impl PlaneDeal {
    /// How a cube laid out as `planes` takes the tiles of `microkernel`'s blocks, `blocks` along
    /// the columns to a plane, as `hw` runs them.
    pub fn for_blocks(
        hw: &Hardware,
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks: usize,
        planes: MatmulPlaneLayout,
    ) -> Self {
        let roles = problem.roles();
        let dimensions = roles.dimensions();
        let tiles = AcrossCounts {
            // The resolved rows, which a work item holding its rows whole sets apart from the
            // settings'.
            row_count: problem
                .extent(dimensions.m)
                .div_ceil(microkernel.block().rows.get()),
            across_count: problem.across_extent(),
        };
        let columns = microkernel.block().columns.get() * blocks;
        let launch_tiles =
            tiles.count() * problem.extent(dimensions.n).div_ceil(columns) * problem.outer_extent();
        Self::of(hw.unit_dispatch(), tiles, launch_tiles, planes)
    }
}

impl PlaneDeal {
    /// A unit for every core of `cores`, within the planes of a cube and no more than the
    /// `launch_tiles`, so that none is launched idle.
    fn in_turns(cores: usize, launch_tiles: usize, planes: MatmulPlaneLayout) -> Self {
        Self::InTurns {
            units: cores.min(planes.count()).min(launch_tiles).max(1),
        }
    }
}
