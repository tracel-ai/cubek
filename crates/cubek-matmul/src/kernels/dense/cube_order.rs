use core::fmt::{Display, Formatter};
use cubecl::tile::space::CubeOrder;

/// The orders a routine's settings list besides the grid's own: strips four boxes wide, along
/// either dimension.
///
/// The grid starts its cubes along `m` first, so a wave of them covers a band of the output as long
/// as `m` has boxes and a few boxes wide along `n`: every cube of the wave reads its own rows of
/// the lhs, and the next wave reads them all again. Strips gather a wave into a patch a few boxes
/// wide, so the cubes running together share rows and columns in the last level cache.
///
/// The width is the one a kernel compiles whatever the problem: the tile DSL distributes a last
/// strip the dimension cuts short, so it is never fitted to a grid's count, which would compile one
/// kernel per count.
pub const CUBE_STRIPS: [CubeOrder; 2] = [CubeOrder::SwizzleRow(4), CubeOrder::SwizzleCol(4)];

/// Display wrapper formatting a [`CubeOrder`] suffix for routine settings names without
/// allocating: empty for [`CubeOrder::RowMajor`], ` cubes=m-strips-<w>` or ` cubes=n-strips-<w>`
/// for swizzled strips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeOrderLabel(pub CubeOrder);

impl Display for CubeOrderLabel {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self.0 {
            CubeOrder::RowMajor => Ok(()),
            CubeOrder::SwizzleRow(width) => write!(f, " cubes=m-strips-{width}"),
            CubeOrder::SwizzleCol(width) => write!(f, " cubes=n-strips-{width}"),
        }
    }
}
