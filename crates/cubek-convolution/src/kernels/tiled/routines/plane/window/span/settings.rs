use crate::kernels::tiled::UnitBlock;
use core::num::NonZeroUsize;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;

/// The block a unit owns in registers and how a cube's planes lay over its box. The box's rows,
/// the block's rows by the planes along them, bound how far into the past the taps may reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneWindowSpanConvSettings {
    /// The register block of a unit.
    pub block: UnitBlock,
    /// How the planes of a cube are laid out over its box.
    pub planes: MatmulPlaneLayout,
    /// Blocks along the columns one plane's units take in turns, however many units it has.
    pub blocks_per_plane: NonZeroUsize,
}

impl core::fmt::Display for PlaneWindowSpanConvSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-window-span-conv block={} {} blocks_per_plane={}",
            self.block, self.planes, self.blocks_per_plane
        )
    }
}
