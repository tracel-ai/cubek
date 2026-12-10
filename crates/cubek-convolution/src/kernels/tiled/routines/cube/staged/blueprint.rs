use crate::kernels::tiled::ConvPlacement;
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;

/// What a cube staged launch compiles: the microkernel, its placement and the dimension the walk
/// contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedConvBlueprint {
    pub microkernel: CubeStagedMicrokernel,
    pub placement: ConvPlacement,
    /// The dimension the cube's stages walk.
    pub contracted: Dimension,
}
