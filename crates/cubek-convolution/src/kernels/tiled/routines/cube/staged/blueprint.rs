use crate::kernels::tiled::ConvPlacement;
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernel, CubeStagedMatmulResolved};

/// What a cube staged launch compiles: the microkernel, its placement and the walk each cube runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedConvBlueprint {
    pub microkernel: CubeStagedMatmulMicrokernel,
    pub placement: ConvPlacement,
    /// The walk each cube runs, as its microkernel's resolution settled it.
    pub walk: CubeStagedMatmulResolved,
}
