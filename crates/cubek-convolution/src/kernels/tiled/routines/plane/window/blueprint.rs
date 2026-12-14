use crate::kernels::tiled::ConvPlacement;
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;

/// What a plane window launch compiles: the microkernel, its placement and the dimensions its
/// planes are bounded on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneWindowConvBlueprint {
    pub microkernel: UnitRegistersMatmulMicrokernel,
    pub placement: ConvPlacement,
    /// The dimensions the planes are laid over, in the order their extents are passed: a plane past
    /// the end of one has nothing to do.
    pub bounded: Vec<Dimension>,
}
