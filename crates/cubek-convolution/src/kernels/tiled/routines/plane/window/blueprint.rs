use super::rows::WindowRows;
use crate::kernels::tiled::ConvPlacement;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;

/// What a plane window launch compiles: the microkernel, its placement and what the rows `R`
/// decide beyond them.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneWindowConvBlueprint<R: WindowRows> {
    pub microkernel: UnitRegistersMatmulMicrokernel,
    pub placement: ConvPlacement,
    pub rows: R::Rows,
}
