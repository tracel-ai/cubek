use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One step of a plane's walk of `K`: the accumulator's window at it and the factors it
/// contracts, each read as the plane's reads say.
#[derive(CubeType)]
pub struct PlaneStep {
    /// The accumulator's window at the step.
    pub sum: Tile,
    /// The lhs's window at the step, read as the sum contracts it.
    pub lhs: Tile,
    /// The rhs's window at the step, read as the sum contracts it.
    pub rhs: Tile,
}

#[cube]
impl PlaneStep {
    /// The step at `step` of a plane contracting `a · b` into `sum`, each factor read as `reads`
    /// says.
    ///
    /// # Assumptions
    ///
    /// - `step` lies inside the regions `sum`, `a` and `b` cover.
    pub fn new(
        step: &Region,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
    ) -> PlaneStep {
        let sum = sum.at(step);
        let rhs = MatmulRead::leaf(&sum, &b.at(step), reads.rhs);
        let lhs = MatmulRead::leaf(&sum, &a.at(step), reads.lhs);
        PlaneStep { sum, lhs, rhs }
    }
}
