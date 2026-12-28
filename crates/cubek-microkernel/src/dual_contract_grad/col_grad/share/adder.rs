use crate::dual_contract::DV;
use crate::dual_contract_grad::base::scale_rows;
use crate::matmul::MatmulOperands;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubecl::tile::kind::PlanesOutput;
use cubecl::tile::stage::FragmentLoads;
use cubecl::tile::{Region, Scratch, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// What adds one stage's share into the query's gradient: its planes' products met in shared
/// memory where they split the stage's keys, so the cube adds into the sum once.
///
/// # Assumptions
///
/// - Its scratch is resolved on its product's instruction: none where the instruction drains
///   without bouncing its cells.
#[derive(CubeType)]
pub struct QueryGradientAdder<EA: Float> {
    sum: Tile,
    output: PlanesOutput<EA>,
    #[cube(comptime)]
    product: PlaneFragmentMatmulMicrokernel,
    #[cube(comptime)]
    scratch: Scratch,
}

#[cube]
impl<EA: Float> QueryGradientAdder<EA> {
    /// The adder into `sum`, the stage's window of it, meeting `stage`'s planes on `product`, each
    /// part bouncing through `scratch`.
    pub fn new(
        sum: &Tile,
        stage: &Region,
        #[comptime] product: PlaneFragmentMatmulMicrokernel,
        #[comptime] scratch: Scratch,
    ) -> QueryGradientAdder<EA> {
        QueryGradientAdder::<EA> {
            output: sum.planes_output::<EA>(stage),
            sum: sum.clone(),
            product,
            scratch,
        }
    }

    /// `plane`'s part: `score_gradient · key` contracted over its keys, its `rows` rows scaled by
    /// `scale`, drained into the meeting. Every plane of the cube adds its part.
    pub fn add(
        &self,
        plane: &Region,
        score_gradient: &Tile,
        key: &Tile,
        scale: EA,
        #[comptime] rows: usize,
        #[comptime] fragments: FragmentLoads,
    ) {
        let mut part = self
            .sum
            .at(plane)
            .accumulator::<EA>(score_gradient, key, Semiring::SumProd)
            .with_scratch(comptime!(self.scratch));
        part.zero();

        comptime!(self.product).runtime().matmul(
            plane,
            &part.clone(),
            &score_gradient.clone(),
            key,
            comptime!(Some(DV)),
            MatmulOperands::AS_BOUND,
            fragments,
        );

        scale_rows::<EA>(&part, scale, rows);
        self.output.drain(&part, plane);
    }

    /// The stage's sum added into the query's gradient, once every plane has added its part.
    pub fn write(&mut self) {
        self.output.write();
    }
}
