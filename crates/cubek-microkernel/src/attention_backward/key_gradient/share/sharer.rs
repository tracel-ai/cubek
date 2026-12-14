use super::QueryGradientAdder;
use crate::attention::{D, Q, S};
use crate::attention_backward::base::{contract_held, scale_rows};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubecl::tile::stage::FragmentLoads;
use cubecl::tile::{Level, Region, Scratch, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// What shares a walk owned by keys out into the query's gradient beside its own gradients:
/// `scale · score_gradient · key` for each stage's queries, into a sum every cube that sees those
/// queries adds into.
///
/// The cube's planes split its keys. A cube reading its score through windows has each plane
/// contract its own keys for every query of the stage, and the planes meet in shared memory
/// ([`QueryGradientAdder`]). A cube holding its score in fragments leaves the score's gradient
/// of every plane in one window, and each plane contracts all the cube's keys for its own rows of
/// the stage's queries, so no two planes add into the same rows ([`share_rows`](Self::share_rows)).
///
/// # Assumptions
///
/// - Its scratch is resolved on its product's instruction: none where the instruction drains
///   without bouncing its cells.
#[derive(CubeType, Clone)]
pub struct QueryGradientSharer {
    sum: Tile,
    /// The product's fragments: a stage's queries by the whole head dim, walking the plane's keys;
    /// or, by rows, a plane's rows of them, walking the cube's keys.
    #[cube(comptime)]
    product: PlaneFragmentMatmulMicrokernel,
    /// What a part bounces through as it is scaled, where its instruction drains by bouncing.
    #[cube(comptime)]
    scratch: Scratch,
}

#[cube]
impl QueryGradientSharer {
    /// A sharer adding into `sum` on `product`, each part bouncing through `scratch`.
    pub fn new(
        sum: &Tile,
        #[comptime] product: PlaneFragmentMatmulMicrokernel,
        #[comptime] scratch: Scratch,
    ) -> QueryGradientSharer {
        QueryGradientSharer {
            sum: sum.clone(),
            product,
            scratch,
        }
    }

    /// Every plane's rows of `stage`'s query gradient (`share_rows`), between
    /// two meetings of the cube: once every plane has left its part of the score's gradient in
    /// `score_gradient`, and once all have read it, before any plane writes the window again.
    ///
    /// # Guarantees
    ///
    /// - Every unit of the cube reaches both meetings, whatever its plane's rows.
    #[allow(clippy::too_many_arguments)]
    pub fn share_stage<EA: Float>(
        &self,
        stage: &Region,
        score_gradient: &Tile,
        key: &Tile,
        scale: EA,
        #[comptime] planes: usize,
        #[comptime] rows: usize,
        #[comptime] fragments: FragmentLoads,
    ) {
        sync_cube();

        for plane in stage {
            self.share_rows::<EA>(
                stage,
                &plane,
                score_gradient,
                key,
                scale,
                planes,
                rows,
                fragments,
            );
        }

        sync_cube();
    }

    /// The adder of `stage`'s share, whose planes each add theirs.
    pub fn open<EA: Float>(&self, stage: &Region) -> QueryGradientAdder<EA> {
        QueryGradientAdder::<EA>::new(
            &self.sum.at(stage),
            stage,
            comptime!(self.product),
            comptime!(self.scratch),
        )
    }
}

#[cube]
impl QueryGradientSharer {
    /// `plane`'s rows of `stage`'s query gradient, `planes` planes sharing the stage's `rows`
    /// queries: `score_gradient · key` contracted over all the cube's keys, `score_gradient` the
    /// window every plane left its part of the score's gradient in and `key` the cube's staged
    /// keys, scaled by `scale` and added into the sum.
    #[allow(clippy::too_many_arguments)]
    fn share_rows<EA: Float>(
        &self,
        stage: &Region,
        plane: &Region,
        score_gradient: &Tile,
        key: &Tile,
        scale: EA,
        #[comptime] planes: usize,
        #[comptime] rows: usize,
        #[comptime] fragments: FragmentLoads,
    ) {
        // The planes split the stage's part in a grid of the product's own shape: its rows along
        // the stage's queries, its columns along the head dim, the plane's place in it its place
        // along the keys.
        let product = comptime!(self.product);
        let [(_, m), (_, n), _] = product.instruction().shape();
        let grid = comptime!(product.grid());
        let (share, columns) = comptime!((grid.along_m.get() * m, grid.along_n.get() * n));

        let sum = self.sum.at(stage);
        let along_columns = comptime!(sum.space().extent(D) / columns);

        comptime!(assert!(
            rows == planes / along_columns * share,
            "QueryGradientSharer::share_rows: {planes} planes split {rows} rows by {share} and the \
             head dim by {columns}"
        ));

        let at = plane.coord(S);
        let (row, column) = (at / along_columns, at % along_columns);
        let (own, run) = comptime!((Level::every(&[(Q, share)]), Level::every(&[(D, columns)])));
        let sum = sum.at(&sum.over(&own).region(row));
        let sum = sum.at(&sum.over(&run).region(column));
        let score_gradient = score_gradient.at(&score_gradient.over(&own).region(row));

        // The part is the plane's own, on the product's grid with no planes above it.
        let levels = comptime!(product.tile_levels(&[]));
        let part = contract_held::<EA>(
            &score_gradient,
            &key.at(&key.over(&run).region(column)),
            comptime!(sum.space()),
            levels.clone(),
            fragments,
        );

        scale_rows::<EA>(&part, scale, share);
        // The window on the part's grid is the plane's part of the sum: drained at the depth the
        // part sits.
        part.drained_into(&sum.with_levels(1usize, levels));
    }
}
