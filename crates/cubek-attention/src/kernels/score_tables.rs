//! The tables a launch reads beside its scores ([`ScoreTables`]).

use cubecl::tile::{Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::dual_contract::VisibleSteps;
use cubek_std::band::BandVisibility as AttentionVisibility;

/// The tables read a cell a score, where a launch binds them, which decide the keys a query sees
/// and what their scores take.
#[derive(CubeType, CubeLaunch)]
pub struct ScoreTables {
    /// Which keys each query does not see, `[b, kv, g, q, s]`.
    pub mask: ComptimeOption<TileTensor<'static>>,
    /// What each seen score takes by its key's distance before its query,
    /// `[b, kv, g, q, extent]`.
    pub distance_bias: ComptimeOption<TileTensor<'static>>,
}

#[cube]
impl ScoreTables {
    /// The tables' tiles under `partitioning`.
    pub fn tile(&self, partitioning: &Partitioning) -> ScoreTiles {
        let mask = self.mask.as_ref().map(|mask| mask.tile(partitioning));
        let distance_bias = self
            .distance_bias
            .as_ref()
            .map(|table| table.tile(partitioning));

        ScoreTiles {
            mask,
            distance_bias,
        }
    }
}

/// [`ScoreTables`] as a kernel reads them.
#[derive(CubeType)]
pub struct ScoreTiles {
    /// [`ScoreTables::mask`].
    pub mask: ComptimeOption<Tile>,
    /// [`ScoreTables::distance_bias`].
    pub distance_bias: ComptimeOption<Tile>,
}

#[cube]
impl ScoreTiles {
    /// The keys `owner`'s queries see ([`VisibleSteps::new`]) under these tables.
    pub fn visible_keys(
        &self,
        len: &Tensor<u32>,
        query_ends: &ComptimeOption<&Tensor<u32>>,
        owner: &Region,
        queries: u32,
        keys: u32,
        #[comptime] visibility: AttentionVisibility,
    ) -> VisibleSteps {
        VisibleSteps::new(
            len, query_ends, owner, queries, keys, &self.mask, visibility,
        )
        .with_distance_bias(&self.distance_bias)
    }
}
