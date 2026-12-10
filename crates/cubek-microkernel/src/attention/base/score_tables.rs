use cubecl::tile::Tile;
use cubecl::{self as cubecl, prelude::*};

/// The tables a launch reads a cell of per score, each cut to its partitioning where the launch
/// binds one ([`VisibleKeys::new`](crate::attention::VisibleKeys::new)).
#[derive(CubeType, Clone)]
pub struct ScoreTables {
    /// Which keys each query does not see, over `[B, KV, G, Q, S]`: a key whose cell is not zero
    /// is hidden.
    pub mask: ComptimeOption<Tile>,
    /// What each seen score takes by its key's distance before its query, over `[B, KV, G, Q, S]`
    /// with the distance along `S` ([`DistanceBias`](crate::attention::DistanceBias)).
    pub distance_bias: ComptimeOption<Tile>,
}
