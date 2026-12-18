//! The optional score-table launch arguments ([`ScoreTablesLaunch`]) bound beside attention scores
//! and forwarded into `KernelOperands` (`in4` mask and `in5` distance bias).

use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::TileTensor;

/// The optional mask and distance bias launch arguments read per score cell.
pub struct ScoreTablesLaunch {
    /// Which keys each query does not see, `[b, kv, g, q, s]`.
    pub mask: ComptimeOptionArgs<TileTensor<'static>>,
    /// What each seen score takes by its key's distance before its query,
    /// `[b, kv, g, q, extent]`.
    pub distance_bias: ComptimeOptionArgs<TileTensor<'static>>,
}

impl ScoreTablesLaunch {
    /// Packs the optional `mask` and `distance_bias` launch arguments.
    pub fn new(
        mask: ComptimeOptionArgs<TileTensor<'static>>,
        distance_bias: ComptimeOptionArgs<TileTensor<'static>>,
    ) -> Self {
        Self {
            mask,
            distance_bias,
        }
    }
}
