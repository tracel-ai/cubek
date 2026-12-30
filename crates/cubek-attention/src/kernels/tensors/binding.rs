use cubecl::prelude::{ComptimeOptionArgs, TensorArg};
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::{Launcher, TileTensor, TileTensorLaunch};
use cubek_std::routine::Breakable;

/// What a schedule that stages its keys rests on: a packed cache whose keys carry the QJL fix-up
/// reaches no such schedule.
const A_STAGE_IS_ONE_TILE: &str = "a stage of keys should be one tile, and a fix-up is a second";

/// A packed cache bound for a launch.
pub struct PackedCacheBinding {
    pub key: TileTensorLaunch,
    pub value: TileTensorLaunch,
    pub fixup: Option<TileTensorLaunch>,
}

/// The arguments of one launch, its operands bound under its launcher. Not `Debug`: the tile DSL's
/// `Launcher` is not.
pub struct AttentionBinding {
    pub launcher: Launcher,
    /// The query, `[b, kv, g, q, d]`.
    pub query: TileTensorLaunch,
    /// The keys and the values.
    pub cache: AttentionCacheBinding,
    /// The output, `[b, kv, g, q, dv]`.
    pub out: Bound,
    /// Each query's logsumexp, `[b, kv, g, q]`, where the tensors ask for it.
    pub logsumexp: Option<TileTensorLaunch>,
    /// Optional external mask tile over `[B, KV, G, Q, S]`.
    pub mask: ComptimeOptionArgs<TileTensor<'static>>,
    /// Optional distance-bias tile over `[B, KV, G, Q, S]`.
    pub distance_bias: ComptimeOptionArgs<TileTensor<'static>>,
    /// The attended length of each sequence.
    pub lengths: TensorArg,
    /// Where every sequence's queries lie end to end, their cumulative counts, one a sequence.
    pub query_ends: Option<TensorArg>,
    /// How far past its position each query sees, where the tensors say: `[b or 1, q]`, or
    /// `[1, Σ q_b]` for queries end to end.
    pub lookahead: Option<TensorArg>,
    /// The queries a sequence has, or, where they lie end to end, all of them: what caps their
    /// ends.
    pub query_count: u32,
    /// The scale each dot product takes before the softmax: a launch argument, no part of the
    /// problem a schedule plans.
    pub scale: f32,
}

/// How a launch's keys and values are bound.
#[expect(
    clippy::large_enum_variant,
    reason = "one per launch, consumed by its dispatch"
)]
pub enum AttentionCacheBinding {
    /// As tiles, under the launcher.
    Tiles {
        key: TileTensorLaunch,
        value: TileTensorLaunch,
    },
    /// As a packed cache's tiles, which the kernel decodes as it reads them.
    Packed(PackedCacheBinding),
}

impl AttentionCacheBinding {
    /// The keys' and the values' tiles, as a stage that decodes what it is filled from reads
    /// them: a packed cache's are its words, read through its codebooks under its norms.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] for a packed cache whose keys carry the QJL fix-up, a second tile no
    /// single stage of keys holds: a schedule that reads tiles declines it in preparation.
    pub fn into_tiles(self) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
        match self {
            Self::Tiles { key, value } => Ok((key, value)),
            Self::Packed(PackedCacheBinding {
                key,
                value,
                fixup: None,
            }) => Ok((key, value)),
            Self::Packed(_) => Result::broken(A_STAGE_IS_ONE_TILE),
        }
    }
}
