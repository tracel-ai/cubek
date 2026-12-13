use crate::attention::{D, DV, G, Q, S};
use crate::attention_backward::base::{BoundProduct, HeldProduct};
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::unit::{
    UnitRegistersBlock, UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// Keys of one key head a unit owns whole: for each head of the group, a step of queries at a
/// time, their scores held keys first, the probabilities read back from each query's logsumexp,
/// the gradient against the scores, and the keys' and the values' gradients summed over every
/// step of every head, all in its registers.
///
/// Its four multiplications are the shared unit microkernel's: the score, `key · queryᵀ`, its keys
/// by the step's queries through the whole head dim; the gradient against the probabilities,
/// `value · out_gradientᵀ`, the same block through the whole value dim; the values' gradient,
/// `probabilities · out_gradient`, its keys by the whole value dim through the step's queries; and
/// the keys' gradient, `score_gradient · query`, its keys by the whole head dim through them. It
/// asks nothing of the hardware.
///
/// # Guarantees
///
/// - [`key_gradient`](Self::key_gradient) writes both gradients whole, never adding into what the
///   tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKeyGradientMicrokernel {
    /// The score's block: keys by a step's queries, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The block of the gradient against the probabilities: the score's, the whole value dim deep.
    #[cube(comptime)]
    score_gradient: UnitRegistersMatmulMicrokernel,
    /// The values' gradient's block: keys by the whole value dim, a step's queries deep.
    #[cube(comptime)]
    value_gradient: UnitRegistersMatmulMicrokernel,
    /// The keys' gradient's block: keys by the whole head dim, a step's queries deep.
    #[cube(comptime)]
    key_gradient: UnitRegistersMatmulMicrokernel,
}

/// The keys a unit owns, and the queries one step of its walk scores them against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKeyGradientMicrokernelSettings {
    pub seq_kv: NonZeroUsize,
    pub seq_q: NonZeroUsize,
}

impl UnitKeyGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::new(1, 8);

    /// The default, then two keys a unit against eight queries, and a key a unit against four and
    /// sixteen.
    pub const LISTED: [Self; 4] = [
        Self::DEFAULT,
        Self::new(2, 8),
        Self::new(1, 4),
        Self::new(1, 16),
    ];

    /// `keys` keys a unit against `queries` queries a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(keys: usize, queries: usize) -> Self {
        Self {
            seq_kv: NonZeroUsize::new(keys).unwrap(),
            seq_q: NonZeroUsize::new(queries).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "keys={} queries={}", self.seq_kv, self.seq_q)
    }
}

#[cube]
impl UnitKeyGradientMicrokernel {
    /// One unit's keys of one key head:
    /// `value_gradient = Σ_{g, q} probabilities · out_gradient` and
    /// `key_gradient = scale · Σ_{g, q} probabilities ⊙ (value · out_gradientᵀ − delta) · query`,
    /// the scores held keys first, summed in `EA`, the probabilities read back from each query's
    /// `logsumexp`. Each head of the group walks its steps of queries from `first_step` on: the
    /// queries before it see none of the unit's keys. Run by one unit alone, which reads every
    /// input tile and writes both gradients; no barrier.
    ///
    /// # Assumptions
    ///
    /// - `keys` is the unit's region of a partitioning holding [`tiling`](Self::tiling) below its
    ///   units, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a query past the edge
    ///   reads zero and is masked there.
    /// - `first_step` is the first step of queries that sees any of the unit's keys.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float>(
        &self,
        keys: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        delta: &Tile,
        bias: &Tile,
        first_step: usize,
        scale: EA,
    ) {
        microkernel::unit_key_gradient::<EA>(
            keys,
            key_gradient,
            value_gradient,
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            first_step,
            scale,
            comptime!(UnitKeyGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                value_gradient: self.value_gradient,
                key_gradient: self.key_gradient,
            }),
        )
    }
}

impl UnitKeyGradientMicrokernel {
    /// The levels inside one unit's keys, which a routine states the rest of the partitioning
    /// around: one step of queries of one head against the keys, the whole head and value dims,
    /// walked through all of `Q`, and that walk through every head of the group. Below a step
    /// lies a walk through `D`, one step of the whole head dim, inside which every multiplication
    /// contracts its block.
    pub fn tiling(&self) -> Levels {
        tiling(self.score.block(), self.score_gradient.block())
    }

    /// Keys a unit owns.
    pub fn seq_kv(&self) -> usize {
        self.score.block().rows.get()
    }

    /// Queries one step scores the keys against.
    pub fn seq_q(&self) -> usize {
        self.score.block().columns.get()
    }
}

impl UnitKeyGradientMicrokernel {
    /// Its four multiplications, each bound as the walk binds it: the score reads the keys and the
    /// query, the gradient against the probabilities the values and the output's gradient, the
    /// values' gradient the output's gradient, writing the values' gradient, and the keys'
    /// gradient the query, writing the keys' gradient.
    fn products(&self) -> [BoundProduct<UnitRegistersMatmulMicrokernel>; 4] {
        use AttentionBackwardOperand as Operand;
        [
            BoundProduct {
                microkernel: self.score,
                lhs: Some(Operand::Key),
                rhs: Some(Operand::Query),
                out: None,
            },
            BoundProduct {
                microkernel: self.score_gradient,
                lhs: Some(Operand::Value),
                rhs: Some(Operand::OutGradient),
                out: None,
            },
            BoundProduct {
                microkernel: self.value_gradient,
                lhs: None,
                rhs: Some(Operand::OutGradient),
                out: Some(Operand::ValueGradient),
            },
            BoundProduct {
                microkernel: self.key_gradient,
                lhs: None,
                rhs: Some(Operand::Query),
                out: Some(Operand::KeyGradient),
            },
        ]
    }

    /// Its four multiplications on `item`, which a unit holds at once.
    fn held(
        &self,
        item: &AttentionBackwardWorkItem,
    ) -> [HeldProduct<UnitRegistersMatmulMicrokernel>; 4] {
        [
            (self.score, item.score(S)),
            (self.score_gradient, item.score_gradient(S)),
            (self.value_gradient, item.value_gradient(item.sum)),
            (self.key_gradient, item.key_gradient(item.sum)),
        ]
        .map(|(microkernel, item)| HeldProduct { microkernel, item })
    }
}

/// Its keys and queries.
impl core::fmt::Display for UnitKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "keys={} queries={}", self.seq_kv(), self.seq_q())
    }
}

impl Microkernel for UnitKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = UnitKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware";

    /// Its listed settings ([`UnitKeyGradientMicrokernelSettings::LISTED`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::LISTED.into()
    }

    /// An item with a head and a value dim, each of whose products the shared unit microkernel
    /// serves.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        admits(item)
    }

    /// The shared unit microkernel for each multiplication, at the blocks the settings and the
    /// dims the item holds size. It asks nothing of the hardware, so every device runs it.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let multiplications = item.dims().ok().and_then(|[head, value]| {
            let block = |columns, depth| UnitRegistersMatmulMicrokernelSettings {
                rows: settings.seq_kv,
                columns,
                depth,
            };
            let best =
                |product, block| UnitRegistersMatmulMicrokernel::best(hw, &product, &block).ok();
            let queries = settings.seq_q;
            Some(Self {
                score: best(item.score(S), block(queries, head))?,
                score_gradient: best(item.score_gradient(S), block(queries, value))?,
                value_gradient: best(item.value_gradient(item.sum), block(value, queries))?,
                key_gradient: best(item.key_gradient(item.sum), block(head, queries))?,
            })
        });
        multiplications.into_iter()
    }

    /// Each multiplication's own, on the operands it binds; it writes the values' gradient along
    /// `DV` and the keys' along `D`. The logsumexp and the dot products are read a value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        vectorization.restate(BoundProduct::requirements(&self.products()), Some);
        vectorization.restate(AttentionBackwardOperand::key_rows(), Some);
    }

    /// The unit holds the four blocks at once: each block's registers, from the shared unit
    /// microkernel's count. Its steps' reads are its routine's to count, which places its units.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = HeldProduct::unit_work(&self.held(item));
    }
}

/// [`UnitKeyGradientMicrokernel::admits`]: a head and a value dim, and each product the shared
/// unit microkernel admits.
fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
    item.dims()?;
    UnitRegistersMatmulMicrokernel::admits(&item.score(S))?;
    UnitRegistersMatmulMicrokernel::admits(&item.score_gradient(S))?;
    UnitRegistersMatmulMicrokernel::admits(&item.value_gradient(item.sum))?;
    UnitRegistersMatmulMicrokernel::admits(&item.key_gradient(item.sum))
}

/// A unit's keys against a step of queries, sized by the score's and the score gradient's
/// blocks, walked through `D`, `Q` and `G`.
fn tiling(score: UnitRegistersBlock, score_gradient: UnitRegistersBlock) -> Levels {
    Levels::leaf(&[
        (S, score.rows.get()),
        (G, 1),
        (Q, score.columns.get()),
        (D, score.depth.get()),
        (DV, score_gradient.depth.get()),
    ])
    .walk_every(&[D])
    .walk_every(&[Q])
    .walk_every(&[G])
}
