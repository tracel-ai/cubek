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

/// Queries of one head a unit owns whole: their dot product of the output with its gradient, then,
/// a step of keys at a time, their scores against the step's keys, the probabilities read back
/// from each query's logsumexp, the gradient against the scores, and the query's gradient summed
/// over the walk, all in its registers.
///
/// Its three multiplications are the shared unit microkernel's: the score, `query · keyᵀ`, its
/// queries by the step's keys through the whole head dim; the gradient against the probabilities,
/// `out_gradient · valueᵀ`, the same block through the whole value dim; and the query's gradient,
/// `score_gradient · key`, its queries by the whole head dim through the step's keys. It asks
/// nothing of the hardware.
///
/// # Guarantees
///
/// - [`query_gradient`](Self::query_gradient) writes the dot products and the query's gradient
///   whole, never adding into what the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitQueryGradientMicrokernel {
    /// The score's block: queries by a step's keys, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The block of the gradient against the probabilities: the score's, the whole value dim deep.
    #[cube(comptime)]
    score_gradient: UnitRegistersMatmulMicrokernel,
    /// The query gradient's block: queries by the whole head dim, a step's keys deep.
    #[cube(comptime)]
    query_gradient: UnitRegistersMatmulMicrokernel,
}

/// The queries a unit owns, and the keys one step of its walk scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitQueryGradientMicrokernelSettings {
    pub seq_q: NonZeroUsize,
    pub seq_kv: NonZeroUsize,
}

impl UnitQueryGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::new(1, 8);

    /// The default, then two queries a unit against eight keys, and a query a unit against four
    /// and sixteen.
    pub const LISTED: [Self; 4] = [
        Self::DEFAULT,
        Self::new(2, 8),
        Self::new(1, 4),
        Self::new(1, 16),
    ];

    /// `queries` queries a unit against `keys` keys a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(queries: usize, keys: usize) -> Self {
        Self {
            seq_q: NonZeroUsize::new(queries).unwrap(),
            seq_kv: NonZeroUsize::new(keys).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitQueryGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries={} keys={}", self.seq_q, self.seq_kv)
    }
}

#[cube]
impl UnitQueryGradientMicrokernel {
    /// One unit's queries of one head: `delta = Σ_dv out_gradient · out`, then
    /// `query_gradient = scale · Σ_s probabilities ⊙ (out_gradient · valueᵀ − delta) · key` over
    /// the first `steps` steps of the queries' walk through `S`, summed in `EA`, the
    /// probabilities read back from each query's `logsumexp`. Run by one unit alone, which reads
    /// every input tile and writes `delta` and `query_gradient`; no barrier.
    ///
    /// # Assumptions
    ///
    /// - `queries` is the unit's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its units, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a key past the edge reads
    ///   zero and is masked there.
    /// - `logsumexp` is the forward's, and a row whose every key is masked holds its minimum.
    #[allow(clippy::too_many_arguments)]
    pub fn query_gradient<EA: Float>(
        &self,
        queries: &Region,
        query_gradient: &Tile,
        delta: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        bias: &Tile,
        steps: usize,
        scale: EA,
    ) {
        microkernel::unit_query_gradient::<EA>(
            queries,
            query_gradient,
            delta,
            query,
            key,
            value,
            out,
            out_gradient,
            logsumexp,
            bias,
            steps,
            scale,
            comptime!(UnitQueryGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                query_gradient: self.query_gradient,
            }),
        )
    }
}

impl UnitQueryGradientMicrokernel {
    /// The levels inside one unit's queries, which a routine states the rest of the partitioning
    /// around: one step of keys against the queries of one head, the whole head and value dims,
    /// walked through all of `S`. Below a step lies a walk through `D`, one step of the whole
    /// head dim, inside which every multiplication contracts its block.
    pub fn tiling(&self) -> Levels {
        tiling(self.score.block(), self.score_gradient.block())
    }

    /// Queries a unit owns.
    pub fn seq_q(&self) -> usize {
        self.score.block().rows.get()
    }

    /// Keys one step scores.
    pub fn seq_kv(&self) -> usize {
        self.score.block().columns.get()
    }
}

impl UnitQueryGradientMicrokernel {
    /// Its three multiplications, each bound as the walk binds it: the score reads the query and
    /// the keys, the gradient against the probabilities the output's gradient and the values, and
    /// the query's gradient the keys, writing the query's gradient.
    fn products(&self) -> [BoundProduct<UnitRegistersMatmulMicrokernel>; 3] {
        use AttentionBackwardOperand as Operand;
        [
            BoundProduct {
                microkernel: self.score,
                lhs: Some(Operand::Query),
                rhs: Some(Operand::Key),
                out: None,
            },
            BoundProduct {
                microkernel: self.score_gradient,
                lhs: Some(Operand::OutGradient),
                rhs: Some(Operand::Value),
                out: None,
            },
            BoundProduct {
                microkernel: self.query_gradient,
                lhs: None,
                rhs: Some(Operand::Key),
                out: Some(Operand::QueryGradient),
            },
        ]
    }

    /// Its three multiplications on `item`, which a unit holds at once.
    fn held(
        &self,
        item: &AttentionBackwardWorkItem,
    ) -> [HeldProduct<UnitRegistersMatmulMicrokernel>; 3] {
        [
            (self.score, item.score(Q)),
            (self.score_gradient, item.score_gradient(Q)),
            (self.query_gradient, item.query_gradient(item.sum)),
        ]
        .map(|(microkernel, item)| HeldProduct { microkernel, item })
    }
}

/// Its queries and keys.
impl core::fmt::Display for UnitQueryGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries={} keys={}", self.seq_q(), self.seq_kv())
    }
}

impl Microkernel for UnitQueryGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = UnitQueryGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware";

    /// Its listed settings ([`UnitQueryGradientMicrokernelSettings::LISTED`]).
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
                rows: settings.seq_q,
                columns,
                depth,
            };
            let best =
                |product, block| UnitRegistersMatmulMicrokernel::best(hw, &product, &block).ok();
            Some(Self {
                score: best(item.score(Q), block(settings.seq_kv, head))?,
                score_gradient: best(item.score_gradient(Q), block(settings.seq_kv, value))?,
                query_gradient: best(item.query_gradient(item.sum), block(head, settings.seq_kv))?,
            })
        });
        multiplications.into_iter()
    }

    /// Each multiplication's own, on the operands it binds; it writes the query's gradient along
    /// `D`. The dot product reads the output and its gradient a line of each at a time, so they
    /// share a width; the logsumexp and the dot products are read and written a value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        vectorization.restate(BoundProduct::requirements(&self.products()), Some);
        vectorization.restate(AttentionBackwardOperand::query_rows(), Some);
    }

    /// The unit holds the three blocks at once: each block's registers, from the shared unit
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

/// [`UnitQueryGradientMicrokernel::admits`]: a head and a value dim, and each product the shared
/// unit microkernel admits.
fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
    item.dims()?;
    UnitRegistersMatmulMicrokernel::admits(&item.score(Q))?;
    UnitRegistersMatmulMicrokernel::admits(&item.score_gradient(Q))?;
    UnitRegistersMatmulMicrokernel::admits(&item.query_gradient(item.sum))
}

/// A unit's queries against a step of keys, sized by the score's and the score gradient's
/// blocks, walked through `D` and `S`.
fn tiling(score: UnitRegistersBlock, score_gradient: UnitRegistersBlock) -> Levels {
    Levels::leaf(&[
        (Q, score.rows.get()),
        (G, 1),
        (S, score.columns.get()),
        (D, score.depth.get()),
        (DV, score_gradient.depth.get()),
    ])
    .walk_every(&[D])
    .walk_every(&[S])
}
