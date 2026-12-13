mod microkernel;

use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionWorkItem, CacheOrder, D, DV, G, Q, S,
};
use crate::matmul::unit::{UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings};
use crate::matmul::{MatmulMicrokernel, MatmulOperand, MatmulWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Levels, Region, Space, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Rows of one head a unit owns whole: their scores against a step of keys, the softmax of every
/// row, and their outputs over the whole value dim, all in its registers while it walks the keys.
///
/// Its two multiplications are the shared unit microkernel's: the score, `query · keyᵀ`, a block
/// of its rows by the step's keys contracting the whole head dim, and the value,
/// `probabilities · value`, a block of its rows by the whole value dim contracting the step's
/// keys. It asks nothing of the hardware, so it is its rows, its keys a step and those two blocks.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitAttentionMicrokernel {
    #[cube(comptime)]
    seq_q: usize,
    #[cube(comptime)]
    seq_kv: usize,
    /// The score's block: rows by a step's keys, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The value's block: rows by the whole value dim, a step's keys deep.
    #[cube(comptime)]
    value: UnitRegistersMatmulMicrokernel,
}

/// The query rows a unit owns, and the keys one step of its walk scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitAttentionMicrokernelSettings {
    pub seq_q: NonZeroUsize,
    pub seq_kv: NonZeroUsize,
}

impl UnitAttentionMicrokernelSettings {
    pub const DEFAULT: Self = Self::new(1, 8);

    /// `rows` rows a unit against `keys` keys a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(rows: usize, keys: usize) -> Self {
        Self {
            seq_q: NonZeroUsize::new(rows).unwrap(),
            seq_kv: NonZeroUsize::new(keys).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "rows={} keys={}", self.seq_q, self.seq_kv)
    }
}

#[cube]
impl UnitAttentionMicrokernel {
    /// One unit's rows of one head: `out = softmax(query · keyᵀ · scale + bias) · value`, summed
    /// in `EA` over the first `steps` steps of the rows' walk through `S`, and each row's
    /// logsumexp written where the caller asks for it. Run by one unit alone, which issues no
    /// barrier.
    ///
    /// `rows` is the region the unit owns, its walk the steps of keys; `out`, `logsumexp`,
    /// `query`, `key`, `value` and `bias` are windowed to it, the bias read at each score's own
    /// coordinates.
    ///
    /// # Assumptions
    ///
    /// - The tiles span this microkernel's [`step_tiling`](Self::step_tiling) on every step, and
    ///   `steps` is at most the walk's.
    ///
    /// # Guarantees
    ///
    /// - Writes every cell of `out`, and of `logsumexp` where it is given, and no other.
    #[allow(clippy::too_many_arguments)]
    pub fn attention<EA: Float>(
        &self,
        rows: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &Tile,
        steps: usize,
        scale: EA,
    ) {
        microkernel::unit_attention_microkernel::<EA>(
            rows, out, logsumexp, query, key, value, bias, steps, scale, self.score, self.value,
        )
    }
}

impl UnitAttentionMicrokernel {
    /// Query rows a unit owns.
    pub fn seq_q(&self) -> usize {
        self.seq_q
    }

    /// The levels inside one unit's rows, which a routine states the rest of the partitioning
    /// around: its [`step_tiling`](Self::step_tiling), walked through all of `S`.
    pub fn tiling(&self) -> Levels {
        self.step_tiling().walk_every(&[S])
    }

    /// The levels inside one unit's rows of one step: a step of keys against the rows of one head,
    /// the whole head and value dims. Below it lies the score's walk through `D`, one step of the
    /// whole head dim, inside which both multiplications contract their blocks.
    pub fn step_tiling(&self) -> Levels {
        Levels::leaf(&[
            (Q, self.seq_q),
            (G, 1),
            (S, self.seq_kv()),
            (D, self.head_dim()),
            (DV, self.val_dim()),
        ])
        .walk_every(&[D])
    }

    /// Keys one step scores.
    pub fn seq_kv(&self) -> usize {
        self.seq_kv
    }
}

impl UnitAttentionMicrokernel {
    /// 32-bit registers one unit keeps the softmax's running max and sum of every row in, beside
    /// both multiplications' blocks.
    fn softmax_registers(&self, item: &AttentionWorkItem) -> u32 {
        (2 * self.seq_q * item.sum.size()).div_ceil(4) as u32
    }

    /// The head dim a row of the query spans: the score's depth.
    fn head_dim(&self) -> usize {
        self.score.block().depth.get()
    }

    /// The value dim a row of the output spans: the value's columns.
    fn val_dim(&self) -> usize {
        self.value.block().columns.get()
    }

    /// The score as the shared microkernel is handed it: summed into a register block.
    fn score_item(item: &AttentionWorkItem) -> MatmulWorkItem {
        item.score(item.sum)
    }

    /// The value as the shared microkernel is handed it: out of the score's register block.
    fn value_item(item: &AttentionWorkItem) -> MatmulWorkItem {
        item.value(item.sum)
    }
}

/// Its rows and keys.
impl core::fmt::Display for UnitAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "rows={} keys={}", self.seq_q, self.seq_kv)
    }
}

impl Microkernel for UnitAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = UnitAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware, and computes \
         in its operands' one element";

    /// The default, then two rows a unit against eight keys, and a row a unit against four and
    /// sixteen.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        [(1, 8), (2, 8), (1, 4), (1, 16)]
            .map(|(rows, keys)| Self::Settings::new(rows, keys))
            .into()
    }

    /// The shared unit microkernel for each multiplication, at the blocks the settings and the
    /// dims the item holds size. It asks nothing of the hardware, so every device runs it; an item
    /// with no head or value dim has nothing to contract.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let dims = NonZeroUsize::new(item.head_dim)
            .zip(NonZeroUsize::new(item.val_dim))
            .filter(|_| item.in_one_element());
        let multiplications = dims.and_then(|(head, value)| {
            let score = UnitRegistersMatmulMicrokernelSettings {
                rows: settings.seq_q,
                columns: settings.seq_kv,
                depth: head,
            };
            let value = UnitRegistersMatmulMicrokernelSettings {
                rows: settings.seq_q,
                columns: value,
                depth: settings.seq_kv,
            };
            let score = UnitRegistersMatmulMicrokernel::best(hw, &Self::score_item(item), &score);
            let value = UnitRegistersMatmulMicrokernel::best(hw, &Self::value_item(item), &value);
            score.ok().zip(value.ok())
        });
        multiplications
            .map(|(score, value)| Self {
                seq_q: settings.seq_q.get(),
                seq_kv: settings.seq_kv.get(),
                score,
                value,
            })
            .into_iter()
    }

    /// Each multiplication's own, on the operands it binds: the score reads the query and the keys
    /// along `D`, where the keys lie contiguous, summing a line of each into every score; the
    /// value reads the values along `DV` and writes the output along `DV`, lining its block with
    /// both. The score's block, a value a cell, is the value's lhs, read in registers.
    fn vectorize(&self, _cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        let mut score = Vectorization::new();
        self.score.vectorize(&(), &mut score);
        vectorization.restate(score, |operand| match operand {
            MatmulOperand::Lhs => Some(AttentionOperand::Query),
            MatmulOperand::Rhs => Some(AttentionOperand::Key),
            MatmulOperand::Out => None,
        });
        let mut value = Vectorization::new();
        self.value.vectorize(&(), &mut value);
        vectorization.restate(value, |operand| match operand {
            MatmulOperand::Lhs => None,
            MatmulOperand::Rhs => Some(AttentionOperand::Value),
            MatmulOperand::Out => Some(AttentionOperand::Out),
        });
    }

    /// Each multiplication's shared microkernel sets the work of its block; the unit holds both
    /// blocks at once, beside the softmax's state of every row. Its steps' reads are its routine's
    /// to count, which places its units.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        _cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.score
            .estimate(&Self::score_item(item), &(), planes, estimate);
        let score = estimate.work.take();
        self.value
            .estimate(&Self::value_item(item), &(), planes, estimate);
        let softmax = UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.softmax_registers(item),
        };
        estimate.work = score
            .zip(estimate.work)
            .map(|(score, value)| score.beside(value).beside(softmax));
    }
}

impl AttentionMicrokernel for UnitAttentionMicrokernel {
    /// The keys in the lines its score's register blocks read them in, the values as they are
    /// stored.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder {
            key: self.score.statement().orders.rhs.into(),
            ..CacheOrder::AS_STORED
        }
    }
}
