mod microkernel;

use crate::attention::unit::UnitAttentionMicrokernelSettings;
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionWorkItem, CacheOrder, D, DV, G, Q, S,
    StepRange,
};
use crate::matmul::unit::{UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings};
use crate::matmul::{MatmulMicrokernel, MatmulWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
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
    /// The score's block: rows by a step's keys, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The value's block: rows by the whole value dim, a step's keys deep.
    #[cube(comptime)]
    value: UnitRegistersMatmulMicrokernel,
}

#[cube]
impl UnitAttentionMicrokernel {
    /// One unit's rows of one head: `out = softmax(query · keyᵀ · scale + bias) · value`, summed
    /// in `EA` over `steps` of the rows' walk through `S`, and each row's logsumexp written where
    /// the caller asks for it. Run by one unit alone, which issues no barrier.
    ///
    /// `rows` is the region the unit owns, its walk the steps of keys; `out`, `logsumexp`,
    /// `query`, `key`, `value` and `bias` are windowed to it, the bias read at each score's own
    /// coordinates.
    ///
    /// # Assumptions
    ///
    /// - The tiles span one step of this microkernel's [`tiling`](Self::tiling) on every step,
    ///   and `steps.first_step + steps.step_count <= rows.walk().total()`.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds `softmax(query · keyᵀ · scale + bias) · value`
    ///   over the keys of `steps`, normalized, and its row of `logsumexp`, where it is given, the
    ///   log-sum-exp of those scores.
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
        steps: StepRange,
        scale: EA,
    ) {
        microkernel::unit_attention_microkernel::<EA>(
            rows, out, logsumexp, query, key, value, bias, steps, scale, self.score, self.value,
        )
    }
}

impl UnitAttentionMicrokernel {
    /// Query rows a unit owns: the score's rows.
    pub fn seq_q(&self) -> usize {
        self.score.block().rows.get()
    }

    /// The levels inside one unit's rows, which a routine states the rest of the partitioning
    /// around: the levels inside one step, a step of keys against the rows of one head over the
    /// whole head and value dims, walked through all of `S`.
    pub fn tiling(&self) -> Levels {
        self.step_tiling().walk_every(&[S])
    }

    /// Keys one step scores: the score's columns.
    pub fn seq_kv(&self) -> usize {
        self.score.block().columns.get()
    }
}

impl UnitAttentionMicrokernel {
    /// The levels inside one unit's rows of one step: a step of keys against the rows of one head,
    /// the whole head and value dims. Below it lies the score's walk through `D`, one step of the
    /// whole head dim, inside which both multiplications contract their blocks.
    pub(crate) fn step_tiling(&self) -> Levels {
        self.plan().step_tiling()
    }

    /// The settings it was resolved from.
    fn listed_as(&self) -> UnitAttentionMicrokernelSettings {
        let block = self.score.block();
        UnitAttentionMicrokernelSettings {
            seq_q: block.rows,
            seq_kv: block.columns,
        }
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

    /// What its host functions compute from its resolved values.
    fn plan(&self) -> UnitAttentionPlan<'_> {
        UnitAttentionPlan { unit: self }
    }
}

/// Its rows and keys.
impl core::fmt::Display for UnitAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.listed_as().fmt(f)
    }
}

impl Microkernel for UnitAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = UnitAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware, and computes \
         in its operands' one element";

    /// Mixed elements, else a shape the registers do not take: no device lacks anything.
    fn refusal(_hw: &Hardware, item: &AttentionWorkItem, settings: &Self::Settings) -> Decline {
        let why = Self::decline(settings);
        match item.in_one_element() {
            false => Decline::FormatUnserved { why },
            true => Decline::ShapeUnserved { why },
        }
    }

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
            .map(|(score, value)| Self { score, value })
            .into_iter()
    }

    /// Each multiplication's own, on the operands it binds: the score reads the query and the keys
    /// along `D`, where the keys lie contiguous, summing a line of each into every score; the
    /// value reads the values along `DV` and writes the output along `DV`, lining its block with
    /// both. The score's block, a value a cell, is the value's lhs, read in registers.
    fn vectorize(&self, _cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        AttentionOperand::restate_products(&self.score, &self.value, vectorization);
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
        self.plan().estimate(item, planes, estimate);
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

/// What the unit's host functions compute from its resolved values.
struct UnitAttentionPlan<'a> {
    pub unit: &'a UnitAttentionMicrokernel,
}

impl UnitAttentionPlan<'_> {
    /// [`UnitAttentionMicrokernel::step_tiling`].
    fn step_tiling(&self) -> Levels {
        let unit = self.unit;
        Levels::leaf(&[
            (Q, unit.seq_q()),
            (G, 1),
            (S, unit.seq_kv()),
            (D, unit.head_dim()),
            (DV, unit.val_dim()),
        ])
        .walk_every(&[D])
    }

    /// [`Microkernel::estimate`] of the unit: each multiplication's shared microkernel's work,
    /// held beside the other's and the softmax's.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let unit = self.unit;
        let score_item = UnitAttentionMicrokernel::score_item(item);
        unit.score.estimate(&score_item, &(), planes, estimate);
        let score = estimate.work.take();
        let value_item = UnitAttentionMicrokernel::value_item(item);
        unit.value.estimate(&value_item, &(), planes, estimate);
        let softmax = UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.softmax_registers(item),
        };
        estimate.work = score
            .zip(estimate.work)
            .map(|(score, value)| score.beside(value).beside(softmax));
    }

    /// 32-bit registers one unit keeps the softmax's running max and sum of every row in, beside
    /// both multiplications' blocks.
    fn softmax_registers(&self, item: &AttentionWorkItem) -> u32 {
        (2 * self.unit.seq_q() * item.sum.size()).div_ceil(4) as u32
    }
}
