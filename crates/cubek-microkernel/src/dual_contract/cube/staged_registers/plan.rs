use super::settings::CubeStagedRegistersDualContractMicrokernelSettings;
use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::{
    D, DV, DualContractCacheKind, DualContractOperand, DualContractWorkItem, G, Q, S,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// What a cube staging for its units' registers resolves to, from which its levels, its stages, its
/// windows and its width requirements follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersDualContractPlan {
    /// Its planes, each holding rows of one head.
    pub layout: CubePlaneLayout,
    /// Values of the head dim a unit reads at once of each row and each key it scores.
    pub score_depth: usize,
    /// Values one line of a stage of keys, or of the staged query, holds.
    pub score_line_count: usize,
    /// Keys a unit reads at once of each row's probabilities while it sums its values.
    pub value_depth: usize,
    /// Values one line of a decoded stage holds.
    pub value_line_count: usize,
    /// Units of a plane, and the rows it holds.
    pub unit_count: usize,
    pub units_along_keys: usize,
    pub units_along_values: usize,
    pub stage_key_count: usize,
    pub head_dim_count: usize,
    pub value_dim_count: usize,
    pub pipelining: Pipelining,
    pub stage_layout: StageLayout,
    /// Whether its stages' fill decodes the keys.
    pub decodes_keys: bool,
    /// Whether its stages' fill decodes the values.
    pub decodes_values: bool,
    /// The element a stage's fill decodes into.
    pub decoded: ElemType,
    /// The element the query is staged in.
    pub staged_query: ElemType,
    /// The element a stage holds the keys in.
    pub staged_key: ElemType,
    /// The element a stage holds the values in.
    pub staged_value: ElemType,
    /// The element the output is written in.
    pub written: ElemType,
}

impl CubeStagedRegistersDualContractPlan {
    /// `settings` for `item`, each split of a dimension narrowed to one that divides it; none for
    /// an item with no head or value dim, which has nothing to contract.
    pub fn new(
        hw: &Hardware,
        settings: &CubeStagedRegistersDualContractMicrokernelSettings,
        item: &DualContractWorkItem,
    ) -> Option<Self> {
        let head_dim = NonZeroUsize::new(item.head_dim)?;
        let value_dim = NonZeroUsize::new(item.val_dim)?;
        let units_along = |asked: NonZeroUsize, extent: NonZeroUsize| {
            common_divisor(common_divisor(asked, extent), settings.units)
        };
        let score_depth = common_divisor(settings.score_depth, head_dim);
        let served = served(item);
        let units_along_values = units_along(settings.units_along_values, value_dim);
        let unit_values = NonZeroUsize::new(item.val_dim / units_along_values)?;
        let widest = |element| NonZeroUsize::new(hw.vector_ceiling(element));
        Some(Self {
            layout: CubePlaneLayout::new(
                settings.heads,
                settings.planes_along_queries,
                NonZeroUsize::MIN,
            )
            .within_group(item.group),
            score_depth: score_depth.get(),
            score_line_count: common_divisor(score_depth, widest(served.elements.rhs0)?).get(),
            value_depth: common_divisor(settings.value_depth, settings.stage_keys).get(),
            value_line_count: common_divisor(unit_values, widest(served.elements.rhs1)?).get(),
            unit_count: settings.units.get(),
            units_along_keys: units_along(settings.units_along_keys, settings.stage_keys).get(),
            units_along_values: units_along_values.get(),
            stage_key_count: settings.stage_keys.get(),
            head_dim_count: item.head_dim,
            value_dim_count: item.val_dim,
            pipelining: settings.pipelining,
            stage_layout: settings.layout,
            decodes_keys: decodes(item, item.elements.rhs0),
            decodes_values: decodes(item, item.elements.rhs1),
            decoded: decoded(item),
            staged_query: item.elements.lhs,
            staged_key: staged(item, item.elements.rhs0),
            staged_value: staged(item, item.elements.rhs1),
            written: item.elements.out,
        })
    }

    /// It, then it with half as many heads, down to one.
    pub fn halving_heads(self) -> impl Iterator<Item = Self> {
        core::iter::successors(Some(self), |plan| {
            let heads = plan.layout.heads / 2;
            (heads > 0).then_some(Self {
                layout: CubePlaneLayout {
                    heads,
                    ..plan.layout
                },
                ..*plan
            })
        })
    }

    /// Query positions of one head a cube's box holds.
    pub fn query_count(&self) -> usize {
        self.unit_count * self.layout.planes_along_queries
    }

    /// Its levels inside one stage, innermost first: a cell for each unit of a plane, the cells of
    /// a unit's block of the score, the values each product reads its stage by, and the planes. The
    /// units lie inside the cells of a block, so a plane deals them rows and keys in turns: what it
    /// reads at once is neighbours in the stage, on banks of their own.
    pub fn tiling(&self) -> Levels {
        let (depth, values) = (self.score_line_count, self.value_line_count);
        self.score_block(&[(G, 1), (D, depth), (DV, values)])
            .walk(&[
                (D, self.head_dim_count / depth),
                (DV, self.value_dim_count / values),
            ])
            .planes(&self.planes())
    }

    /// The levels a plane scores one stage by, its own level first.
    pub fn score_levels(&self) -> Vec<Level> {
        self.score_block(&[(D, self.score_depth)])
            .walk(&[(D, self.head_dim_count / self.score_depth)])
            .planes(&self.planes())
            .build()
    }

    /// The levels a unit writes its block of the scores by, its plane's level first.
    pub fn score_block_levels(&self) -> Vec<Level> {
        self.score_block(&[]).planes(&self.planes()).build()
    }

    /// The levels a plane sums one stage's values by, its own level first.
    pub fn value_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(Q, 1), (S, self.value_depth), (DV, self.unit_value_count())])
            .units(&self.value_units())
            .walk(&[(Q, self.units_along_values)])
            .walk(&[(S, self.stage_key_count / self.value_depth)])
            .planes(&self.planes())
            .build()
    }

    /// The levels a unit walks the rows it sums by, its plane's level first.
    pub fn summed_row_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(Q, 1), (DV, self.unit_value_count())])
            .units(&self.value_units())
            .walk(&[(Q, self.units_along_values)])
            .planes(&self.planes())
            .build()
    }

    /// The levels a unit writes the cells of its sum by, its plane's level first.
    pub fn output_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(Q, 1), (DV, 1)])
            .walk(&[(DV, self.unit_value_count())])
            .units(&self.value_units())
            .walk(&[(Q, self.units_along_values)])
            .planes(&self.planes())
            .build()
    }

    /// The levels a plane deals its rows to its units by, one each, its own level first.
    pub fn owned_row_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(Q, 1)])
            .units(&[(Q, self.unit_count)])
            .planes(&self.planes())
            .build()
    }

    /// The box one plane takes of one stage.
    pub fn plane_space(&self) -> Space {
        Space::new(&[
            (G, 1),
            (Q, self.unit_count),
            (S, self.stage_key_count),
            (D, self.head_dim_count),
            (DV, self.value_dim_count),
        ])
    }

    /// Values of the output's row one unit sums.
    pub fn unit_value_count(&self) -> usize {
        self.value_dim_count / self.units_along_values
    }

    /// Cells of the output one unit sums.
    pub fn unit_sum_count(&self) -> usize {
        self.units_along_values * self.unit_value_count()
    }

    /// Keys of a stage one unit scores.
    pub fn unit_key_count(&self) -> usize {
        self.stage_key_count / self.units_along_keys
    }

    /// Scores one unit computes of a stage.
    pub fn unit_score_count(&self) -> usize {
        self.units_along_keys * self.unit_key_count()
    }

    /// The scores of every head of its box over one stage, a row's keys side by side: the unit that
    /// takes a row's softmax reads one run, and the padding of the rows sets the runs of the units
    /// that read at once on banks of their own.
    pub fn score_space(&self) -> Space {
        Space::new(&[
            (G, self.layout.heads),
            (Q, self.query_count()),
            (S, self.stage_key_count),
        ])
    }

    /// The storage a stage over `stage`, the query or the scores, is held in.
    pub fn storage(&self, stage: &Space) -> StageStorage {
        self.stage_layout.storage(stage, stage.extents().collect())
    }

    /// The width requirements of its accesses. A fill that decodes lands each value apart, in lines
    /// as wide as a cell reads, so it reads runs as long as the dim; one that copies lands the lines
    /// it read, which a cell reads whole. Each cell drains one value.
    pub fn requirements(&self) -> [VectorRequirement<DualContractOperand>; 4] {
        let copied = |decoded: bool, dim: usize, cell: usize| match decoded {
            true => dim,
            false => cell,
        };
        [
            (DualContractOperand::Lhs, self.score_line_count),
            (
                DualContractOperand::Rhs0,
                copied(
                    self.decodes_keys,
                    self.head_dim_count,
                    self.score_line_count,
                ),
            ),
            (
                DualContractOperand::Rhs1,
                copied(
                    self.decodes_values,
                    self.value_dim_count,
                    self.value_line_count,
                ),
            ),
            (DualContractOperand::Out, 1),
        ]
        .map(|(operand, elements)| VectorRequirement::Access { operand, elements })
    }

    /// 32-bit registers one unit keeps its work in: its block of the output, held across the walk,
    /// beside the larger of its block of the scores with a step of its rows and keys, and a step of
    /// its rows' probabilities with their keys' values.
    pub fn registers_per_unit(&self) -> u32 {
        let (rows, keys) = (self.units_along_keys, self.unit_key_count());
        let score = self.unit_score_count() + (rows + keys) * self.score_depth;
        let value = (self.units_along_values + self.unit_value_count()) * self.value_depth;
        (self.unit_sum_count() + score.max(value)) as u32
    }
}

impl CubeStagedRegistersDualContractPlan {
    /// A cell of the score for each unit, `beside` it the dimensions it does not span, and the
    /// cells of a unit's block.
    fn score_block(&self, beside: &[(Dimension, usize)]) -> Levels {
        let cell: Vec<_> = [(S, 1), (Q, 1)]
            .into_iter()
            .chain(beside.iter().copied())
            .collect();
        Levels::leaf(&cell)
            .units(&[
                (S, self.units_along_keys),
                (Q, self.unit_count / self.units_along_keys),
            ])
            .walk(&[(S, self.unit_key_count()), (Q, self.units_along_keys)])
    }

    /// Its planes along the heads and the queries.
    fn planes(&self) -> [(Dimension, usize); 2] {
        [
            (G, self.layout.heads),
            (Q, self.layout.planes_along_queries),
        ]
    }

    /// The units of a plane over the rows and the values they sum.
    fn value_units(&self) -> [(Dimension, usize); 2] {
        [
            (Q, self.unit_count / self.units_along_values),
            (DV, self.units_along_values),
        ]
    }
}

impl core::fmt::Display for CubeStagedRegistersDualContractPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "score={}x{}x{} value={}x{} units={}{} stage_keys={} stages={}{}",
            self.units_along_keys,
            self.unit_key_count(),
            self.score_depth,
            self.units_along_values,
            self.unit_value_count(),
            self.unit_count,
            self.layout,
            self.stage_key_count,
            self.pipelining.stage_count(),
            self.stage_layout,
        )
    }
}

/// `item` as its units read it: a side of the cache narrower than the query, as `e4m3` codes beside
/// a 16-bit query, in the query's element, which the stages' fill decodes it into once a cube.
pub fn served(item: &DualContractWorkItem) -> DualContractWorkItem {
    let mut served = *item;
    let read = |stored: ElemType| match stored.size_bits() < item.elements.lhs.size_bits() {
        true => item.elements.lhs,
        false => stored,
    };
    served.elements.rhs0 = read(item.elements.rhs0);
    served.elements.rhs1 = read(item.elements.rhs1);
    served
}

/// Whether the fill of `item`'s stages decodes a side of the cache stored in `stored`: out of a
/// packed cache's words, or into the wider element it is served in.
fn decodes(item: &DualContractWorkItem, stored: ElemType) -> bool {
    item.cache == DualContractCacheKind::Packed
        || stored.size_bits() < item.elements.lhs.size_bits()
}

/// The element `item`'s stages hold a side of the cache stored in `stored` in.
fn staged(item: &DualContractWorkItem, stored: ElemType) -> ElemType {
    match decodes(item, stored) {
        true => decoded(item),
        false => stored,
    }
}

/// The element the fill of `item`'s stages decodes into: the query's, or `f32` beside an 8-bit
/// query, which holds no decoded value exactly.
fn decoded(item: &DualContractWorkItem) -> ElemType {
    match item.elements.lhs.size_bits() > u8::BITS as usize {
        true => item.elements.lhs,
        false => ElemType::Float(FloatKind::F32),
    }
}

fn common_divisor(left: NonZeroUsize, right: NonZeroUsize) -> NonZeroUsize {
    match NonZeroUsize::new(left.get() % right) {
        None => right,
        Some(rest) => common_divisor(right, rest),
    }
}
