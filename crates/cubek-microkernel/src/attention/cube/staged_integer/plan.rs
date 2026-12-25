use super::rounding::{CODES_PER_WORD, VALUES_PER_SCALE};
use super::settings::CubeStagedIntegerAttentionMicrokernelSettings;
use crate::attention::cube::CubePlaneLayout;
use crate::attention::{AttentionOperand, AttentionWorkItem, D, DV, G, Q, S};
use cubecl::ir::ElemType;
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::{Dimension, Level, Levels, Space, StageStorage};
use cubek_std::microkernel::StageLayout;
use cubek_std::{Hardware, UNIT_REGISTERS};

/// Words of codes a unit rounds, and reads back, at once: 128 bits.
pub const LINE_WORDS: usize = 4;

/// Values a line of codes packs.
const LINE_CODES: usize = LINE_WORDS * CODES_PER_WORD;

/// Lines of codes one scale rounds.
pub const LINES_PER_SCALE: usize = VALUES_PER_SCALE / LINE_CODES;

/// A block of a key's codes, rounded under one scale.
const BLOCK: Dimension = Dimension(7);

/// What a cube scoring rounded keys resolves to, from which its levels, its stages and its width
/// requirements follow.
///
/// Every unit owns one row of its plane, whose codes it holds and whose softmax it takes: the units
/// that own the same row, where a plane holds fewer rows than units, each take their turn of a
/// stage's keys. The output is summed another way: the value dim is cut into parts, and a unit sums
/// its part of a few rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerAttentionPlan {
    /// Its planes, each holding rows of one head.
    pub layout: CubePlaneLayout,
    pub unit_count: usize,
    /// Rows a unit sums a part of.
    pub unit_row_count: usize,
    /// Parts the value dim is cut into.
    pub part_count: usize,
    /// Keys a unit scores at once.
    pub scored_key_count: usize,
    /// Keys whose values a unit sums at once.
    pub summed_key_count: usize,
    pub stage_key_count: usize,
    pub head_dim_count: usize,
    pub value_dim_count: usize,
    /// Values one line of a stage of values holds.
    pub value_line_count: usize,
    pub query: ElemType,
    /// The element the keys are read in.
    pub key: ElemType,
    /// Whether the keys are stored in 8 bits, decoded as they are read.
    pub decodes_keys: bool,
    /// The element a stage holds the values in.
    pub staged_value: ElemType,
    /// Whether the values are stored in 8 bits, decoded by their stages' fill.
    pub decodes_values: bool,
    /// The element the output is written in.
    pub written: ElemType,
}

impl CubeStagedIntegerAttentionPlan {
    /// `settings` for `item` on planes as wide as `hw`'s, then the same on half as many planes, down
    /// to one; none where `hw` commits to no width.
    pub fn halving_planes(
        hw: &Hardware,
        settings: &CubeStagedIntegerAttentionMicrokernelSettings,
        item: &AttentionWorkItem,
    ) -> impl Iterator<Item = Self> {
        let halved = |planes: &usize| (*planes > 1).then_some(planes / 2);
        core::iter::successors(Some(settings.planes.get()), halved)
            .filter_map(|planes| Self::new(hw, settings, item, planes))
    }

    /// `settings` for `item` on cubes of `planes` planes; none where the units share the rows, the
    /// keys or the values unevenly, or hold too few registers for theirs.
    fn new(
        hw: &Hardware,
        settings: &CubeStagedIntegerAttentionMicrokernelSettings,
        item: &AttentionWorkItem,
        planes: usize,
    ) -> Option<Self> {
        let unit_count = hw.plane_dim().ok()? as usize;
        let values = settings.summed_values.get();
        let part_count = item.val_dim / values;
        let unit_row_count = settings.summed_rows.get().min(part_count);
        let owned_key_count = settings
            .stage_keys
            .get()
            .checked_div(part_count.checked_div(unit_row_count)?)?;
        let served = served(item).elements;
        let plan = Self {
            layout: CubePlaneLayout::sharing_group(planes, item.group),
            unit_count,
            unit_row_count,
            part_count,
            scored_key_count: settings.scored_keys.get().min(owned_key_count),
            summed_key_count: settings.summed_keys.min(settings.stage_keys).get(),
            stage_key_count: settings.stage_keys.get(),
            head_dim_count: item.head_dim,
            value_dim_count: item.val_dim,
            value_line_count: values.min(hw.vector_ceiling(served.value)),
            query: served.query,
            key: served.key,
            decodes_keys: is_decoded(item.elements.key),
            staged_value: served.value,
            decodes_values: is_decoded(item.elements.value),
            written: item.elements.out,
        };
        let served = plan.deals_rows_evenly()
            && plan.deals_dims_evenly()
            && plan.rounds_keys_evenly()
            && plan.registers_per_unit() <= UNIT_REGISTERS;
        served.then_some(plan)
    }

    /// Its levels inside one stage, innermost first: a line of the rows' parts for each unit of a
    /// plane, the rows and the lines one unit takes over every key, and the planes.
    pub fn tiling(&self) -> Levels {
        let values = self.value_line_count;
        Levels::leaf(&[(G, 1), (Q, 1), (S, 1), (D, LINE_CODES), (DV, values)])
            .units(&[(DV, self.part_count), (Q, self.team_count())])
            .walk(&[
                (Q, self.unit_row_count),
                (S, self.stage_key_count),
                (D, self.key_lines()),
                (DV, self.value_lines_of_part()),
            ])
            .planes(&self.planes())
    }

    /// The levels a cube deals its units the lines of a stage's keys by, the planes' first: the
    /// units of one key side by side.
    pub fn rounding_levels(&self) -> Vec<Level> {
        let keys = self.keys_a_plane_rounds_at_once();
        let planes = self.layout.planes();
        Levels::leaf(&[(S, 1), (D, LINE_CODES)])
            .units(&[(S, keys), (D, self.key_lines())])
            .walk(&[(S, self.stage_key_count / (planes * keys))])
            .planes(&[(S, planes)])
            .build()
    }

    /// The bits of a unit's lane that tell the units rounding one block of a key apart.
    pub fn rounding_bits(&self) -> usize {
        LINES_PER_SCALE - 1
    }

    /// The levels a unit walks the row it owns by, its plane's level first: its turn of the keys of
    /// a stage, a step of the ones it scores at once after another, then the head dim, `line` of its
    /// cells at once.
    pub fn owned_row_levels(&self, head_dim: usize, line: usize) -> Vec<Level> {
        Levels::leaf(&[(S, 1), (Q, 1), (D, line)])
            .walk(&[(D, head_dim / line)])
            .units(&[(S, self.owner_count()), (Q, self.plane_row_count())])
            .walk(&[(S, self.scored_key_count)])
            .walk(&[(S, self.score_step_count())])
            .planes(&self.planes())
            .build()
    }

    /// The levels that deal the units of a plane the scores of a stage, its plane's level first: one
    /// each of the first keys, then of the next ones.
    pub fn owned_score_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(S, 1), (Q, 1)])
            .units(&[(S, self.owner_count()), (Q, self.plane_row_count())])
            .walk(&[(S, self.owned_key_count())])
            .planes(&self.planes())
            .build()
    }

    /// The levels a unit reads its part of a stage's values by, its plane's level first: a step of
    /// the keys it sums at once, a key, then its lines.
    pub fn value_levels(&self) -> Vec<Level> {
        Levels::leaf(&[
            (Q, self.unit_row_count),
            (S, 1),
            (DV, self.value_line_count),
        ])
        .units(&[(DV, self.part_count), (Q, self.team_count())])
        .walk(&[(DV, self.value_lines_of_part())])
        .walk(&[(S, self.summed_key_count)])
        .walk(&[(S, self.stage_key_count / self.summed_key_count)])
        .planes(&self.planes())
        .build()
    }

    /// The levels a unit writes its sum by, its plane's level first: a line of each of its rows.
    pub fn output_levels(&self) -> Vec<Level> {
        Levels::leaf(&[(Q, 1), (DV, self.value_line_count)])
            .walk(&[(Q, self.unit_row_count)])
            .units(&[(DV, self.part_count), (Q, self.team_count())])
            .walk(&[(DV, self.value_lines_of_part())])
            .planes(&self.planes())
            .build()
    }

    /// Query positions of one head a cube's box holds.
    pub fn query_count(&self) -> usize {
        self.plane_row_count() * self.layout.planes_along_queries
    }

    /// Units of a plane that sum the same part, each of rows of its own.
    pub fn team_count(&self) -> usize {
        self.unit_count / self.part_count
    }

    pub fn plane_row_count(&self) -> usize {
        self.team_count() * self.unit_row_count
    }

    /// Units that own the same row, each for its turn of the keys.
    pub fn owner_count(&self) -> usize {
        self.unit_count / self.plane_row_count()
    }

    /// Keys of a stage a unit owns its row for.
    pub fn owned_key_count(&self) -> usize {
        self.stage_key_count / self.owner_count()
    }

    /// Steps of the keys it scores at once a unit takes a stage in.
    pub fn score_step_count(&self) -> usize {
        self.owned_key_count() / self.scored_key_count
    }

    /// The bits of a unit's lane that tell the owners of one row apart.
    pub fn owner_bits(&self) -> usize {
        (self.owner_count() - 1) * self.plane_row_count()
    }

    /// Lines of codes one key takes.
    pub fn key_lines(&self) -> usize {
        self.head_dim_count / LINE_CODES
    }

    /// Words of codes one key takes.
    pub fn key_words(&self) -> usize {
        self.head_dim_count / CODES_PER_WORD
    }

    /// Blocks of codes one key takes, each under a scale of its own.
    pub fn block_count(&self) -> usize {
        self.head_dim_count / VALUES_PER_SCALE
    }

    /// Values of the output's row one unit sums.
    pub fn value_part_count(&self) -> usize {
        self.value_dim_count / self.part_count
    }

    /// Lines of the value dim one part holds, a part count apart in a row.
    pub fn value_lines_of_part(&self) -> usize {
        self.value_part_count() / self.value_line_count
    }

    pub fn planes(&self) -> [(Dimension, usize); 2] {
        [
            (G, self.layout.heads),
            (Q, self.layout.planes_along_queries),
        ]
    }

    /// The box one plane takes of one stage, a key as many cells along `D` as `head_dim`.
    pub fn plane_space(&self, head_dim: usize) -> Space {
        Space::new(&[
            (G, 1),
            (Q, self.plane_row_count()),
            (S, self.stage_key_count),
            (D, head_dim),
            (DV, self.value_dim_count),
        ])
    }

    /// The codes of one stage of keys, `D` counted in words.
    pub fn code_space(&self) -> Space {
        Space::new(&[(S, self.stage_key_count), (D, self.key_words())])
    }

    /// The scales of one stage of keys, a key's side by side.
    pub fn key_scale_space(&self) -> Space {
        Space::new(&[(S, self.stage_key_count), (BLOCK, self.block_count())])
    }

    /// The scores of every plane of its box over one stage, a key's rows side by side.
    pub fn score_space(&self) -> Space {
        Space::new(&[
            (G, self.layout.heads),
            (S, self.stage_key_count),
            (Q, self.query_count()),
        ])
    }

    /// A block for each plane, so that the keys its units write at once lie on banks of their own.
    pub fn score_storage(&self) -> StageStorage {
        StageLayout::Blocks.storage(
            &self.score_space(),
            vec![
                (G, 1),
                (S, self.stage_key_count),
                (Q, self.plane_row_count()),
            ],
        )
    }

    /// The width requirements of its accesses. A fill that decodes the values lands each apart, so it
    /// reads runs as long as the dim; one that copies lands the lines it read, which a unit reads
    /// whole.
    pub fn requirements(&self) -> [VectorRequirement<AttentionOperand>; 4] {
        let key = match self.decodes_keys {
            true => CODES_PER_WORD,
            false => LINE_CODES,
        };
        let value = match self.decodes_values {
            true => self.value_dim_count,
            false => self.value_line_count,
        };
        [
            (AttentionOperand::Query, LINE_CODES),
            (AttentionOperand::Key, key),
            (AttentionOperand::Value, value),
            (AttentionOperand::Out, self.value_line_count),
        ]
        .map(|(operand, elements)| VectorRequirement::Access { operand, elements })
    }

    /// Bytes of shared memory one cube holds.
    pub fn shared_memory(&self) -> usize {
        let word = size_of::<u32>();
        let rows = self.plane_row_count() * self.layout.planes();
        self.stage_key_count
            * (self.head_dim_count
                + self.block_count() * word
                + self.value_dim_count * self.staged_value.size()
                + rows * word)
    }

    /// Bytes one cube writes into shared memory a stage: the codes and the scales, the values, and
    /// each score then its probability.
    pub fn stage_writes(&self) -> u64 {
        let score_count = self.stage_key_count * self.plane_row_count() * self.layout.planes();
        (self.shared_memory() + score_count * size_of::<f32>()) as u64
    }

    /// Bytes one unit reads from shared memory a stage: the codes and the scales of the keys it
    /// scores, their scores, and the probabilities and the values of every key.
    pub fn unit_stage_reads(&self) -> u64 {
        let word = size_of::<u32>();
        let score = self.head_dim_count + (self.block_count() + 1) * word;
        let value = self.unit_row_count * word + self.value_part_count() * self.staged_value.size();
        (self.owned_key_count() * score + self.stage_key_count * value) as u64
    }

    /// 32-bit registers one unit keeps its work in: the codes of its row with their scales and its
    /// part of the output, held across the walk, beside the scores of its row with a line of a key,
    /// or the probabilities and the values of a step.
    pub fn registers_per_unit(&self) -> u32 {
        let (rows, values) = (self.unit_row_count, self.value_part_count());
        let held = self.key_words() + self.block_count() + rows * values;
        let score = (self.scored_key_count * (LINE_WORDS + 1)).max(self.owned_key_count());
        let value = self.summed_key_count * (rows + values);
        (held + score.max(value)) as u32
    }
}

impl CubeStagedIntegerAttentionPlan {
    /// Whether every row of a plane has as many owners, each with whole steps of its keys to score.
    fn deals_rows_evenly(&self) -> bool {
        let counts = [
            self.unit_count,
            self.part_count,
            self.unit_row_count,
            self.stage_key_count,
        ];
        counts.iter().all(|count| count.is_power_of_two())
            && self.part_count <= self.unit_count
            && self.owned_key_count() > 0
    }

    /// Whether the units of a plane hold whole lines of a key, and whole parts of a value.
    fn deals_dims_evenly(&self) -> bool {
        self.head_dim_count.is_multiple_of(VALUES_PER_SCALE)
            && self.key_lines() > 0
            && self.unit_count.is_multiple_of(self.key_lines())
            && self.value_part_count() * self.part_count == self.value_dim_count
    }

    /// Whether its planes round as many keys of a stage as each other.
    fn rounds_keys_evenly(&self) -> bool {
        let planes = self.layout.planes();
        self.stage_key_count
            .is_multiple_of(planes * self.keys_a_plane_rounds_at_once())
    }

    fn keys_a_plane_rounds_at_once(&self) -> usize {
        self.unit_count / self.key_lines()
    }
}

impl core::fmt::Display for CubeStagedIntegerAttentionPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "row={}w value={}x{} summed_keys={} units={}{} stage_keys={}",
            self.key_words(),
            self.unit_row_count,
            self.value_part_count(),
            self.summed_key_count,
            self.unit_count,
            self.layout,
            self.stage_key_count,
        )
    }
}

/// `item` as its cubes read it: a side of the cache stored in 8 bits in the element the scores are
/// summed in, decoded as it is loaded.
pub fn served(item: &AttentionWorkItem) -> AttentionWorkItem {
    let mut served = *item;
    let read = |stored: ElemType| match is_decoded(stored) {
        true => item.sum,
        false => stored,
    };
    served.elements.key = read(item.elements.key);
    served.elements.value = read(item.elements.value);
    served
}

fn is_decoded(stored: ElemType) -> bool {
    stored.size_bits() < u16::BITS as usize
}
