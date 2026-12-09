use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernelSettings, QueryHolder, ScoreHolder,
};
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionOperands, AttentionRead, AttentionWorkItem, B,
    CacheLines, CacheOrder, D, DV, G, KV, Q, S,
};
use crate::matmul::plane::{PlaneFragmentMicrokernel, PlaneFragmentMicrokernelSettings};
use crate::matmul::{MatmulDim, MatmulMicrokernel, MatmulOperand, MatmulWorkItem};
use cubecl::cmma::MatrixLayout;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, FragmentSource, Level, Levels, Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, StageLayout, UnitWork,
};

/// The rows of one head a plane owns: their scores against a stage of keys in the fragments
/// of a matrix instruction, the softmax taken where the plane keeps the score, and their outputs
/// over the whole value dim in fragments held across the walk.
///
/// Its two multiplications are the shared plane fragment microkernel's: the score, `query · keyᵀ`,
/// fragments of its rows by the stage's keys walking the head dim, and the value, `probabilities ·
/// value`, fragments of its rows by the value dim walking the stage's keys. The keys are the
/// columns of the one and the contracted dimension of the other, cut by the score's `n` in the one
/// and by the value's `k` in the other. Where the plane keeps the score between them is the score's
/// [`ScoreHolder`], which also says whether the two cuts are one grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentAttentionMicrokernel {
    pub settings: PlaneFragmentAttentionMicrokernelSettings,
    /// The elements its query and keys reach the score's instruction in and its values the
    /// value's ([`readings`](AttentionWorkItem::readings)): each as stored, or converted as its
    /// stage is filled.
    pub read: AttentionRead,
    /// The element a stage of its keys and values decodes into where one of them is converted:
    /// the values' read element where they are, else the score's.
    pub cache_stage: ElemType,
    /// The score's fragments: its rows by a stage's keys, walking the whole head dim.
    pub score: PlaneFragmentMicrokernel,
    /// The value's fragments: its rows by the whole value dim, walking a stage's keys.
    pub value: PlaneFragmentMicrokernel,
}

/// What a routine whose planes' rows merge with another holder's declines where a plane keeps its
/// score in fragments, each unit holding the state of its own rows.
pub const ROW_STATE_HELD_BY_UNIT: Decline = Decline::Unserved {
    why: "planes whose rows merge with another holder's read the score through their \
              windows: a score kept in fragments leaves each unit its own rows' state",
};

/// The bytes a row of a stage block spans at least, where the dim holds them: a cache line.
pub const BLOCK_ROW_BYTES: usize = 128;

/// The octaves of headroom a plane's softmax keeps at a 16-bit element or wider: `f16` reaches
/// `2^15`, one octave past a probability's largest.
const HALF_HEADROOM_OCTAVES: u32 = 14;

/// The octaves of headroom a plane's softmax keeps at `e4m3`, whose largest value is 448, `2^8.8`.
const E4M3_HEADROOM_OCTAVES: u32 = 8;

impl PlaneFragmentAttentionMicrokernel {
    /// Where the plane keeps the score: its settings', which the tile picked its instructions for.
    /// Kept in fragments, the score is the value's `A`, read in runs of its cells; windows
    /// decouple the two products.
    pub fn score_holder(&self) -> ScoreHolder {
        self.settings.score
    }

    /// Where the plane keeps its query across the walk: its settings', which `holds_query` says
    /// the plane can.
    pub fn query_holder(&self) -> QueryHolder {
        self.settings.query
    }

    /// Whether a plane keeps `item`'s query, read in `read`, in `holder`: registers load it from its
    /// values as they are stored, so not from a wide query bound as its words.
    fn holds_query(holder: QueryHolder, item: &AttentionWorkItem, read: AttentionRead) -> bool {
        let stored = item.elements.query;
        match holder {
            QueryHolder::Stage => true,
            QueryHolder::Registers => stored == read.score || stored.size() < 4,
        }
    }

    /// Whether a stage of `item`'s values, read in `read`, lies in `lines`. Along the keys it is
    /// filled by a stride over the buffer, a value at a time: values bound as their words to be
    /// decoded have none, where a word holds several.
    fn lays_values(lines: CacheLines, item: &AttentionWorkItem, read: AttentionRead) -> bool {
        let stored = item.elements.value;
        match lines {
            CacheLines::AsStored => true,
            CacheLines::AlongKeys => stored == read.value || stored.size() >= 4,
        }
    }

    /// The edge a fragment of the output spans along the value dim, which a drain writes at once.
    pub fn out_edge(&self) -> usize {
        self.value.leaf_extent(MatmulDim::N)
    }

    /// The score's own levels where the plane reads it through its windows, which its accumulator
    /// is placed in: the walker's level of planes, `planes` its counts, and below it the plane's
    /// score, its queries by the stage's keys by the whole head dim, which the tile cuts and walks.
    /// The counts are what index the accumulator's scratch, a window for every plane of the cube.
    pub fn score_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        Levels::leaf(&[
            (Q, self.score.tile_extent(Q)),
            (S, self.score.tile_extent(S)),
            (D, self.score.tile_extent(D)),
        ])
        .planes(planes)
        .build()
    }

    /// Octaves a row's scores may rise above its softmax's max before the max follows them
    /// ([`OnlineSoftmax::with_headroom`](cubecl::tile::ops::softmax::OnlineSoftmax::with_headroom)):
    /// the whole octaves below the largest value of the values' element, which the probabilities
    /// are cast to, are its to spend. An element not named here has none.
    pub fn softmax_headroom(&self) -> u32 {
        match self.read.value {
            ElemType::Float(
                FloatKind::F16 | FloatKind::BF16 | FloatKind::TF32 | FloatKind::F32,
            ) => HALF_HEADROOM_OCTAVES,
            ElemType::Float(FloatKind::E4M3) => E4M3_HEADROOM_OCTAVES,
            _ => 0,
        }
    }

    /// Octaves the softmax raises the probabilities by before they are cast to the values'
    /// element ([`OnlineSoftmax::with_raised_probabilities`](cubecl::tile::ops::softmax::OnlineSoftmax::with_raised_probabilities)).
    /// Many of a long row's probabilities fall under `e4m3`'s smallest value, `2^-9`: cast to zero
    /// while the softmax's sum still counts them, they would take their share of the output with
    /// them. At `e4m3` the whole headroom goes to raising them, so the max follows every rise. A
    /// 16-bit element reaches far further under 1, and its headroom is left for the max to lag.
    pub fn raised_probability_octaves(&self) -> u32 {
        match self.read.value {
            ElemType::Float(FloatKind::E4M3) => E4M3_HEADROOM_OCTAVES,
            _ => 0,
        }
    }

    /// 32-bit registers one unit keeps the softmax's running max and sum in, beside its share of
    /// both multiplications' fragments: at most every row's, which a window's state keeps.
    fn softmax_registers(&self, item: &AttentionWorkItem) -> u32 {
        (2 * self.seq_q() * item.sum.size()).div_ceil(4) as u32
    }

    /// 32-bit registers one unit keeps its part of the query in: a row of its head dim a lane's
    /// fragment holds, none where the query is staged.
    fn query_registers(&self, item: &AttentionWorkItem, units: usize) -> u32 {
        match self.query_holder() {
            QueryHolder::Stage => 0,
            QueryHolder::Registers => {
                let bytes = self.seq_q() * item.head_dim * self.read.score.size();
                bytes.div_ceil(units * 4) as u32
            }
        }
    }

    /// The score as the shared microkernel is handed it: summed into the plane's window.
    fn score_item(item: &AttentionWorkItem) -> MatmulWorkItem {
        item.score(item.sum)
    }

    /// The value as the shared microkernel is handed it: out of probabilities cast to the
    /// values' element, which its fragments load beside the values.
    fn value_item(item: &AttentionWorkItem) -> MatmulWorkItem {
        item.value(item.elements.value)
    }

    /// [`candidates`](Microkernel::candidates) with the operands read in `read`: for each place
    /// the plane may keep its score, the tile's picks for both products over the plane's tile.
    ///
    /// The plane's tile is its queries by a stage's keys, counted in the device's matrix unit for
    /// the score's operands, by the whole head dim, and its queries by the whole value dim. The tile
    /// picks each product's instruction from the sources its kernel opens the sum on, cuts the
    /// tile into its calls and walks the contracted dim in their steps: a score in windows is a
    /// sum drained there, from the query and the keys; a score in fragments a sum contracted
    /// again, which the value reads in runs of its cells as it lies
    /// ([`ScoreHolder::sum_pick`], [`ScoreHolder::reader_pick`]). Where the tile picks no product
    /// for a holder, the plane keeps its score nowhere else.
    fn reading(
        hw: &Hardware,
        item: &AttentionWorkItem,
        read: AttentionRead,
        settings: PlaneFragmentAttentionMicrokernelSettings,
    ) -> Vec<Self> {
        // A stage of the cache decodes a side that lies packed, or that it reads at another
        // element, as an `f32` read at tf32 or `e4m3` values read at `f16` are: its fragments load
        // the values it decodes, and the kernel opens its sums on them as decoded. Both sides
        // decoded are decoded to one element alike.
        if !Self::holds_query(settings.query, item, read)
            || !Self::lays_values(settings.value_lines, item, read)
        {
            return Vec::new();
        }
        let [keys, values] = item.stage_sources(read);
        if keys == FragmentSource::Decoded
            && values == FragmentSource::Decoded
            && read.score != read.value
        {
            return Vec::new();
        }
        let cache_stage = match values {
            FragmentSource::Decoded => read.value,
            _ => read.score,
        };
        let item = &item.read_as(read);
        let (score_item, value_item) = (Self::score_item(item), Self::value_item(item));
        let grid = PlaneFragmentMicrokernelSettings {
            along_m: settings.seq_q,
            along_n: settings.seq_kv,
            ..PlaneFragmentMicrokernelSettings::DEFAULT
        };
        let Some([queries, keys]) = PlaneFragmentMicrokernel::unit_tile(hw, &score_item, &grid)
        else {
            return Vec::new();
        };
        let score_tile = [queries, keys, item.head_dim];
        let value_tile = [queries, item.val_dim, keys];
        let holders: &[ScoreHolder] = match settings.score {
            ScoreHolder::Fragments => &[ScoreHolder::Fragments, ScoreHolder::Window],
            ScoreHolder::Window => &[ScoreHolder::Window],
        };
        holders
            .iter()
            .filter_map(|&holder| {
                let score = match settings.query {
                    QueryHolder::Stage => holder.sum_plane(hw, &score_item, grid, score_tile),
                    QueryHolder::Registers => {
                        holder.held_lhs_sum_plane(hw, &score_item, grid, score_tile)
                    }
                }?;
                let value = holder.rescaled_reader_plane(
                    hw,
                    &score,
                    &value_item,
                    values,
                    grid,
                    value_tile,
                )?;
                Some(Self {
                    settings: settings.held_in(holder),
                    read,
                    cache_stage,
                    score,
                    value,
                })
            })
            .collect()
    }
}

/// Its instruction and fragments.
impl core::fmt::Display for PlaneFragmentAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.score.instruction, self.settings)
    }
}

impl Microkernel for PlaneFragmentAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = PlaneFragmentAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the plane microkernel runs on a cmma instruction, or a 16-bit or \
         e4m3 manual mma whose accumulator the device lays out as its A operand, beside one a whole \
         number of its fragments deep that the plane's keys divide into, of the operands' element \
         summing in f32, \
         whose k divides the head dim and whose n divides the value dim and the stage's keys, on a \
         device that commits to one plane width";

    /// A star off the default: each other tile shape, the whole grid bounced at once, the score
    /// read through the windows, and the query held in registers.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![
            Self::Settings::DEFAULT,
            Self::Settings::fragments(1, 1),
            Self::Settings::fragments(4, 2),
            Self::Settings::fragments(2, 4),
            Self::Settings::WHOLE_GRID,
            Self::Settings::THROUGH_WINDOWS,
            Self::Settings::HELD_QUERY,
        ]
    }

    /// Its planes at each element the operands may be read in, the exact one first
    /// ([`readings`](AttentionWorkItem::readings)). Within one reading, a score kept in its
    /// fragments comes first where the settings ask for it, and through the windows where the
    /// tile picks nothing to keep it in; a score the settings read through the windows is read
    /// nowhere else.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let candidates: Vec<_> = item
            .readings()
            .flat_map(|read| {
                let mut reading = Self::reading(hw, item, read, *settings);
                reading.sort_by_key(|candidate| candidate.score_holder() != settings.score);
                reading
            })
            .collect();
        candidates.into_iter()
    }

    /// Each multiplication's own, on the operands it binds: the score's fragments read the query
    /// and the keys, the value's the values. Its windows of scores and probabilities are its own,
    /// and its drain writes a fragment's row of the output at a time, or a manual fragment's cells
    /// one at a time.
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

        vectorization.require(VectorRequirement::Access {
            operand: AttentionOperand::Out,
            elements: self.out_edge(),
        });

        // The value's sum drains in the lines the tile writes it in, along the output's rows.
        vectorization.require(
            self.value
                .cost
                .line_requirement(AttentionOperand::Out, MatrixLayout::RowMajor),
        );
    }

    /// Each multiplication's shared microkernel sets the work of its fragments; the plane's units
    /// hold both at once, beside the softmax's state of every row, on the matrix instruction both
    /// run. Its stages are its routine's to count.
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
            instruction: ArithmeticInstruction::Matrix,
            registers: self.softmax_registers(item) + self.query_registers(item, planes.width),
        };

        estimate.work = score
            .zip(estimate.work)
            .map(|(score, value)| score.beside(value).beside(softmax));
    }
}

impl AttentionMicrokernel for PlaneFragmentAttentionMicrokernel {
    /// The keys in the lines its score's instruction reads them in, the values in its settings'.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder {
            key: self.score.orders().rhs.into(),
            value: self.settings.value_lines,
        }
    }

    /// Its operands in the element its instruction reads them in, a query held in registers as it
    /// is stored: its planes cast it as they load it, where a staged one is converted ahead.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        let read = item.read_as(self.read);
        match self.query_holder() {
            QueryHolder::Stage => read,
            QueryHolder::Registers => AttentionWorkItem {
                elements: AttentionOperands {
                    query: item.elements.query,
                    ..read.elements
                },
                ..read
            },
        }
    }
}

/// What a cube holding it on its planes reads of it.
impl PlaneFragmentAttentionMicrokernel {
    /// What the routines whose cubes hold it are named after.
    pub const NAME: &'static str = "fragment";

    /// The element a stage of its query decodes into where the query is converted: the score's,
    /// as an `f16` query multiplied with `e4m3` keys on the FP8 instruction, or an `f32` one read
    /// at tf32, whose stage at `f32` would be fragments the device does not offer.
    pub fn decoded_query(&self) -> Option<ElemType> {
        Some(self.read.score)
    }

    /// The element a stage of its keys and values decodes into where either is converted
    /// ([`cache_stage`](Self::cache_stage)); one bound as stored is staged as it lies.
    pub fn decoded_stage(&self) -> Option<ElemType> {
        Some(self.cache_stage)
    }

    /// The tile one plane holds: its queries of one head, a stage's keys, and the
    /// head and value dims whole. The tile cuts each product's part of it into the calls of the
    /// instruction it picks and walks the dim each contracts: the score the head dim, the value
    /// the keys, a run of the score's cells a call where it keeps them. The shared microkernel
    /// steps the level below a stage, so the tile states one step there, and each product is one
    /// call a stage. The walk through `S` is its walker's: the plane routine's under each plane,
    /// the cube microkernel's above its planes.
    pub fn tiling(&self) -> Levels {
        Levels::leaf(&[
            (Q, self.score.tile_extent(Q)),
            (G, 1),
            (S, self.score.tile_extent(S)),
            (D, self.score.tile_extent(D)),
            (DV, self.value.tile_extent(DV)),
        ])
        .walk(&[(D, 1)])
    }

    /// Whether the value contracts a stage's keys in more than one call, a run of the score's
    /// cells each, where the plane keeps its score in fragments. Never where it reads the score
    /// through its windows.
    pub fn reads_keys_in_runs(&self) -> bool {
        match self.score_holder() {
            ScoreHolder::Fragments => self.value.leaf_extent(MatmulDim::K) < self.seq_kv(),
            ScoreHolder::Window => false,
        }
    }

    pub fn seq_q(&self) -> usize {
        self.value.tile_extent(Q)
    }

    pub fn seq_kv(&self) -> usize {
        self.value.tile_extent(S)
    }

    /// Its window of scores and of probabilities, and the fragments of its output the
    /// correction bounces through at once; none where it keeps the score in its fragments.
    pub fn window_bytes(&self, item: &AttentionWorkItem) -> usize {
        if self.score_holder() == ScoreHolder::Fragments {
            return 0;
        }

        let cells = self.seq_q() * self.seq_kv();
        let bounced = self
            .value
            .scratch_bytes(&Self::value_item(item), self.settings.scratch);
        cells * (item.sum.size() + item.elements.value.size()) + bounced
    }

    /// The tile one fragment of the score reads of the staged query: one batch, one head of keys
    /// and one of its queries, the score's rows by its depth along the head dim.
    pub fn query_tile(&self) -> Vec<(Dimension, usize)> {
        vec![
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, self.score.leaf_extent(MatmulDim::M)),
            (D, self.score.leaf_extent(MatmulDim::K)),
        ]
    }

    /// The block a stage of keys and values is laid out in: one batch and one head of keys, the
    /// keys' rows by the score's `n` and the value's `k`, whichever is longer, and along the head
    /// and value dims a run of the steps the score and the value take along them
    /// (`block_edge`).
    pub fn stage_tile(&self) -> Vec<(Dimension, usize)> {
        vec![
            (B, 1),
            (KV, 1),
            (
                S,
                self.score
                    .leaf_extent(MatmulDim::N)
                    .max(self.value.leaf_extent(MatmulDim::K)),
            ),
            (
                D,
                self.block_edge(
                    self.score.leaf_extent(MatmulDim::K),
                    self.score.tile_extent(D),
                    self.read.score,
                ),
            ),
            (
                DV,
                self.block_edge(self.out_edge(), self.value.tile_extent(DV), self.read.value),
            ),
        ]
    }

    /// A stage block's edge along a dim of `extent` its fragments take steps of `step` elements
    /// of `element` along: the fewest whole steps that cut the dim and whose row spans
    /// [`BLOCK_ROW_BYTES`], else the whole dim.
    /// A block one fragment wide holds a sliver of each source row, which the copy brings a few
    /// bytes at a time, splitting sectors and lines; a whole line a row is fetched in whole
    /// sectors, and a swizzle permutes its chunks within it. On an RTX PRO 6000, a 6016 by 8192
    /// causal `f16` prompt (32/8 heads, head dim 128) on eight planes a cube takes 2392 µs with
    /// 32-byte rows and 2047 µs with 128 on two-by-four tiles, 2143 and 1884 µs on one-by-four
    /// tiles.
    fn block_edge(&self, step: usize, extent: usize, element: ElemType) -> usize {
        (1..)
            .map(|count| count * step)
            .take_while(|edge| *edge <= extent)
            .filter(|edge| extent.is_multiple_of(*edge))
            .find(|edge| edge * element.size() >= BLOCK_ROW_BYTES)
            .unwrap_or(extent)
    }

    /// Whether its rows' softmax state merges with another plane's of the same rows, as planes that
    /// split a cube's keys merge it.
    ///
    /// # Errors
    ///
    /// Where it keeps the score in its fragments, each unit holding the state of its own rows:
    /// the routine keeps the score in windows instead ([`ScoreHolder::Window`]).
    pub fn merges_rows(&self) -> Result<(), Decline> {
        match self.score_holder() {
            ScoreHolder::Window => Ok(()),
            ScoreHolder::Fragments => Err(ROW_STATE_HELD_BY_UNIT),
        }
    }

    /// The storage a stage of keys and values over `stage` is held in, laid out as `layout` in
    /// its stage blocks ([`stage_tile`](Self::stage_tile)) and filled by `engine`: its rows
    /// arranged as both products' instructions read them, the score's loading the keys and the
    /// value's the values ([`PlaneFragmentMicrokernel::read_by`]). A swizzle a cmma fragment
    /// cannot read is padded instead.
    pub fn stage_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        let stated = layout.storage(stage, self.stage_tile());
        self.value
            .read_by(self.score.read_by(stated, engine), engine)
    }

    /// The storage its query, staged once over `stage`, is held in, laid out as `layout` in the
    /// tiles a fragment of the score reads ([`query_tile`](Self::query_tile)) and filled by
    /// `engine`: its rows arranged as the score's instruction reads them.
    pub fn query_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        self.score
            .read_by(layout.storage(stage, self.query_tile()), engine)
    }
}
