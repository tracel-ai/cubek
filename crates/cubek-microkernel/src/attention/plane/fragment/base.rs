use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernelSettings, QueryHolder, ScoreHolder,
};
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionOperands, AttentionRead, AttentionWorkItem, B,
    CacheLines, CacheOrder, D, DV, G, KV, Q, S, StepRange,
};
use crate::matmul::plane::{
    PlaneFragmentGrid, PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel,
    PlaneFragmentMatmulMicrokernelSettings,
};
use crate::matmul::{MatmulDim, MatmulMicrokernel, MatmulWorkItem};
use cubecl::cmma::{LdMatrixForm, MatrixLayout};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{
    Dimension, FragmentSource, Level, Levels, MmaOperands, Region, Scratch, Space, StageStorage,
    Tile,
};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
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
mod microkernel;

#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentAttentionMicrokernel {
    /// Where the plane keeps the score, which the tile picked its instructions for.
    #[cube(comptime)]
    score_holder: ScoreHolder,
    /// Where the plane keeps its query across the walk.
    #[cube(comptime)]
    query_holder: QueryHolder,
    /// The lines a stage of its values lies in.
    #[cube(comptime)]
    value_lines: CacheLines,
    /// How much of its output's fragments a correction bounces through at once.
    #[cube(comptime)]
    scratch: Scratch,
    /// The elements its query and keys reach the score's instruction in and its values the
    /// value's ([`readings`](AttentionWorkItem::readings)): each as stored, or converted as its
    /// stage is filled.
    #[cube(comptime)]
    read: AttentionRead,
    /// The element a stage of its keys and values decodes into where one of them is converted:
    /// the values' read element where they are, else the score's.
    #[cube(comptime)]
    cache_stage: ElemType,
    /// The power of two its softmax stores the probabilities times before it casts them to the
    /// values' read element ([`AttentionRead::probability_scale_exponent`]).
    #[cube(comptime)]
    probability_scale_exponent: u32,
    /// The score's fragments: its rows by a stage's keys, walking the whole head dim.
    #[cube(comptime)]
    score: PlaneFragmentMatmulMicrokernel,
    /// The value's fragments: its rows by the whole value dim, walking a stage's keys.
    #[cube(comptime)]
    value: PlaneFragmentMatmulMicrokernel,
    /// Whether the staged row-major 8-bit value fragments always load in column pairs via
    /// transposing `ldmatrix` (`m16n16.trans.b8`), reading 16-byte rows rather than 8-byte ones.
    #[cube(comptime)]
    value_pairs_b8: bool,
}

/// What a routine whose planes' rows merge with another holder's declines where a plane keeps its
/// score in fragments, each unit holding the state of its own rows.
pub const ROW_STATE_HELD_BY_UNIT: Decline = Decline::Unserved {
    why: PlaneFragmentAttentionMicrokernel::MERGED_ROWS_UNSERVED,
};

/// The bytes a row of a stage block spans at least, where the dim holds them: a cache line.
pub const BLOCK_ROW_BYTES: usize = 128;

#[cube]
impl PlaneFragmentAttentionMicrokernel {
    /// One plane's rows: the plane stages its query once and its keys and values a stage at a
    /// time, holding as many stages in flight as `pipelining` says, takes every stage of `steps`
    /// into its rows, drains them into `out` normalized, and writes each row's logsumexp where
    /// the caller asks for it. Run by one plane, whose units call it together; it meets on
    /// `sync_plane` only.
    ///
    /// `out`, `logsumexp`, `query`, `key`, `value` and `bias` are windowed to `rows`; `planes` is
    /// how many planes along the queries share the cube, which a score read through windows is
    /// placed under.
    ///
    /// # Assumptions
    ///
    /// - The plane's rows span this microkernel's [`tiling`](Self::tiling), and
    ///   `steps.first_step + steps.step_count <= rows.walk().total()`.
    /// - Every plane of the cube takes the same `steps`: a backend may lower `sync_plane` to a
    ///   barrier of the whole cube, as WGSL does.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds `softmax(query · keyᵀ · scale + bias) · value`
    ///   over the keys of `steps`, normalized, and its row of `logsumexp`, where it is given, the
    ///   log-sum-exp of those scores.
    /// - Writes every cell of `out`, and of `logsumexp` where it is given, and no other.
    #[allow(clippy::too_many_arguments)]
    pub fn attention<EA: Float, EV: Float>(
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
        #[comptime] pipelining: Pipelining,
        #[comptime] planes: usize,
    ) {
        microkernel::plane_fragment_attention_microkernel::<EA, EV>(
            rows,
            out,
            logsumexp,
            query,
            key,
            value,
            bias,
            steps,
            scale,
            comptime!(PlaneFragmentAttentionMicrokernel {
                score_holder: self.score_holder,
                query_holder: self.query_holder,
                value_lines: self.value_lines,
                scratch: self.scratch,
                read: self.read,
                cache_stage: self.cache_stage,
                probability_scale_exponent: self.probability_scale_exponent,
                score: self.score,
                value: self.value,
                value_pairs_b8: self.value_pairs_b8,
            }),
            pipelining,
            planes,
        )
    }
}

impl PlaneFragmentAttentionMicrokernel {
    /// Where the plane keeps the score: its settings', which the tile picked its instructions for.
    /// Kept in fragments, the score is the value's `A`, read in runs of its cells; windows
    /// decouple the two products.
    #[cfg(feature = "testing")]
    pub fn score_holder(&self) -> ScoreHolder {
        self.score_holder
    }

    /// The edge a fragment of the output spans along the value dim, which a drain writes at once.
    #[cfg(feature = "testing")]
    pub fn out_edge(&self) -> usize {
        self.value.leaf_extent(MatmulDim::N)
    }

    /// The score's fragments: its rows by a stage's keys, walking the whole head dim.
    pub fn score(&self) -> PlaneFragmentMatmulMicrokernel {
        self.score
    }

    /// The value's fragments: its rows by the whole value dim, walking a stage's keys.
    pub fn value(&self) -> PlaneFragmentMatmulMicrokernel {
        self.value
    }

    /// The elements its query and keys reach the score's instruction in and its values the
    /// value's.
    #[cfg(feature = "testing")]
    pub fn read(&self) -> AttentionRead {
        self.read
    }
}

/// Its instruction and fragments.
impl core::fmt::Display for PlaneFragmentAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.plan().fmt(f)
    }
}

impl Microkernel for PlaneFragmentAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = PlaneFragmentAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str =
        "the device offers no matrix instruction the plane attention runs at these extents";

    fn refusal(hw: &Hardware, item: &AttentionWorkItem, settings: &Self::Settings) -> Decline {
        Self::matrix_refusal(hw, settings, Self::offered_for(hw, item))
    }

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
    /// (`AttentionWorkItem::readings`). Within one reading, a score kept in its
    /// fragments comes first where the settings ask for it, and through the windows where the
    /// tile picks nothing to keep it in; a score the settings read through the windows is read
    /// nowhere else.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        item.readings_iter()
            .flat_map(move |read| Self::reading(hw, item, read, settings))
    }

    /// Each multiplication's own, on the operands it binds: the score's fragments read the query
    /// and the keys, the value's the values. Its windows of scores and probabilities are its own,
    /// and its drain writes a fragment's row of the output at a time, or a manual fragment's cells
    /// one at a time.
    fn vectorize(&self, _cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        self.plan().vectorize(vectorization);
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
        self.plan().estimate(item, planes, estimate);
    }
}

impl AttentionMicrokernel for PlaneFragmentAttentionMicrokernel {
    /// The keys in the lines its score's instruction reads them in, the values in its settings'.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder {
            key: self.score.statement().orders.rhs.into(),
            value: self.value_lines,
        }
    }

    /// Its operands in the element its instruction reads them in, a query held in registers as it
    /// is stored: its planes cast it as they load it, where a staged one is converted ahead.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.plan().served(item)
    }
}

/// What a cube holding it on its planes reads of it.
impl PlaneFragmentAttentionMicrokernel {
    /// What the routines whose cubes hold it are named after.
    pub const NAME: &'static str = "fragment";

    /// The tile one plane holds: its queries of one head, a stage's keys, and the
    /// head and value dims whole. The tile cuts each product's part of it into the calls of the
    /// instruction it picks and walks the dim each contracts: the score the head dim, the value
    /// the keys, a run of the score's cells a call where it keeps them. The shared microkernel
    /// steps the level below a stage, so the tile states one step there, and each product is one
    /// call a stage. The walk through `S` is its walker's: the plane routine's under each plane,
    /// the cube microkernel's above its planes.
    pub fn tiling(&self) -> Levels {
        self.plan().tiling()
    }

    /// Whether the value contracts a stage's keys in more than one call, a run of the score's
    /// cells each, where the plane keeps its score in fragments. Never where it reads the score
    /// through its windows.
    pub fn reads_keys_in_runs(&self) -> bool {
        self.plan().reads_keys_in_runs()
    }

    /// Rows the plane holds, of one head: the value's rows.
    pub fn seq_q(&self) -> usize {
        self.value.tile_extent(Q)
    }

    /// Keys one stage holds: the keys the value contracts.
    pub fn seq_kv(&self) -> usize {
        self.value.tile_extent(S)
    }

    /// Its window of scores and of probabilities, and the fragments of its output the
    /// correction bounces through at once; none where it keeps the score in its fragments.
    pub fn window_bytes(&self, item: &AttentionWorkItem) -> usize {
        self.plan().window_bytes(item)
    }

    /// The block a stage of keys and values is laid out in: one batch and one head of keys, the
    /// keys' rows by the score's `n` and the value's `k`, whichever is longer, and along the head
    /// and value dims a run of the steps the score and the value take along them
    /// (`block_edge`).
    pub fn stage_tile(&self) -> [(Dimension, usize); 5] {
        self.plan().stage_tile()
    }

    /// The storage a stage of keys and values over `stage` is held in, laid out as `layout` in
    /// its stage blocks ([`stage_tile`](Self::stage_tile)) and filled by `engine`: its rows
    /// arranged as both products' instructions read them, the score's loading the keys and the
    /// value's the values ([`PlaneFragmentMatmulMicrokernel::read_by`]). A swizzle a cmma fragment
    /// cannot read is padded instead.
    pub fn stage_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        self.plan().stage_storage(layout, engine, stage)
    }
}

impl PlaneFragmentAttentionMicrokernel {
    /// Where the plane keeps the score, for internal walkers and plans.
    pub(crate) fn score_holder_kind(&self) -> ScoreHolder {
        self.score_holder
    }

    /// The edge a fragment of the output spans along the value dim, for internal plans.
    pub(crate) fn out_edge_len(&self) -> usize {
        self.value.leaf_extent(MatmulDim::N)
    }

    /// The stretch along `DV` that one fragment load of staged values reads: two column-paired
    /// fragments (`16` bytes) when `m16n16.trans.b8` pairs 8-bit values, else one fragment's edge.
    pub(crate) fn value_access_len(&self) -> usize {
        if self.value_pairs_b8 {
            2 * self.out_edge_len()
        } else {
            self.out_edge_len()
        }
    }

    /// The elements its query, keys and values reach their instructions in, for internal walkers.
    pub(crate) fn read_elements(&self) -> AttentionRead {
        self.read
    }

    /// The score's own levels where the plane reads it through its windows, which its accumulator
    /// is placed in: the walker's level of planes, `planes` its counts, and below it the plane's
    /// score, its queries by the stage's keys by the whole head dim, which the tile cuts and walks.
    /// The counts are what index the accumulator's scratch, a window for every plane of the cube.
    pub(crate) fn score_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        self.plan().score_levels(planes)
    }

    /// The tile one fragment of the score reads of the staged query: one batch, one head of keys
    /// and one of its queries, the score's rows by its depth along the head dim.
    pub(crate) fn query_tile(&self) -> [(Dimension, usize); 5] {
        [
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, self.score.leaf_extent(MatmulDim::M)),
            (D, self.score.leaf_extent(MatmulDim::K)),
        ]
    }

    /// The element a stage of its query decodes into where the query is converted: the score's,
    /// as an `f16` query multiplied with `e4m3` keys on the FP8 instruction, or an `f32` one read
    /// at tf32, whose stage at `f32` would be fragments the device does not offer.
    pub(crate) fn decoded_query(&self) -> ElemType {
        self.read.score
    }

    /// The element a stage of its keys and values decodes into where either is converted
    /// ([`cache_stage`](Self::cache_stage)); one bound as stored is staged as it lies.
    pub(crate) fn decoded_stage(&self) -> ElemType {
        self.cache_stage
    }

    /// Whether its rows' softmax state merges with another plane's of the same rows, as planes that
    /// split a cube's keys merge it.
    ///
    /// # Errors
    ///
    /// Where it keeps the score in its fragments, each unit holding the state of its own rows:
    /// the routine keeps the score in windows instead ([`ScoreHolder::Window`]).
    pub(crate) fn merges_rows(&self) -> Result<(), Decline> {
        match self.score_holder {
            ScoreHolder::Window => Ok(()),
            ScoreHolder::Fragments => Err(ROW_STATE_HELD_BY_UNIT),
        }
    }

    /// Where the plane keeps its query across the walk: its settings', where the plane can hold
    /// it so.
    pub(crate) fn query_holder(&self) -> QueryHolder {
        self.query_holder
    }

    /// The storage its query, staged once over `stage`, is held in, laid out as `layout` in the
    /// tiles a fragment of the score reads ([`query_tile`](Self::query_tile)) and filled by
    /// `engine`: its rows arranged as the score's instruction reads them.
    pub(crate) fn query_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        self.plan().query_storage(layout, engine, stage)
    }

    /// Why planes whose rows merge with another holder's decline a score kept in fragments.
    pub(crate) const MERGED_ROWS_UNSERVED: &'static str =
        "a score kept in fragments does not let rows merge across holders";

    /// How much of its output's fragments a correction bounces through at once.
    pub(crate) fn scratch(&self) -> Scratch {
        self.scratch
    }

    /// The power of two its softmax stores the probabilities times before it casts them.
    pub(crate) fn probability_scale_exponent(&self) -> u32 {
        self.probability_scale_exponent
    }

    /// Whether `hw` has a matrix instruction for both products' elements under one of `item`'s
    /// readings.
    pub(crate) fn offered_for(hw: &Hardware, item: &AttentionWorkItem) -> bool {
        item.readings_iter().any(|read| {
            [read.score, read.value]
                .into_iter()
                .all(|element| hw.offers_instruction_for(element, element, item.sum))
        })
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

    /// What its host functions compute from its resolved values.
    fn plan(&self) -> PlaneFragmentAttentionPlan<'_> {
        PlaneFragmentAttentionPlan { plane: self }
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
    fn reading<'a>(
        hw: &'a Hardware,
        item: &AttentionWorkItem,
        read: AttentionRead,
        settings: PlaneFragmentAttentionMicrokernelSettings,
    ) -> impl Iterator<Item = Self> + 'a {
        let plan = PlaneFragmentAttentionReading::new(hw, item, read, settings);
        let holders = match settings.score {
            ScoreHolder::Fragments => [Some(ScoreHolder::Fragments), Some(ScoreHolder::Window)],
            ScoreHolder::Window => [Some(ScoreHolder::Window), None],
        };
        plan.into_iter().flat_map(move |plan| {
            holders
                .into_iter()
                .flatten()
                .filter_map(move |holder| plan.holding(hw, holder))
        })
    }

    /// The settings it was resolved from, which tell its candidates apart.
    pub(crate) fn listed_as(&self) -> PlaneFragmentAttentionMicrokernelSettings {
        self.plan().listed_as()
    }
}

/// What every place a plane may keep its score shares, for one reading of an item: its tile in
/// the device's matrix unit, each product's item and the elements its stages decode into.
#[derive(Debug, Clone)]
struct PlaneFragmentAttentionReading {
    pub settings: PlaneFragmentAttentionMicrokernelSettings,
    pub read: AttentionRead,
    pub cache_stage: ElemType,
    pub probability_scale_exponent: u32,
    pub score_item: MatmulWorkItem,
    pub value_item: MatmulWorkItem,
    pub grid: PlaneFragmentMatmulMicrokernelSettings,
    pub score_tile: [usize; 3],
    pub value_tile: [usize; 3],
}

impl PlaneFragmentAttentionReading {
    /// The plan of `item` read in `read` at `settings` on `hw`; none where a plane holds no
    /// query or stage of values that way, decodes both sides of the cache to two elements, or the
    /// device has no matrix unit for the score.
    fn new(
        hw: &Hardware,
        item: &AttentionWorkItem,
        read: AttentionRead,
        settings: PlaneFragmentAttentionMicrokernelSettings,
    ) -> Option<Self> {
        // A stage of the cache decodes a side that lies packed, or that it reads at another
        // element, as an `f32` read at tf32 or `e4m3` values read at `f16` are: its fragments load
        // the values it decodes, and the kernel opens its sums on the element they decode to. Both
        // sides decoded are decoded to one element alike.
        let holds = Self::holds_query(settings.query, item, read)
            && Self::lays_values(settings.value_lines, item, read)
            && Self::decodes_within_vector_limit(hw, item, read);
        let [keys, values] = item.stage_sources(read);
        let decodes_twice = keys == FragmentSource::Decoded
            && values == FragmentSource::Decoded
            && read.score != read.value;
        if !holds || decodes_twice {
            return None;
        }
        let cache_stage = match values {
            FragmentSource::Decoded => read.value,
            _ => read.score,
        };
        let read_item = item.read_as(read);
        let score_item = PlaneFragmentAttentionMicrokernel::score_item(&read_item);
        let value_item = PlaneFragmentAttentionMicrokernel::value_item(&read_item);
        let grid = PlaneFragmentMatmulMicrokernelSettings {
            along_m: settings.seq_q,
            along_n: settings.seq_kv,
            ..PlaneFragmentMatmulMicrokernelSettings::DEFAULT
        };
        let [queries, keys] = PlaneFragmentGrid::from(grid).unit_tile(hw, &score_item)?;
        Some(Self {
            settings,
            read,
            cache_stage,
            probability_scale_exponent: read.probability_scale_exponent(item.sum),
            score_item,
            value_item,
            grid,
            score_tile: [queries, keys, read_item.head_dim],
            value_tile: [queries, read_item.val_dim, keys],
        })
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

    /// Whether every cache side decoded from `u32` words is a word-packable float kind and fits
    /// within `hw`'s maximum vector width.
    fn decodes_within_vector_limit(
        hw: &Hardware,
        item: &AttentionWorkItem,
        read: AttentionRead,
    ) -> bool {
        let max_vector = hw.properties.hardware.max_vector_size.max(1);
        let fits = |stored: ElemType, target: ElemType| match stored {
            ElemType::Float(
                kind @ (FloatKind::E4M3
                | FloatKind::E5M2
                | FloatKind::UE8M0
                | FloatKind::F16
                | FloatKind::BF16
                | FloatKind::F32),
            ) if stored != target => Field::of_float(kind).per_word() <= max_vector,
            ElemType::Float(_) if stored != target => false,
            _ => true,
        };
        fits(item.elements.key, read.score) && fits(item.elements.value, read.value)
    }

    /// The plane keeping its score in `holder`: the tile's picks for both products, or none where
    /// it picks nothing for one.
    fn holding(
        &self,
        hw: &Hardware,
        holder: ScoreHolder,
    ) -> Option<PlaneFragmentAttentionMicrokernel> {
        let (grid, score_item) = (self.grid, &self.score_item);
        let score = match self.settings.query {
            QueryHolder::Stage => holder.sum_plane(hw, score_item, grid, self.score_tile),
            QueryHolder::Registers => {
                holder.held_lhs_sum_plane(hw, score_item, grid, self.score_tile)
            }
        }?;
        let value = holder.rescaled_reader_plane(
            hw,
            &score,
            &self.value_item,
            // Decoded or not, a stage holds its values in the element they are read in.
            FragmentSource::Values(self.read.value),
            grid,
            self.value_tile,
        )?;
        let value_pairs_b8 = self.settings.value_lines == CacheLines::AsStored
            && hw
                .properties
                .features
                .matmul
                .ldmatrix_forms
                .contains(&LdMatrixForm::M16N16B8)
            && matches!(
                value.instruction(),
                PlaneFragmentInstruction::Mma {
                    shape,
                    operands: MmaOperands::Plain,
                } if shape.b_type.size() == 1 && shape.k == 32 && shape.n == 8
            )
            && value
                .tile_extent(DV)
                .is_multiple_of(2 * value.leaf_extent(MatmulDim::N));
        Some(PlaneFragmentAttentionMicrokernel {
            score_holder: holder,
            query_holder: self.settings.query,
            value_lines: self.settings.value_lines,
            scratch: self.settings.scratch,
            read: self.read,
            cache_stage: self.cache_stage,
            probability_scale_exponent: self.probability_scale_exponent,
            score,
            value,
            value_pairs_b8,
        })
    }
}

/// What the plane fragments' host functions compute from its resolved values.
struct PlaneFragmentAttentionPlan<'a> {
    pub plane: &'a PlaneFragmentAttentionMicrokernel,
}

impl PlaneFragmentAttentionPlan<'_> {
    /// [`PlaneFragmentAttentionMicrokernel`]'s [`vectorize`](Microkernel::vectorize).
    fn vectorize(&self, vectorization: &mut Vectorization<AttentionOperand>) {
        if self.plane.value_pairs_b8 {
            AttentionOperand::restate_score(&self.plane.score, vectorization);
            vectorization.require(VectorRequirement::Access {
                operand: AttentionOperand::Value,
                elements: self.plane.value_access_len(),
            });
        } else {
            AttentionOperand::restate_products(&self.plane.score, &self.plane.value, vectorization);
        }

        vectorization.require(VectorRequirement::Access {
            operand: AttentionOperand::Out,
            elements: self.plane.out_edge_len(),
        });

        // The value's sum drains in the lines the tile writes it in, along the output's rows.
        vectorization.require(
            self.plane
                .value
                .cost()
                .line_requirement(AttentionOperand::Out, MatrixLayout::RowMajor),
        );
    }

    /// [`PlaneFragmentAttentionMicrokernel`]'s [`estimate`](Microkernel::estimate).
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.score.estimate(
            &PlaneFragmentAttentionMicrokernel::score_item(item),
            &(),
            planes,
            estimate,
        );
        let score = estimate.work.take();
        self.plane.value.estimate(
            &PlaneFragmentAttentionMicrokernel::value_item(item),
            &(),
            planes,
            estimate,
        );
        let softmax = UnitWork {
            instruction: ArithmeticInstruction::Matrix,
            registers: self.softmax_registers(item) + self.query_registers(item, planes.width),
        };

        estimate.work = score
            .zip(estimate.work)
            .map(|(score, value)| score.beside(value).beside(softmax));
    }

    /// [`PlaneFragmentAttentionMicrokernel`]'s [`served`](AttentionMicrokernel::served).
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        let read = item.read_as(self.plane.read);
        match self.plane.query_holder() {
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

    /// [`PlaneFragmentAttentionMicrokernel::score_levels`].
    fn score_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        Levels::leaf(&[
            (Q, self.plane.score.tile_extent(Q)),
            (S, self.plane.score.tile_extent(S)),
            (D, self.plane.score.tile_extent(D)),
        ])
        .planes(planes)
        .build()
    }

    /// [`PlaneFragmentAttentionMicrokernel::tiling`].
    fn tiling(&self) -> Levels {
        Levels::leaf(&[
            (Q, self.plane.score.tile_extent(Q)),
            (G, 1),
            (S, self.plane.score.tile_extent(S)),
            (D, self.plane.score.tile_extent(D)),
            (DV, self.plane.value.tile_extent(DV)),
        ])
        .walk(&[(D, 1)])
    }

    /// [`PlaneFragmentAttentionMicrokernel::reads_keys_in_runs`].
    fn reads_keys_in_runs(&self) -> bool {
        match self.plane.score_holder_kind() {
            ScoreHolder::Fragments => {
                self.plane.value.leaf_extent(MatmulDim::K) < self.plane.seq_kv()
            }
            ScoreHolder::Window => false,
        }
    }

    /// [`PlaneFragmentAttentionMicrokernel::window_bytes`].
    fn window_bytes(&self, item: &AttentionWorkItem) -> usize {
        if self.plane.score_holder_kind() == ScoreHolder::Fragments {
            return 0;
        }

        let cells = self.plane.seq_q() * self.plane.seq_kv();
        let bounced = self.plane.value.scratch_bytes(
            &PlaneFragmentAttentionMicrokernel::value_item(item),
            self.plane.scratch,
        );
        cells * (item.sum.size() + item.elements.value.size()) + bounced
    }

    /// [`PlaneFragmentAttentionMicrokernel::stage_tile`].
    fn stage_tile(&self) -> [(Dimension, usize); 5] {
        [
            (B, 1),
            (KV, 1),
            (
                S,
                self.plane
                    .score
                    .leaf_extent(MatmulDim::N)
                    .max(self.plane.value.leaf_extent(MatmulDim::K)),
            ),
            (
                D,
                block_edge(
                    self.plane.score.leaf_extent(MatmulDim::K),
                    self.plane.score.tile_extent(D),
                    self.plane.read.score,
                ),
            ),
            (
                DV,
                block_edge(
                    self.plane.value_access_len(),
                    self.plane.value.tile_extent(DV),
                    self.plane.read.value,
                ),
            ),
        ]
    }

    /// [`PlaneFragmentAttentionMicrokernel::stage_storage`].
    fn stage_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        let stated = layout.storage(stage, self.stage_tile().to_vec());
        self.plane
            .value
            .read_by(self.plane.score.read_by(stated, engine), engine)
    }

    /// [`PlaneFragmentAttentionMicrokernel::query_storage`].
    fn query_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        self.plane.score.read_by(
            layout.storage(stage, self.plane.query_tile().to_vec()),
            engine,
        )
    }

    /// [`PlaneFragmentAttentionMicrokernel::listed_as`].
    fn listed_as(&self) -> PlaneFragmentAttentionMicrokernelSettings {
        let grid = self.plane.score.grid();
        PlaneFragmentAttentionMicrokernelSettings {
            seq_q: grid.along_m,
            seq_kv: grid.along_n,
            scratch: self.plane.scratch,
            score: self.plane.score_holder,
            query: self.plane.query_holder,
            value_lines: self.plane.value_lines,
        }
    }

    /// Its instruction and fragments.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.plane.score.instruction(), self.listed_as())
    }

    /// 32-bit registers one unit keeps the softmax's running max and sum in, beside its share of
    /// both multiplications' fragments: at most every row's, which a window's state keeps.
    fn softmax_registers(&self, item: &AttentionWorkItem) -> u32 {
        (2 * self.plane.seq_q() * item.sum.size()).div_ceil(4) as u32
    }

    /// 32-bit registers one unit keeps its part of the query in: a row of its head dim a lane's
    /// fragment holds, none where the query is staged.
    fn query_registers(&self, item: &AttentionWorkItem, units: usize) -> u32 {
        match self.plane.query_holder() {
            QueryHolder::Stage => 0,
            QueryHolder::Registers => {
                let bytes = self.plane.seq_q() * item.head_dim * self.plane.read.score.size();
                bytes.div_ceil(units * 4) as u32
            }
        }
    }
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
fn block_edge(step: usize, extent: usize, element: ElemType) -> usize {
    (1..)
        .map(|count| count * step)
        .take_while(|edge| *edge <= extent)
        .filter(|edge| extent.is_multiple_of(*edge))
        .find(|edge| edge * element.size() >= BLOCK_ROW_BYTES)
        .unwrap_or(extent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionCacheKind, AttentionReading};
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A plane that keeps its score in its fragments holds no window, and one that reads it
    /// through windows holds its scores' and probabilities' cells.
    #[test]
    fn a_score_kept_in_fragments_holds_no_window() {
        // The manual mma, whose accumulator the device lays out as its A, beside a cmma.
        let shape = |m, n, k| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let hw = devices::offering_mma(
            devices::offering_cmma(devices::bare_h100(), [shape(16, 16, 16)]),
            [shape(16, 8, 16), shape(16, 8, 8)],
        );
        let item = AttentionWorkItem {
            elements: AttentionOperands {
                query: F16,
                key: F16,
                value: F16,
                out: F16,
            },
            sum: F32,
            reading: AttentionReading::Rounded,
            cache: AttentionCacheKind::Sequences,
            group: 4,
            head_dim: 128,
            val_dim: 128,
        };
        let held = |score| {
            PlaneFragmentAttentionMicrokernel::best(
                &hw,
                &item,
                &PlaneFragmentAttentionMicrokernelSettings::DEFAULT.held_in(score),
            )
            .expect("the device runs f16 fragments")
        };
        let fragments = held(ScoreHolder::Fragments);
        assert_eq!(fragments.score_holder(), ScoreHolder::Fragments);
        assert_eq!(fragments.window_bytes(&item), 0);
        let window = held(ScoreHolder::Window);
        let cells = window.seq_q() * window.seq_kv();
        assert!(window.window_bytes(&item) >= cells * (F32.size() + F16.size()));
    }

    /// A card lacks an instruction for elements none of its own takes, and lacks nothing where one
    /// takes them.
    #[test]
    fn a_refusal_blames_the_card_only_for_elements_it_has_no_instruction_for() {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        };
        let hw = devices::offering_cmma(devices::bare_h100(), [shape]);
        let item = |element, sum| AttentionWorkItem {
            elements: AttentionOperands {
                query: element,
                key: element,
                value: element,
                out: element,
            },
            sum,
            reading: AttentionReading::Rounded,
            cache: AttentionCacheKind::Sequences,
            group: 4,
            head_dim: 128,
            val_dim: 128,
        };
        let f64 = ElemType::Float(FloatKind::F64);
        let settings = PlaneFragmentAttentionMicrokernelSettings::DEFAULT;
        let why = PlaneFragmentAttentionMicrokernel::decline(&settings);

        let lacking = PlaneFragmentAttentionMicrokernel::best(&hw, &item(f64, f64), &settings);
        let offered = PlaneFragmentAttentionMicrokernel::refusal(&hw, &item(F16, F32), &settings);

        assert_eq!(lacking.err(), Some(Decline::DeviceLacks { why }));
        assert_eq!(offered, Decline::Unserved { why });
    }

    /// A device whose maximum vector width is narrower than one `u32` word of `e4m3` declines
    /// widening `e4m3` to `f16`, while still accepting `f32` rounded to `tf32` (one value per word).
    #[test]
    fn decodes_refuse_device_narrower_than_a_packed_word() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let tf32 = ElemType::Float(FloatKind::TF32);
        let cmma = |element, k| MmaConfig {
            a_type: element,
            b_type: element,
            cd_type: F32,
            m: 16,
            n: 16,
            k,
        };
        let mut hw = devices::offering_cmma(devices::bare_h100(), [cmma(F16, 16), cmma(tf32, 8)]);
        devices::topology(&mut hw).max_vector_size = 2;
        let fp8_item = AttentionWorkItem {
            elements: AttentionOperands {
                query: F16,
                key: e4m3,
                value: e4m3,
                out: F16,
            },
            sum: F32,
            reading: AttentionReading::Rounded,
            cache: AttentionCacheKind::Pages { page_size: 64 },
            group: 4,
            head_dim: 128,
            val_dim: 128,
        };
        assert!(
            PlaneFragmentAttentionMicrokernel::best(
                &hw,
                &fp8_item,
                &PlaneFragmentAttentionMicrokernelSettings::DEFAULT,
            )
            .is_err()
        );
        let f32_item = AttentionWorkItem {
            elements: AttentionOperands {
                query: F32,
                key: F32,
                value: F32,
                out: F32,
            },
            ..fp8_item
        };
        let resolved = PlaneFragmentAttentionMicrokernel::best(
            &hw,
            &f32_item,
            &PlaneFragmentAttentionMicrokernelSettings::DEFAULT,
        )
        .expect("tf32 holds one value per u32 word and fits max_vector_size=2");
        assert_eq!(resolved.read(), AttentionRead::all(tf32));
    }

    /// A float wider than a `u32` word (`f64`) cannot be decoded from packed `u32` words into a
    /// narrower matrix element.
    #[test]
    fn decodes_refuse_float_wider_than_a_u32_word() {
        let f64_elem = ElemType::Float(FloatKind::F64);
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: F32,
                b_type: F32,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let f64_cache = AttentionWorkItem {
            elements: AttentionOperands {
                query: F32,
                key: f64_elem,
                value: f64_elem,
                out: F32,
            },
            sum: F32,
            reading: AttentionReading::Rounded,
            cache: AttentionCacheKind::Pages { page_size: 64 },
            group: 4,
            head_dim: 128,
            val_dim: 128,
        };
        assert!(
            PlaneFragmentAttentionMicrokernel::best(
                &hw,
                &f64_cache,
                &PlaneFragmentAttentionMicrokernelSettings::DEFAULT,
            )
            .is_err()
        );
    }
}
