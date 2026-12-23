use crate::attention::cube::{CubePlaneLayout, CubeStagedAttentionMicrokernelSettings};
use crate::attention::plane::{PlaneFragmentAttentionMicrokernel, QueryHolder, ScoreHolder};
use crate::attention::{
    AttentionCacheKind, AttentionMicrokernel, AttentionOperand, AttentionOperands,
    AttentionStagingCount, AttentionWorkItem, B, CacheOrder, D, DV, InterleavedStepTurn, KV, S,
    StepBias, StepRange,
};
use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, VectorRequirement, Vectorization};
use cubecl::tile::stage::{FragmentLoads, Pipelining, RingRoom, RingShape};
use cubecl::tile::{Levels, Partitioning, Region, Space, StageStorage, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    CubePlanes, CubeStaging, FillRegisters, KernelEstimate, Microkernel, OperandSource, RingLayout,
    StageLayout, StagedOperand, UnitWork,
};

mod microkernel;

/// Shared-memory alignment in bytes applied to each scratch allocation used when draining
/// fragment partials.
const PARTIAL_SCRATCH_ALIGNMENT_BYTES: usize = 128;

/// A box of queries of some heads of the group a cube owns: its planes each take the rows of one
/// head with the plane fragments, and the cube stages the keys and values once for all of them,
/// what makes a cube worth more than its planes, since every head of the group reads the same
/// keys.
///
/// The cube owns the staging, its ring met on `sync_cube` and laid out as its settings say; each
/// plane takes every stage into its rows, in windows of its own. Where planes split the keys, each
/// takes its block of every stage, and the planes holding the same rows merge their partials
/// before the cube writes them; otherwise each plane writes its own rows.
///
/// # Assumptions
///
/// - Every unit of the cube calls its task methods together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionMicrokernel {
    /// What each plane runs on its rows.
    #[cube(comptime)]
    plane: PlaneFragmentAttentionMicrokernel,
    /// Heads of the group a cube holds, a plane each, as many as the settings ask and no more than
    /// the group has, and the planes along each head's queries and keys.
    #[cube(comptime)]
    layout: CubePlaneLayout,
    /// Stages in flight, and how the planes load their fragments out of them.
    #[cube(comptime)]
    pipelining: Pipelining,
    /// How each stage is laid out in shared memory.
    #[cube(comptime)]
    stage_layout: StageLayout,
    /// How the tile lays out its ring of keys and values on this device: the slots it takes and
    /// where the stages behind the one its planes take wait.
    #[cube(comptime)]
    ring: RingShape,
    /// The engine the tile fills its stages of keys and values with on this device.
    #[cube(comptime)]
    engine: CopyEngine,
    /// Units of each plane, the device's plane width: what a merged row's work is shared among
    /// where planes split the same rows' keys.
    #[cube(comptime)]
    units: usize,
}

#[cube]
impl CubeStagedAttentionMicrokernel {
    /// One cube's box: its keys and values walked a stage at a time with planes that read the
    /// stage, then each plane's rows normalized and drained into `out`, which sums the planes that
    /// split the same rows' keys, and each row's logsumexp written where the caller asks for it.
    /// The cube meets on `sync_cube`, its planes each on their own `sync_plane`.
    ///
    /// `cube` is the region the cube owns, its walk the stages of keys, of which it takes `steps`,
    /// each held as `storage`; `out`, `logsumexp`, `query`, `key`, `value` and `bias` are windowed
    /// to it.
    ///
    /// # Assumptions
    ///
    /// - `steps.first_step + steps.step_count <= cube.walk().total()`, every step of `steps`
    ///   before its last lies wholly inside `key` and `value`'s `S` run, and every step wholly
    ///   inside `bias.seen_by_all` is visible to every in-bounds query of `cube`.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds `softmax(query · keyᵀ · scale + bias) · value`
    ///   over the keys of `steps`, normalized, and its row of `logsumexp`, where it is given, the
    ///   log-sum-exp of those scores.
    /// - Writes every row of `out`, and of `logsumexp` where it is given, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn attention<EA: Float, EV: Float>(
        &self,
        cube: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &StepBias,
        steps: StepRange,
        scale: EA,
        #[comptime] storage: StageStorage,
    ) {
        microkernel::cube_staged_attention_microkernel::<EA, EV>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            bias,
            steps,
            scale,
            comptime!(CubeStagedAttentionMicrokernel {
                plane: self.plane,
                layout: self.layout,
                pipelining: self.pipelining,
                stage_layout: self.stage_layout,
                ring: self.ring,
                engine: self.engine,
                units: self.units,
            }),
            storage,
        )
    }
}

impl CubeStagedAttentionMicrokernel {
    /// The levels inside one stage of the cube's walk through `S`, which its routine's placement
    /// states: its heads and the planes along their queries and keys, each running the plane
    /// fragments' box.
    pub fn tiling(&self) -> Levels {
        self.plan().tiling()
    }

    /// Query positions of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plane.seq_q() * self.layout.planes_along_queries
    }

    /// Keys one stage of the ring holds: a block for every plane along them.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv() * self.layout.planes_along_keys
    }

    /// How it lays its planes over its box.
    pub fn layout(&self) -> CubePlaneLayout {
        self.layout
    }

    /// What each plane runs on its rows.
    pub fn plane(&self) -> PlaneFragmentAttentionMicrokernel {
        self.plane
    }

    /// Stages of keys and values in flight, and how the planes load their fragments out of them.
    pub fn pipelining(&self) -> Pipelining {
        self.pipelining
    }

    /// How the tile lays out its ring of keys and values on the device it was resolved for.
    #[cfg(feature = "testing")]
    pub fn ring_shape(&self) -> RingShape {
        self.ring
    }

    /// The engine the tile fills its stages of keys and values with on the device it was resolved
    /// for.
    pub fn engine(&self) -> CopyEngine {
        self.engine
    }

    /// The storage a stage of keys and values over `stage` is held in: as the settings lay it
    /// out, blocked and arranged as its planes read it. A stage of attention is never a TMA
    /// descriptor's, its operands binding no tensor map, so every engine that fills it lands
    /// lines where the units would.
    pub fn stage_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .stage_storage(self.stage_layout, CopyEngine::Units, stage)
    }

    /// The query as it stages it once for its walk: its heads' rows over the whole head dim.
    #[cfg(feature = "testing")]
    pub fn staged_query(&self, item: &AttentionWorkItem) -> StagedOperand {
        self.staged_query_operand(item)
    }

    /// Bytes of shared memory one cube holds alone on `hw`, its stages held as `storage`: what it
    /// walks with, every plane's windows, its staged query and its ring, and where its planes that
    /// split the same rows' keys meet.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item it was resolved for, and `storage` holds its stages as the routine
    ///   launches them ([`stage_storage`](Self::stage_storage)).
    ///
    /// # Guarantees
    ///
    /// - Counts every byte its [`attention`](Self::attention) task declares in shared memory.
    pub fn shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.plan().shared_memory(hw, item, storage)
    }
}

/// Its planes and ring.
impl core::fmt::Display for CubeStagedAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.plane, self.plan().listed_as())
    }
}

impl Microkernel for CubeStagedAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = CubeStagedAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the staged cube attention needs plane fragments the device runs \
         and a plane width the device commits to";

    /// Its lead's list ([`CubeStagedAttentionMicrokernelSettings::listed`]).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedAttentionMicrokernelSettings::DEFAULT.listed(hw)
    }

    /// The plane fragments' candidates, a plane each for every head the cube holds along every
    /// plane of its queries, keys, and values, the ring resolved against the stages the cube's
    /// units fill. Windowed-score planes (`ScoreHolder::Window`) hold all values in one plane and
    /// require one row group when splitting keys; fragment-score planes (`ScoreHolder::Fragments`)
    /// compose splitting along keys, values, and row groups freely.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let layout = settings.plane_layout().within_group(item.group);
        let divisible = item.val_dim.is_multiple_of(layout.planes_along_values);
        let units = hw.plane_dim().ok().filter(|_| divisible);
        let plane_item = if divisible {
            layout.plane_item(*item)
        } else {
            *item
        };
        let (pipelining, stage_layout) = (settings.pipelining, settings.layout);
        let planes: Vec<_> = if units.is_some() {
            PlaneFragmentAttentionMicrokernel::candidates(hw, &plane_item, &settings.plane)
                .filter(|plane| Self::admits_plane(plane, layout))
                .collect()
        } else {
            Vec::new()
        };
        planes.into_iter().filter_map(move |plane| {
            let cube = Self {
                plane,
                layout,
                pipelining,
                stage_layout,
                ring: AttentionStagingCount::UNPIPELINED,
                engine: CopyEngine::Units,
                units: units? as usize,
            };
            Some(cube.placed_on(hw, item))
        })
    }

    /// Why its planes that split the keys cannot merge their rows at `settings`, else the plane
    /// fragments' reason.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.decline()
    }

    /// Its planes', whose reads its ring copies. Fragment-ahead pipelining loads single fragments
    /// per cell, so staged values stay within a single fragment's edge along `DV`.
    fn vectorize(&self, cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        self.plane.vectorize(cube_space, vectorization);
        if self.pipelining.fragments != FragmentLoads::Whole {
            vectorization.require(VectorRequirement::Access {
                operand: AttentionOperand::Value,
                elements: self.plane.out_edge_len(),
            });
        }
    }

    /// Its planes' work, and the staging, which it places: its box of the query, and every key and
    /// value of the walk in runs of a row each, once for all its planes.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let plan = self.plan();
        self.plane
            .estimate(&self.layout.plane_item(*item), cube_space, planes, estimate);
        estimate.work = plan.with_fill_registers(estimate.work.take(), item, planes);
        estimate.staging = Some(plan.staging(item, cube_space));
    }
}

#[cube]
impl CubeStagedAttentionMicrokernel {
    /// [`HypercubeStagedAttentionMicrokernel::attention_partial`](crate::attention::hypercube::HypercubeStagedAttentionMicrokernel::attention_partial)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_partial<EA: Float, EV: Float, N: Size>(
        &self,
        partitioning: &Partitioning,
        out: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &StepBias,
        turn: InterleavedStepTurn,
        scale: EA,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] splits: usize,
        #[comptime] storage: StageStorage,
    ) -> SlotBox {
        microkernel::cube_staged_attention_partial_microkernel::<EA, EV, N>(
            partitioning,
            out,
            query,
            key,
            value,
            bias,
            turn,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            comptime!(CubeStagedAttentionMicrokernel {
                plane: self.plane,
                layout: self.layout,
                pipelining: self.pipelining,
                stage_layout: self.stage_layout,
                ring: self.ring,
                engine: self.engine,
                units: self.units,
            }),
            splits,
            storage,
        )
    }

    /// [`HypercubeStagedAttentionMicrokernel::attention_last_arrival`](crate::attention::hypercube::HypercubeStagedAttentionMicrokernel::attention_last_arrival)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_last_arrival<EA: Float, EV: Float, E: Float, N: Size>(
        &self,
        partitioning: &Partitioning,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &StepBias,
        turn: InterleavedStepTurn,
        scale: EA,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        arrivals: &[Atomic<u32>],
        #[comptime] splits: usize,
        #[comptime] storage: StageStorage,
    ) {
        microkernel::cube_staged_attention_last_arrival_microkernel::<EA, EV, E, N>(
            partitioning,
            out,
            logsumexp,
            query,
            key,
            value,
            bias,
            turn,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            comptime!(CubeStagedAttentionMicrokernel {
                plane: self.plane,
                layout: self.layout,
                pipelining: self.pipelining,
                stage_layout: self.stage_layout,
                ring: self.ring,
                engine: self.engine,
                units: self.units,
            }),
            splits,
            storage,
        )
    }

    /// [`HypercubeStagedAttentionMicrokernel::attention_shared`](crate::attention::hypercube::HypercubeStagedAttentionMicrokernel::attention_shared)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_shared<EA: Float, EV: Float, E: Float, N: Size>(
        &self,
        cube: &Region,
        steps: StepRange,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &StepBias,
        scale: EA,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        arrivals: &[Atomic<u32>],
        counter: usize,
        holder: usize,
        holders: usize,
        #[comptime] splits: usize,
        #[comptime] storage: StageStorage,
    ) {
        microkernel::cube_staged_attention_shared_microkernel::<EA, EV, E, N>(
            cube,
            steps,
            out,
            logsumexp,
            query,
            key,
            value,
            bias,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            counter,
            holder,
            holders,
            comptime!(CubeStagedAttentionMicrokernel {
                plane: self.plane,
                layout: self.layout,
                pipelining: self.pipelining,
                stage_layout: self.stage_layout,
                ring: self.ring,
                engine: self.engine,
                units: self.units,
            }),
            splits,
            storage,
        )
    }
}

impl CubeStagedAttentionMicrokernel {
    /// The query as it stages it once for its walk: its heads' rows over the whole head dim.
    pub(crate) fn staged_query_operand(&self, item: &AttentionWorkItem) -> StagedOperand {
        item.staged_query(self.layout.heads, self.seq_q())
    }

    /// Its stages of keys and values of `item`, each moved by the engine the tile chooses for it
    /// on `hw` ([`StagedOperand::moved_on`]).
    pub(crate) fn staged_cache(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
    ) -> [StagedOperand; 2] {
        self.plan().staged_cache(hw, item)
    }

    /// How the tile lays out its ring of keys and values of `item` on `hw`, each held as
    /// `storage`: the settings' stages in flight, in a slot each, or behind two slots where its
    /// units fill every stage and hold the next in their registers.
    pub(crate) fn ring(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> RingLayout {
        self.plan().ring(hw, item, storage)
    }

    /// The storage its query, staged once over `stage`, is held in: as the settings lay out the
    /// stages of keys and values, blocked and arranged as its planes read it.
    pub(crate) fn query_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .query_storage(self.stage_layout, CopyEngine::Units, stage)
    }

    /// Bytes of shared memory one cube holds on `hw` to walk: every plane's windows, its box of the
    /// query once where its planes read it from a stage, and each stage in flight of keys and
    /// values, held as `storage`; and then `after` bytes it declares once the walk has freed its
    /// stages, which take their bytes: where the cube walks its run once. A cube that walks a box
    /// at a time, in a loop, frees nothing what follows could take.
    ///
    /// # Assumptions
    ///
    /// - `storage` matches this cube's stage storage for `self.served(item)` on `hw`.
    /// - `after` bytes are allocated only after the walk's stages are freed.
    ///
    /// # Guarantees
    ///
    /// - Returns the cube's total shared-memory byte budget computed at `self.served(item)`, with
    ///   `after` overlapping the freed stage ring.
    pub(crate) fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        self.plan()
            .walk_then_shared_memory(hw, item, storage, after)
    }

    /// The merge its planes that split the same rows' keys meet in, over `item`'s value dim: a
    /// slot for each of those planes, a merged row's work shared among a plane's units.
    pub(crate) fn planes_merge(&self, item: &AttentionWorkItem) -> PlaneSplitKeysMergeMicrokernel {
        self.planes_merge_over(item.val_dim)
    }

    /// Bytes of shared memory its planes leave their rows in slots through: a single row group
    /// drains all value planes in parallel through one cube-scoped `[1, seq_q, val_dim]` window;
    /// multiple row groups drain in turns through one single-plane `smem_box()` window plus
    /// per-row scratch cells for each row group's softmax max and sum, each allocation aligned to
    /// 128 bytes.
    ///
    /// # Assumptions
    ///
    /// - `item.sum.size() > 0` and `item.val_dim > 0`.
    ///
    /// # Guarantees
    ///
    /// - When `layout.row_groups() == 1`, returns the 128-byte-aligned `[1, seq_q, val_dim]`
    ///   output window bytes plus two 128-byte-aligned softmax state scratch buffers.
    /// - When `layout.row_groups() > 1`, returns `CopyEngine::TMA_STAGE_ALIGNMENT` slack for
    ///   `smem_box()` plus the 128-byte-aligned single-plane output window bytes and two
    ///   128-byte-aligned per-row-group softmax state scratch buffers.
    pub(crate) fn partial_bytes(&self, item: &AttentionWorkItem) -> usize {
        self.plan().partial_bytes(item)
    }

    /// [`planes_merge`](Self::planes_merge) over `val_dim` elements a row.
    fn planes_merge_over(&self, val_dim: usize) -> PlaneSplitKeysMergeMicrokernel {
        let splits = self.layout.planes_along_keys;
        PlaneSplitKeysMergeMicrokernel::counted(self.units, val_dim, splits, self.plane.seq_q())
    }

    /// Whether `plane` can run under `layout`: fragment-score planes compose splitting along keys,
    /// values, and row groups freely; windowed-score planes hold all values in one plane and need
    /// a single row group when splitting keys.
    fn admits_plane(plane: &PlaneFragmentAttentionMicrokernel, layout: CubePlaneLayout) -> bool {
        match plane.score_holder_kind() {
            ScoreHolder::Fragments => true,
            ScoreHolder::Window => {
                layout.planes_along_values == 1
                    && (layout.planes_along_keys == 1 || layout.row_groups() == 1)
            }
        }
    }

    /// What its host functions compute from its resolved values.
    fn plan(&self) -> CubeStagedAttentionPlan<'_> {
        CubeStagedAttentionPlan { cube: self }
    }

    /// This cube as the tile runs it on `hw` for `item`: its ring laid out as the tile lays it,
    /// and its stages filled by the engine the tile picks.
    fn placed_on(self, hw: &Hardware, item: &AttentionWorkItem) -> Self {
        let served = self.served(item);
        // One stage of keys and values as the partitioning places it: one batch and one head of
        // keys, a step of keys over the whole head dims.
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, self.seq_kv()),
            (D, served.head_dim),
            (DV, served.val_dim),
        ]);
        let storage = self.stage_storage(&stage);
        Self {
            ring: self.ring(hw, item, &storage).shape,
            engine: StagedOperand::stage_engine(&self.staged_cache(hw, item)),
            ..self
        }
    }
}

/// What the staged cube's host functions compute from its resolved values.
struct CubeStagedAttentionPlan<'a> {
    pub cube: &'a CubeStagedAttentionMicrokernel,
}

impl CubeStagedAttentionPlan<'_> {
    /// [`CubeStagedAttentionMicrokernel::tiling`].
    fn tiling(&self) -> Levels {
        self.cube
            .plane
            .tiling()
            .planes(&self.cube.layout.active_counts())
    }

    /// [`CubeStagedAttentionMicrokernel::staged_cache`].
    fn staged_cache(&self, hw: &Hardware, item: &AttentionWorkItem) -> [StagedOperand; 2] {
        let served = self.cube.served(item);
        let [key, value] = served.stage(self.cube.seq_kv(), self.cube.cache_order());
        let side = |operand: StagedOperand, stored: ElemType, read: ElemType| {
            let operand = match (stored != read, stored.size() < size_of::<u32>()) {
                (true, true) => operand.decoded_by_fill(stored.size_bits()),
                (true, false) => operand.converted_by_fill(),
                (false, _) => operand,
            };
            let operand = match item.cache {
                AttentionCacheKind::Pages { .. } => operand.without_register_fetch(),
                AttentionCacheKind::Sequences | AttentionCacheKind::Packed => operand,
            };
            operand.moved_on(hw)
        };
        [
            side(key, item.elements.key, served.elements.key),
            side(value, item.elements.value, served.elements.value),
        ]
    }

    /// [`CubeStagedAttentionMicrokernel::ring`].
    fn ring(&self, hw: &Hardware, item: &AttentionWorkItem, storage: &StageStorage) -> RingLayout {
        let cache = self.staged_cache(hw, item);
        let room = RingRoom {
            stage_bytes: cache
                .iter()
                .map(|operand| operand.bytes(hw, OperandSource::Direct, storage))
                .sum(),
            budget_bytes: hw.properties.hardware.max_shared_memory_size,
        };
        RingLayout::new(room, self.cube.pipelining, StagedOperand::ring_fill(&cache))
    }

    /// [`CubeStagedAttentionMicrokernel::shared_memory`].
    fn shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.walk_then_shared_memory(hw, item, storage, 0) + self.merge_bytes(item)
    }

    /// [`CubeStagedAttentionMicrokernel::walk_then_shared_memory`].
    fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        let cube = self.cube;
        let served = cube.served(item);
        let planes =
            cube.layout.planes() * cube.plane.window_bytes(&cube.layout.plane_item(served));
        let query = self.staged_query_bytes(hw, &served);
        planes + query + self.ring(hw, item, storage).bytes().max(after)
    }

    /// Bytes of shared memory the cube holds for its staged query on `hw`, or none where its
    /// planes hold their query in registers.
    fn staged_query_bytes(&self, hw: &Hardware, served: &AttentionWorkItem) -> usize {
        match self.cube.plane.query_holder() {
            QueryHolder::Stage => {
                let query = self.cube.staged_query_operand(served);
                query.bytes(
                    hw,
                    OperandSource::Direct,
                    &self.cube.query_storage(&query.space),
                )
            }
            QueryHolder::Registers => 0,
        }
    }

    /// Bytes of shared memory its planes that split the same rows' keys meet in once the walk
    /// ends; none where no planes split them. Windowed-score planes allocate their softmax state
    /// and cyclic output accumulator; fragment-score planes additionally hold per-plane scratch
    /// tiles used to publish each unit's rows into the shared softmax arrays.
    fn merge_bytes(&self, item: &AttentionWorkItem) -> usize {
        if self.cube.layout.planes_along_keys == 1 {
            return 0;
        }
        match self.cube.plane.score_holder_kind() {
            ScoreHolder::Window => self.window_merge_bytes(item),
            ScoreHolder::Fragments => self.fragment_merge_bytes(item),
        }
    }

    /// Merge shared-memory bytes for windowed-score planes splitting keys.
    fn window_merge_bytes(&self, item: &AttentionWorkItem) -> usize {
        let layout = self.cube.layout;
        let seq_q = self.cube.plane.seq_q();
        let rows = layout.row_groups() * seq_q;
        let softmax = 2 * layout.planes_along_keys * seq_q;
        (rows * item.val_dim + softmax) * item.sum.size()
    }

    /// Merge shared-memory bytes for fragment-score planes splitting keys.
    fn fragment_merge_bytes(&self, item: &AttentionWorkItem) -> usize {
        let layout = self.cube.layout;
        let seq_q = self.cube.plane.seq_q();
        let elem = item.sum.size();
        let rows = layout.row_groups() * seq_q;
        let per_plane =
            layout.planes() * (seq_q * elem).next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let shared_state = (layout.row_groups() * layout.planes_along_keys * seq_q * elem)
            .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let sums = (rows * item.val_dim * elem).next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        2 * per_plane + 2 * shared_state + sums
    }

    /// [`CubeStagedAttentionMicrokernel::partial_bytes`].
    fn partial_bytes(&self, item: &AttentionWorkItem) -> usize {
        let elem = item.sum.size();
        let state = (self.cube.layout.row_groups() * self.cube.plane.seq_q() * elem)
            .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let out = if self.cube.layout.row_groups() == 1 {
            (self.cube.plane.seq_q() * item.val_dim * elem)
                .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES)
        } else {
            self.multi_group_partial_out_bytes(item)
        };
        out + 2 * state
    }

    /// Output scratch bytes for multi-row-group turn-by-turn partial drains through `smem_box()`.
    fn multi_group_partial_out_bytes(&self, item: &AttentionWorkItem) -> usize {
        let plane_val_dim = item.val_dim / self.cube.layout.planes_along_values;
        CopyEngine::TMA_STAGE_ALIGNMENT
            + (self.cube.plane.seq_q() * plane_val_dim * item.sum.size())
                .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES)
    }

    /// The settings it was resolved from.
    fn listed_as(&self) -> CubeStagedAttentionMicrokernelSettings {
        let cube = self.cube;
        let count = |count: usize| NonZeroUsize::new(count).expect("a resolved count is positive");
        CubeStagedAttentionMicrokernelSettings {
            plane: cube.plane.listed_as(),
            heads: count(cube.layout.heads),
            planes_along_queries: count(cube.layout.planes_along_queries),
            planes_along_keys: count(cube.layout.planes_along_keys),
            planes_along_values: count(cube.layout.planes_along_values),
            pipelining: cube.pipelining,
            layout: cube.stage_layout,
        }
    }

    /// One cube's staging of `item` over `cube_space`: its box of the query and every key and
    /// value of its walk, read once for all its planes, written once into shared memory and read
    /// from it by each group of planes holding different rows. Where it stages its query too, it
    /// writes its box of it once before the walk, and every plane reads its own rows of it on
    /// every stage.
    fn staging(&self, item: &AttentionWorkItem, cube_space: &Space) -> CubeStaging {
        let mut staging = self.staging_count(item).staging(item, cube_space);
        let [query, keys, values] = staging.reads.as_slice() else {
            unreachable!("an attention staging reads its query, keys and values")
        };
        let staged = keys.bytes + values.bytes;
        let query = match self.cube.plane.query_holder() {
            QueryHolder::Stage => query.bytes,
            QueryHolder::Registers => 0,
        };
        let query_reads = staging.stages * self.cube.layout.planes_along_keys as u64 * query;
        staging.shared_writes = staged + query;
        staging.shared_reads = self.cube.layout.row_groups() as u64 * staged + query_reads;
        staging
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes.
    fn staging_count(&self, item: &AttentionWorkItem) -> AttentionStagingCount {
        let cube = self.cube;
        let fill = StagedOperand::stage_fill(&item.stage(cube.seq_kv(), cube.cache_order()));
        AttentionStagingCount {
            seq_kv: cube.seq_kv(),
            ring: cube.ring,
            engine: cube.engine,
            fill,
            runs: AttentionOperands {
                query: item.head_dim,
                key: item.head_dim,
                value: item.val_dim,
                out: item.val_dim,
            },
            readers: AttentionOperands {
                query: 1,
                key: 1,
                value: 1,
                out: 1,
            },
        }
    }

    /// `work` with the 32-bit registers one unit of `planes` holds while filling its share of a
    /// stage of keys and values ([`StagedOperand::fill_registers`]): none where an engine moves
    /// memory to memory.
    fn with_fill_registers(
        &self,
        work: Option<UnitWork>,
        item: &AttentionWorkItem,
        planes: CubePlanes,
    ) -> Option<UnitWork> {
        let cube = self.cube;
        let units = planes.count * planes.width;
        let fill = cube
            .served(item)
            .stage(cube.seq_kv(), cube.cache_order())
            .into_iter()
            .map(|operand| operand.filled_by(cube.engine).fill_registers(units))
            .fold(FillRegisters::default(), FillRegisters::beside);
        let registers = fill.in_ring(cube.ring) as u32;
        work.map(|work| UnitWork {
            registers: work.registers + registers,
            ..work
        })
    }
}

impl AttentionMicrokernel for CubeStagedAttentionMicrokernel {
    /// Its planes' microkernel's.
    fn cache_order(&self) -> CacheOrder {
        self.plane.cache_order()
    }

    /// Its planes' microkernel's.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.plane.served(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::plane::PlaneFragmentAttentionMicrokernelSettings;
    use crate::attention::{AttentionCacheKind, AttentionReading, G, Q};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn offering_f16(hw: Hardware, edge: u32) -> Hardware {
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: edge,
                n: edge,
                k: edge,
            }],
        )
    }

    fn f16_item() -> AttentionWorkItem {
        AttentionWorkItem {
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
        }
    }

    fn estimate_registers(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &CubeStagedAttentionMicrokernelSettings,
    ) -> (u32, u32, CubeStagedAttentionMicrokernel) {
        let microkernel = CubeStagedAttentionMicrokernel::best(hw, item, settings)
            .expect("the device runs this attention microkernel");
        let planes = CubePlanes {
            count: microkernel.layout().planes(),
            width: microkernel.units,
        };
        let cube_space = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, microkernel.layout.heads),
            (Q, microkernel.seq_q()),
            (S, 512),
            (D, item.head_dim),
            (DV, item.val_dim),
        ]);
        let empty = || KernelEstimate {
            cubes: Some(1),
            cube: CubeFootprint {
                units: (planes.count * planes.width) as u32,
                shared_memory: 0,
            },
            demand: None,
            staging: None,
            work: None,
        };
        let mut plane_only = empty();
        microkernel.plane.estimate(
            &microkernel.layout.plane_item(*item),
            &cube_space,
            planes,
            &mut plane_only,
        );
        let mut total = empty();
        microkernel.estimate(item, &cube_space, planes, &mut total);
        (
            plane_only.work.expect("plane sets work").registers,
            total.work.expect("cube sets work").registers,
            microkernel,
        )
    }

    /// The settings list each setting once on every device stub: a race never measures the same
    /// candidate twice, which merging the rings that differed only in where a waiting stage sat
    /// would otherwise do.
    #[test]
    fn the_settings_list_each_setting_once() {
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            let listed = CubeStagedAttentionMicrokernel::settings(&hw);
            for (index, settings) in listed.iter().enumerate() {
                assert!(
                    !listed[..index].contains(settings),
                    "{settings} is listed twice on {hw:?}"
                );
            }
        }
    }

    /// On a device whose units fill every stage, a single-stage unheld ring adds one stage's
    /// fetched lines (16×128 `f16` keys and values across 128 units: two 128-bit loads per operand
    /// per unit, 16 registers total).
    #[test]
    fn a_single_unit_filled_stage_counts_its_fetched_lines() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = f16_item();
        let (plane, total, microkernel) = estimate_registers(
            &hw,
            &item,
            &CubeStagedAttentionMicrokernelSettings {
                pipelining: Pipelining::SINGLE,
                ..CubeStagedAttentionMicrokernelSettings::DEFAULT
            },
        );
        assert_eq!(microkernel.engine, CopyEngine::Units);
        assert!(!microkernel.ring.held);
        assert_eq!(total - plane, 16);
    }

    /// On a device whose units fill every stage, a held ring adds fetched lines and load addresses
    /// for each waiting stage (20 registers per waiting stage for `f16_item()` over 128 units).
    #[test]
    fn a_held_unit_filled_ring_counts_every_waiting_stage() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = f16_item();
        let lead = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        let (plane_double, total_double, mk_double) = estimate_registers(
            &hw,
            &item,
            &CubeStagedAttentionMicrokernelSettings {
                pipelining: Pipelining::DOUBLE,
                ..lead
            },
        );
        let (plane_triple, total_triple, mk_triple) = estimate_registers(
            &hw,
            &item,
            &CubeStagedAttentionMicrokernelSettings {
                pipelining: Pipelining::TRIPLE,
                ..lead
            },
        );
        assert!(mk_double.ring.held);
        assert!(mk_triple.ring.held);
        assert_eq!(total_double - plane_double, 20);
        assert_eq!(total_triple - plane_triple, 40);
    }

    /// On a device whose copy engine fills stages memory-to-memory, `estimate` adds no unit
    /// registers at any pipeline depth.
    #[test]
    fn an_async_copy_stage_adds_no_fill_registers() {
        let item = f16_item();
        let lead = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        for hw in [
            offering_f16(devices::h100(), 16),
            offering_f16(devices::rtx_pro_6000(), 16),
        ] {
            for pipelining in [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE] {
                let (plane, total, microkernel) = estimate_registers(
                    &hw,
                    &item,
                    &CubeStagedAttentionMicrokernelSettings { pipelining, ..lead },
                );
                assert_eq!(microkernel.engine, CopyEngine::AsyncCopy);
                assert_eq!(total, plane, "{pipelining}");
            }
        }
    }

    /// Planes that split the keys of two groups of rows would merge their softmax state in the
    /// same slots: the cube declines them, naming the shared slots.
    #[test]
    fn planes_splitting_the_keys_of_two_row_groups_decline() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let settings = CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        assert_eq!(
            CubeStagedAttentionMicrokernel::best(&hw, &f16_item(), &settings).err(),
            Some(Decline::Unserved {
                why: CubeStagedAttentionMicrokernelSettings::ROW_GROUPS_SHARE_SLOTS
            })
        );
    }

    /// Planes that split the keys of two heads decline where the item's group holds both, naming
    /// the head and the plane fragments, and run where the group holds one.
    #[test]
    fn planes_splitting_the_keys_of_two_heads_decline_by_the_group() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let settings = CubeStagedAttentionMicrokernelSettings {
            heads: NonZeroUsize::new(2).unwrap(),
            ..split_keys(2)
        };
        assert_eq!(
            CubeStagedAttentionMicrokernel::best(&hw, &f16_item(), &settings).err(),
            Some(Decline::Unserved {
                why: CubeStagedAttentionMicrokernelSettings::SPLIT_KEYS_ON_ONE_HEAD
            })
        );
        let one_head = AttentionWorkItem {
            group: 1,
            ..f16_item()
        };
        assert!(CubeStagedAttentionMicrokernel::best(&hw, &one_head, &settings).is_ok());
    }

    /// Planes splitting the keys meet in every row's sum and in the maxima and sums of every
    /// plane's softmax state: four planes of sixteen rows over a value dim of 128, in `f32`.
    #[test]
    fn the_merge_counts_every_planes_softmax_state() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = f16_item();
        let microkernel = CubeStagedAttentionMicrokernel::best(&hw, &item, &split_keys(4))
            .expect("the device runs four planes along the keys");
        let rows = microkernel.plane.seq_q();
        let softmax = 2 * 4 * rows * item.sum.size();
        let sums = rows * item.val_dim * item.sum.size();
        assert_eq!(microkernel.plan().merge_bytes(&item), softmax + sums);
    }

    /// The merge its planes meet in reads the slots they leave: one for each plane along the
    /// keys, a row's work shared among a plane's units.
    #[test]
    fn planes_merge_reads_the_slots_attention_leaves() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = f16_item();
        let microkernel = CubeStagedAttentionMicrokernel::best(&hw, &item, &split_keys(2))
            .expect("the device runs two planes along the keys");
        let merge = microkernel.planes_merge(&item);
        assert_eq!(merge.splits(), microkernel.layout().planes_along_keys);
        assert_eq!(merge.units(), microkernel.units);
        assert_eq!(merge.queries(), microkernel.plane.seq_q());
        assert_eq!(merge.val_dim(), item.val_dim);
    }

    /// The lead with one head over `planes` planes along its keys, its score read through windows.
    fn split_keys(planes: usize) -> CubeStagedAttentionMicrokernelSettings {
        CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::new(planes).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        }
    }

    /// On an `f16`-only MMA device, `walk_then_shared_memory` budgets widened `f16` stage bytes
    /// for an `e4m3` cache rather than its narrower stored element size.
    #[test]
    fn walk_then_shared_memory_counts_widened_fp8_stage_bytes() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let f16 = f16_item();
        let fp8 = AttentionWorkItem {
            elements: AttentionOperands {
                key: E4M3,
                value: E4M3,
                ..f16.elements
            },
            ..f16
        };
        let settings = CubeStagedAttentionMicrokernelSettings {
            layout: StageLayout::Blocks,
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        let mk_f16 = CubeStagedAttentionMicrokernel::best(&hw, &f16, &settings)
            .expect("the device runs f16 fragment attention");
        let mk_fp8 = CubeStagedAttentionMicrokernel::best(&hw, &fp8, &settings)
            .expect("the device widens e4m3 stages to f16");
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk_fp8.seq_kv()),
            (D, fp8.head_dim),
            (DV, fp8.val_dim),
        ]);
        let storage = mk_fp8.stage_storage(&stage);
        assert_eq!(
            mk_fp8.walk_then_shared_memory(&hw, &fp8, &storage, 0),
            mk_f16.walk_then_shared_memory(&hw, &f16, &storage, 0),
        );
    }

    /// On a padded stage layout, decoding an `e4m3` cache to `f16` budgets packed-source row
    /// padding beyond plain `f16` padded stages.
    #[test]
    fn walk_then_shared_memory_counts_decoded_padded_row_slack() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let f16 = f16_item();
        let fp8 = AttentionWorkItem {
            elements: AttentionOperands {
                key: E4M3,
                value: E4M3,
                ..f16.elements
            },
            ..f16
        };
        let padded = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        let mk_f16_padded = CubeStagedAttentionMicrokernel::best(&hw, &f16, &padded)
            .expect("the device runs f16 padded fragment attention");
        let mk_fp8_padded = CubeStagedAttentionMicrokernel::best(&hw, &fp8, &padded)
            .expect("the device widens e4m3 padded stages to f16");
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk_fp8_padded.seq_kv()),
            (D, fp8.head_dim),
            (DV, fp8.val_dim),
        ]);
        let padded_storage = mk_fp8_padded.stage_storage(&stage);
        assert!(
            mk_fp8_padded.walk_then_shared_memory(&hw, &fp8, &padded_storage, 0)
                > mk_f16_padded.walk_then_shared_memory(&hw, &f16, &padded_storage, 0),
        );
    }

    /// A double-buffered paged cache cannot hold waiting stages in unit registers across a
    /// non-direct page table, so its shared-memory budget counts both slots of the ring.
    #[test]
    fn paged_double_buffered_cache_budgets_both_ring_slots() {
        let mut hw = offering_f16(devices::bare_strix_halo(), 16);
        devices::topology(&mut hw).max_shared_memory_size = 101_376;
        let mut paged = f16_item();
        paged.elements.key = E4M3;
        paged.cache = AttentionCacheKind::Pages { page_size: 64 };
        let settings = CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 8),
            heads: NonZeroUsize::new(4).unwrap(),
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::Blocks,
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        let mk = CubeStagedAttentionMicrokernel::best(&hw, &paged, &settings)
            .expect("paged double-buffered e4m3/f16 resolves");
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk.seq_kv()),
            (D, paged.head_dim),
            (DV, paged.val_dim),
        ]);
        let storage = mk.stage_storage(&stage);
        let smem = mk.walk_then_shared_memory(&hw, &paged, &storage, 0);
        assert!(
            smem > hw.properties.hardware.max_shared_memory_size,
            "expected both ring slots to exceed 101376 B, got {smem}"
        );
    }

    /// Single-row-group fragment partial scratch allocates one cube-scoped `[1, seq_q, val_dim]`
    /// output window (no `TMA_STAGE_ALIGNMENT` slack) and two 128-byte-aligned softmax state
    /// buffers so every value plane drains in parallel.
    #[test]
    fn fragment_partial_bytes_aligns_window_and_state_to_128_bytes() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = AttentionWorkItem {
            group: 6,
            head_dim: 256,
            val_dim: 256,
            ..f16_item()
        };
        let settings = CubeStagedAttentionMicrokernelSettings {
            heads: NonZeroUsize::MIN,
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        let cube = CubeStagedAttentionMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs a 16x16 f16 fragment cube");
        // 16 * 256 * 4 = 16384 (already 128-byte aligned); state = 16 * 4 = 64 -> 128 each.
        assert_eq!(cube.partial_bytes(&item), 16_384 + 2 * 128);
    }

    /// Adding head or query planes scales only the aligned softmax state buffers while keeping
    /// the fragment output window at a single plane.
    #[test]
    fn fragment_partial_bytes_keeps_single_plane_window_across_row_groups() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = AttentionWorkItem {
            group: 6,
            head_dim: 256,
            val_dim: 256,
            ..f16_item()
        };
        let settings = CubeStagedAttentionMicrokernelSettings {
            heads: NonZeroUsize::new(6).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        let cube = CubeStagedAttentionMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs a 6-head 16x16 f16 fragment cube");
        // TMA slack (1024) + 16 * 256 * 4 = 16384; state = 6 * 16 * 4 = 384 (multiple of 128) each.
        assert_eq!(
            cube.partial_bytes(&item),
            CopyEngine::TMA_STAGE_ALIGNMENT + 16_384 + 2 * 384
        );
    }

    /// Splitting `val_dim = 512` across 2 planes cuts the per-thread register estimate by 192
    /// (128 `O` accumulator + 64 `V` fragments) while keeping `DOUBLE`-buffered compact stages
    /// within 99 KiB on SM120.
    #[test]
    fn planes_along_values_cuts_d512_registers_and_fits_sm120() {
        let shape = |m, n, k| cubecl::features::MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [shape(16, 8, 16), shape(16, 8, 8)],
        );
        let item = AttentionWorkItem {
            group: 8,
            head_dim: 512,
            val_dim: 512,
            ..f16_item()
        };
        let unsplit = CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 2),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::MIN,
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::SwizzledBlocks,
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        let split = CubeStagedAttentionMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..unsplit
        };
        let (_plane_unsplit, regs_unsplit, _) = estimate_registers(&hw, &item, &unsplit);
        let (_plane_split, regs_split, mk_split) = estimate_registers(&hw, &item, &split);
        let stage = Space::new(&[(B, 1), (KV, 1), (S, mk_split.seq_kv()), (D, 512), (DV, 512)]);
        let smem = mk_split.shared_memory(&hw, &item, &mk_split.stage_storage(&stage));
        assert_eq!(
            regs_unsplit - regs_split,
            192,
            "halving val_dim 512->256 saves 128 O acc + 64 V fragment regs/thread (got {regs_unsplit} -> {regs_split})"
        );
        assert_eq!(
            smem, 98_304,
            "1x2 staged Q (32 KiB) + DOUBLE K/V (64 KiB) = 96 KiB"
        );
        assert!(
            smem <= hw.properties.hardware.max_shared_memory_size,
            "smem {smem} exceeds {}",
            hw.properties.hardware.max_shared_memory_size
        );
    }

    /// Splitting both keys and values across planes succeeds on manual-MMA hardware
    /// (`ScoreHolder::Fragments`) and declines on CMMA-only hardware (`ScoreHolder::Window`), and
    /// `planes_along_values` that does not divide `val_dim` yields no candidate.
    #[test]
    fn planes_along_values_composes_with_split_keys_on_manual_mma_and_declines_otherwise() {
        let cmma_hw = offering_f16(devices::bare_strix_halo(), 16);
        let shape = |m, n, k| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let manual_hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [shape(16, 8, 16), shape(16, 8, 8)],
        );
        let both = CubeStagedAttentionMicrokernelSettings {
            heads: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        assert!(CubeStagedAttentionMicrokernel::best(&cmma_hw, &f16_item(), &both).is_err());
        let resolved = CubeStagedAttentionMicrokernel::best(&manual_hw, &f16_item(), &both)
            .expect("manual-MMA fragment attention composes split keys and values");
        assert_eq!(resolved.plane().score_holder_kind(), ScoreHolder::Fragments);
        assert_eq!(resolved.layout().planes_along_keys, 2);
        assert_eq!(resolved.layout().planes_along_values, 2);

        let window_both = CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            ..both
        };
        assert_eq!(
            CubeStagedAttentionMicrokernel::decline(&window_both),
            CubeStagedAttentionMicrokernelSettings::SPLIT_KEYS_AND_VALUES
        );
        assert!(
            CubeStagedAttentionMicrokernel::best(&manual_hw, &f16_item(), &window_both).is_err()
        );

        let indivisible = CubeStagedAttentionMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(3).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        assert!(
            CubeStagedAttentionMicrokernel::best(&manual_hw, &f16_item(), &indivisible).is_err()
        );

        // CMMA-only device (no manual MMA) falls back to ScoreHolder::Window, which declines
        // `planes_along_values > 1` because its score scratch is indexed by `[G, Q, S]`.
        let window_only = CubeStagedAttentionMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedAttentionMicrokernelSettings::DEFAULT
        };
        assert!(CubeStagedAttentionMicrokernel::best(&cmma_hw, &f16_item(), &window_only).is_err());
    }
}
