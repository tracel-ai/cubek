use crate::dual_contract::cube::{CubePlaneLayout, CubeStagedDualContractMicrokernelSettings};
use crate::dual_contract::plane::{LhsHolder, PlaneFragmentDualContractMicrokernel, ScoreHolder};
use crate::dual_contract::{
    B, CacheOrder, D, DV, DualContractCacheKind, DualContractMicrokernel, DualContractOperand,
    DualContractOperands, DualContractStagingCount, DualContractWorkItem, InterleavedStepTurn, KV,
    S, StepBias, StepRange,
};
use crate::online_softmax_merge::SplitStateBox;
use crate::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, VectorRequirement, Vectorization};
use cubecl::tile::stage::{FragmentLoads, Pipelining, RingRoom, RingShape};
use cubecl::tile::{Dimension, Levels, Partitioning, Region, Space, StageStorage, Tile};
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
pub struct CubeStagedDualContractMicrokernel {
    /// What each plane runs on its rows.
    #[cube(comptime)]
    plane: PlaneFragmentDualContractMicrokernel,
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
impl CubeStagedDualContractMicrokernel {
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
    pub fn dual_contract<EA: Float, EV: Float>(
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
        microkernel::cube_staged_dual_contract_microkernel::<EA, EV>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            bias,
            steps,
            scale,
            comptime!(CubeStagedDualContractMicrokernel {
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

impl CubeStagedDualContractMicrokernel {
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
    pub fn plane(&self) -> PlaneFragmentDualContractMicrokernel {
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
    pub fn staged_query(&self, item: &DualContractWorkItem) -> StagedOperand {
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
    /// - Counts every byte its [`dual_contract`](Self::dual_contract) task declares in shared memory.
    pub fn shared_memory(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.plan().shared_memory(hw, item, storage)
    }
}

/// Its planes and ring.
impl core::fmt::Display for CubeStagedDualContractMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.plane, self.plan().listed_as())
    }
}

impl Microkernel for CubeStagedDualContractMicrokernel {
    type WorkItem = DualContractWorkItem;
    type Settings = CubeStagedDualContractMicrokernelSettings;
    type Operand = DualContractOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the staged cube attention needs plane fragments the device runs \
         and a plane width the device commits to";

    /// Its lead's list ([`CubeStagedDualContractMicrokernelSettings::listed`]).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedDualContractMicrokernelSettings::DEFAULT.listed(hw)
    }

    /// The plane fragments' candidates, a plane each for every head the cube holds along every
    /// plane of its queries, keys, and values, the ring resolved against the stages the cube's
    /// units fill. Windowed-score planes (`ScoreHolder::Window`) hold all values in one plane and
    /// require one row group when splitting keys; fragment-score planes (`ScoreHolder::Fragments`)
    /// compose splitting along keys (up to
    /// [`CubeStagedDualContractMicrokernelSettings::MAX_FRAGMENT_SPLIT_KEYS_COUNT`] planes and
    /// [`CubeStagedDualContractMicrokernelSettings::MAX_FRAGMENT_MERGE_QUERY_COUNT`] queries per
    /// plane), values, and row groups freely.
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        CubeStagedDualContractPlan::candidates(hw, item, settings)
    }

    /// Why its planes that split the keys cannot merge their rows at `settings`, else the plane
    /// fragments' reason.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.decline()
    }

    /// Its planes', whose reads its ring copies. Fragment-ahead pipelining loads single fragments
    /// per cell, so staged values stay within a single fragment's edge along `DV`.
    fn vectorize(
        &self,
        cube_space: &Space,
        vectorization: &mut Vectorization<DualContractOperand>,
    ) {
        self.plane.vectorize(cube_space, vectorization);
        if self.pipelining.fragments != FragmentLoads::Whole {
            vectorization.require(VectorRequirement::Access {
                operand: DualContractOperand::Rhs1,
                elements: self.plane.out_edge_len(),
            });
        }
    }

    /// Its planes' work, and the staging, which it places: its box of the query, and every key and
    /// value of the walk in runs of a row each, once for all its planes.
    fn estimate(
        &self,
        item: &DualContractWorkItem,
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
impl CubeStagedDualContractMicrokernel {
    /// [`HypercubeStagedDualContractMicrokernel::dual_contract_partial`](crate::dual_contract::hypercube::HypercubeStagedDualContractMicrokernel::dual_contract_partial)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_contract_partial<EA: Float, EV: Float, N: Size>(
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
    ) -> SplitStateBox {
        microkernel::cube_staged_dual_contract_partial_microkernel::<EA, EV, N>(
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
            comptime!(CubeStagedDualContractMicrokernel {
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

    /// [`HypercubeStagedDualContractMicrokernel::dual_contract_last_arrival`](crate::dual_contract::hypercube::HypercubeStagedDualContractMicrokernel::dual_contract_last_arrival)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_contract_last_arrival<EA: Float, EV: Float, E: Float, N: Size>(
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
        let run_queries = slot_max.shape(3);
        microkernel::cube_staged_dual_contract_last_arrival_microkernel::<EA, EV, E, N>(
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
            run_queries,
            false,
            comptime!(CubeStagedDualContractMicrokernel {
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

    /// [`HypercubeStagedDualContractMicrokernel::dual_contract_last_arrival_in_run`](crate::dual_contract::hypercube::HypercubeStagedDualContractMicrokernel::dual_contract_last_arrival_in_run)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_contract_last_arrival_in_run<EA: Float, EV: Float, E: Float, N: Size>(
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
        run_queries: usize,
        #[comptime] splits: usize,
        #[comptime] storage: StageStorage,
    ) {
        microkernel::cube_staged_dual_contract_last_arrival_microkernel::<EA, EV, E, N>(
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
            run_queries,
            true,
            comptime!(CubeStagedDualContractMicrokernel {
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

    /// [`HypercubeStagedDualContractMicrokernel::dual_contract_shared`](crate::dual_contract::hypercube::HypercubeStagedDualContractMicrokernel::dual_contract_shared)
    /// on this cube, one plane along its keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_contract_shared<EA: Float, EV: Float, E: Float, N: Size>(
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
        microkernel::cube_staged_dual_contract_shared_microkernel::<EA, EV, E, N>(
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
            comptime!(CubeStagedDualContractMicrokernel {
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

impl CubeStagedDualContractMicrokernel {
    /// The query as it stages it once for its walk: its heads' rows over the whole head dim.
    pub(crate) fn staged_query_operand(&self, item: &DualContractWorkItem) -> StagedOperand {
        item.staged_query(self.layout.heads, self.seq_q())
    }

    /// Its stages of keys and values of `item`, each moved by the engine the tile chooses for it
    /// on `hw` ([`StagedOperand::moved_on`]).
    pub(crate) fn staged_cache(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
    ) -> [StagedOperand; 2] {
        self.plan().staged_cache(hw, item)
    }

    /// How the tile lays out its ring of keys and values of `item` on `hw`, each held as
    /// `storage`: the settings' stages in flight, in a slot each, or behind two slots where its
    /// units fill every stage and hold the next in their registers.
    pub(crate) fn ring(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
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
    ///   `after` aligned up to 128 bytes past the persistent walk allocations and overlapping the
    ///   freed stage ring.
    pub(crate) fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        self.plan()
            .walk_then_shared_memory(hw, item, storage, after)
    }

    /// The merge its planes that split the same rows' keys meet in, over `item`'s value dim: a
    /// slot for each of those planes, a merged row's work shared among a plane's units.
    pub(crate) fn planes_merge(
        &self,
        item: &DualContractWorkItem,
    ) -> PlaneOnlineSoftmaxMergeMicrokernel {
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
    pub(crate) fn partial_bytes(&self, item: &DualContractWorkItem) -> usize {
        self.plan().partial_bytes(item)
    }

    /// [`planes_merge`](Self::planes_merge) over `val_dim` elements a row.
    fn planes_merge_over(&self, val_dim: usize) -> PlaneOnlineSoftmaxMergeMicrokernel {
        let splits = self.layout.planes_along_keys;
        PlaneOnlineSoftmaxMergeMicrokernel::counted(self.units, val_dim, splits, self.plane.seq_q())
    }

    /// What its host functions compute from its resolved values.
    fn plan(&self) -> CubeStagedDualContractPlan<'_> {
        CubeStagedDualContractPlan { cube: self }
    }

    /// This cube as the tile runs it on `hw` for `item`: its ring laid out as the tile lays it,
    /// and its stages filled by the engine the tile picks.
    fn placed_on(self, hw: &Hardware, item: &DualContractWorkItem) -> Self {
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
struct CubeStagedDualContractPlan<'a> {
    pub cube: &'a CubeStagedDualContractMicrokernel,
}

impl CubeStagedDualContractPlan<'_> {
    /// [`CubeStagedDualContractMicrokernel::candidates`].
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &CubeStagedDualContractMicrokernelSettings,
    ) -> impl Iterator<Item = CubeStagedDualContractMicrokernel> {
        let layout = settings.plane_layout().within_group(item.group);
        let units = hw
            .plane_dim()
            .ok()
            .filter(|_| item.val_dim.is_multiple_of(layout.planes_along_values));
        let (pipelining, stage_layout) = (settings.pipelining, settings.layout);
        let planes = units
            .map(|units| {
                let plane_item = layout.plane_item(*item);
                PlaneFragmentDualContractMicrokernel::candidates(hw, &plane_item, &settings.plane)
                    .filter(|plane| Self::admits_plane(plane, layout))
                    .map(|plane| {
                        CubeStagedDualContractMicrokernel {
                            plane,
                            layout,
                            pipelining,
                            stage_layout,
                            ring: DualContractStagingCount::UNPIPELINED,
                            engine: CopyEngine::Units,
                            units: units as usize,
                        }
                        .placed_on(hw, item)
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        planes.into_iter()
    }

    /// Whether `plane` can run under `layout` within the unrolled intra-cube fragment-merge bounds.
    fn admits_plane(plane: &PlaneFragmentDualContractMicrokernel, layout: CubePlaneLayout) -> bool {
        let holder = plane.score_holder_kind();
        let within_unroll_bound = layout.planes_along_keys == 1
            || holder != ScoreHolder::Fragments
            || (layout.planes_along_keys
                <= CubeStagedDualContractMicrokernelSettings::MAX_FRAGMENT_SPLIT_KEYS_COUNT
                && plane.seq_q()
                    <= CubeStagedDualContractMicrokernelSettings::MAX_FRAGMENT_MERGE_QUERY_COUNT);
        layout.admits_score_holder(holder) && within_unroll_bound
    }

    /// [`CubeStagedDualContractMicrokernel::tiling`].
    fn tiling(&self) -> Levels {
        self.cube
            .plane
            .tiling()
            .planes(&self.cube.layout.active_counts())
    }

    /// Its stages of keys and values of `item`, classified by cache kind and widening fill before
    /// selecting a device copy engine.
    fn cache_operands(&self, item: &DualContractWorkItem) -> [StagedOperand; 2] {
        let served = self.cube.served(item);
        let [key, value] = served.stage(self.cube.seq_kv(), self.cube.cache_order());
        let side = |operand: StagedOperand,
                    stored: ElemType,
                    read: ElemType,
                    contracted: Dimension| {
            let operand = operand.contracted_along(contracted);
            match (item.cache, stored != read) {
                // Its sides are stated at the element they decode to, which reads as a plain copy.
                (DualContractCacheKind::Packed, _) => operand.converted_by_fill(),
                (_, true) => operand.unscaled_decoded_from_bits(stored.size_bits()),
                (DualContractCacheKind::Pages { .. }, false) => operand.without_register_fetch(),
                (DualContractCacheKind::Sequences, false) => operand,
            }
        };
        [
            side(key, item.elements.rhs0, served.elements.rhs0, D),
            side(value, item.elements.rhs1, served.elements.rhs1, S),
        ]
    }

    /// [`CubeStagedDualContractMicrokernel::staged_cache`].
    fn staged_cache(&self, hw: &Hardware, item: &DualContractWorkItem) -> [StagedOperand; 2] {
        self.cache_operands(item)
            .map(|operand| operand.moved_on(hw))
    }

    /// [`CubeStagedDualContractMicrokernel::ring`].
    fn ring(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
    ) -> RingLayout {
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

    /// [`CubeStagedDualContractMicrokernel::shared_memory`].
    fn shared_memory(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.walk_then_shared_memory(hw, item, storage, 0) + self.merge_bytes(item)
    }

    /// [`CubeStagedDualContractMicrokernel::walk_then_shared_memory`].
    fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        let cube = self.cube;
        let served = cube.served(item);
        let planes =
            cube.layout.planes() * cube.plane.window_bytes(&cube.layout.plane_item(served));
        let query = self.staged_query_bytes(hw, &served);
        let prefix = planes + query;
        let ring = self.ring(hw, item, storage).bytes();
        if after == 0 {
            prefix + ring
        } else {
            (prefix + ring).max(prefix.next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES) + after)
        }
    }

    /// Bytes of shared memory the cube holds for its staged query on `hw`, or none where its
    /// planes hold their query in registers.
    fn staged_query_bytes(&self, hw: &Hardware, served: &DualContractWorkItem) -> usize {
        match self.cube.plane.query_holder() {
            LhsHolder::Stage => {
                let query = self.cube.staged_query_operand(served);
                query.bytes(
                    hw,
                    OperandSource::Direct,
                    &self.cube.query_storage(&query.space),
                )
            }
            LhsHolder::Registers => 0,
        }
    }

    /// Bytes of shared memory its planes that split the same rows' keys meet in once the walk
    /// ends; none where no planes split them. Windowed-score planes allocate their softmax state
    /// and cyclic output accumulator; fragment-score planes additionally hold per-plane scratch
    /// tiles used to publish each unit's rows into the shared softmax arrays.
    fn merge_bytes(&self, item: &DualContractWorkItem) -> usize {
        if self.cube.layout.planes_along_keys == 1 {
            return 0;
        }
        match self.cube.plane.score_holder_kind() {
            ScoreHolder::Window => self.window_merge_bytes(item),
            ScoreHolder::Fragments => self.fragment_merge_bytes(item),
        }
    }

    /// Merge shared-memory bytes for windowed-score planes splitting keys.
    fn window_merge_bytes(&self, item: &DualContractWorkItem) -> usize {
        let layout = self.cube.layout;
        let seq_q = self.cube.plane.seq_q();
        let rows = layout.row_groups() * seq_q;
        let softmax = 2 * layout.planes_along_keys * seq_q;
        (rows * item.val_dim + softmax) * item.sum.size()
    }

    /// Merge shared-memory bytes for fragment-score planes splitting keys.
    fn fragment_merge_bytes(&self, item: &DualContractWorkItem) -> usize {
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

    /// [`CubeStagedDualContractMicrokernel::partial_bytes`].
    fn partial_bytes(&self, item: &DualContractWorkItem) -> usize {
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
    fn multi_group_partial_out_bytes(&self, item: &DualContractWorkItem) -> usize {
        let plane_val_dim = item.val_dim / self.cube.layout.planes_along_values;
        CopyEngine::TMA_STAGE_ALIGNMENT
            + (self.cube.plane.seq_q() * plane_val_dim * item.sum.size())
                .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES)
    }

    /// The settings it was resolved from.
    fn listed_as(&self) -> CubeStagedDualContractMicrokernelSettings {
        let cube = self.cube;
        let count = |count: usize| NonZeroUsize::new(count).expect("a resolved count is positive");
        CubeStagedDualContractMicrokernelSettings {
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
    fn staging(&self, item: &DualContractWorkItem, cube_space: &Space) -> CubeStaging {
        let mut staging = self.staging_count(item).staging(item, cube_space);
        let [query, keys, values] = staging.reads.as_slice() else {
            unreachable!("an attention staging reads its query, keys and values")
        };
        let staged = keys.bytes + values.bytes;
        let query = match self.cube.plane.query_holder() {
            LhsHolder::Stage => query.bytes,
            LhsHolder::Registers => 0,
        };
        let query_reads = staging.stages * self.cube.layout.planes_along_keys as u64 * query;
        staging.shared_writes = staged + query;
        staging.shared_reads = self.cube.layout.row_groups() as u64 * staged + query_reads;
        staging
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes.
    fn staging_count(&self, item: &DualContractWorkItem) -> DualContractStagingCount {
        let cube = self.cube;
        let fill = StagedOperand::stage_fill(&self.cache_operands(item));
        DualContractStagingCount {
            seq_kv: cube.seq_kv(),
            ring: cube.ring,
            engine: cube.engine,
            fill,
            runs: DualContractOperands {
                lhs: item.head_dim,
                rhs0: item.head_dim,
                rhs1: item.val_dim,
                out: item.val_dim,
            },
            readers: DualContractOperands {
                lhs: 1,
                rhs0: 1,
                rhs1: 1,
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
        item: &DualContractWorkItem,
        planes: CubePlanes,
    ) -> Option<UnitWork> {
        let cube = self.cube;
        let units = planes.count * planes.width;
        let fill = self
            .cache_operands(item)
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

impl DualContractMicrokernel for CubeStagedDualContractMicrokernel {
    /// Its planes' microkernel's.
    fn cache_order(&self) -> CacheOrder {
        self.plane.cache_order()
    }

    /// Its planes' microkernel's.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        self.plane.served(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::plane::PlaneFragmentDualContractMicrokernelSettings;
    use crate::dual_contract::{DualContractCacheKind, DualContractReading, G, Q};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::{Decline, MoveFill};
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices;
    use cubek_std::microkernel::{CubeFootprint, StagedContraction};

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

    fn f16_item() -> DualContractWorkItem {
        DualContractWorkItem {
            elements: DualContractOperands {
                lhs: F16,
                rhs0: F16,
                rhs1: F16,
                out: F16,
            },
            sum: F32,
            reading: DualContractReading::Rounded,
            cache: DualContractCacheKind::Sequences,
            group: 4,
            head_dim: 128,
            val_dim: 128,
        }
    }

    fn estimate_registers(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &CubeStagedDualContractMicrokernelSettings,
    ) -> (u32, u32, CubeStagedDualContractMicrokernel) {
        let microkernel = CubeStagedDualContractMicrokernel::best(hw, item, settings)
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
            let listed = CubeStagedDualContractMicrokernel::settings(&hw);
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
            &CubeStagedDualContractMicrokernelSettings {
                pipelining: Pipelining::SINGLE,
                ..CubeStagedDualContractMicrokernelSettings::DEFAULT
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
        let lead = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        let (plane_double, total_double, mk_double) = estimate_registers(
            &hw,
            &item,
            &CubeStagedDualContractMicrokernelSettings {
                pipelining: Pipelining::DOUBLE,
                ..lead
            },
        );
        let (plane_triple, total_triple, mk_triple) = estimate_registers(
            &hw,
            &item,
            &CubeStagedDualContractMicrokernelSettings {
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
        let lead = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        for hw in [
            offering_f16(devices::h100(), 16),
            offering_f16(devices::rtx_pro_6000(), 16),
        ] {
            for pipelining in [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE] {
                let (plane, total, microkernel) = estimate_registers(
                    &hw,
                    &item,
                    &CubeStagedDualContractMicrokernelSettings { pipelining, ..lead },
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
        let settings = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        assert_eq!(
            CubeStagedDualContractMicrokernel::best(&hw, &f16_item(), &settings).err(),
            Some(Decline::Unserved {
                why: CubeStagedDualContractMicrokernelSettings::ROW_GROUPS_SHARE_SLOTS
            })
        );
    }

    /// Planes that split the keys of two heads decline where the item's group holds both, naming
    /// the head and the plane fragments, and run where the group holds one.
    #[test]
    fn planes_splitting_the_keys_of_two_heads_decline_by_the_group() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let settings = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::new(2).unwrap(),
            ..split_keys(2)
        };
        assert_eq!(
            CubeStagedDualContractMicrokernel::best(&hw, &f16_item(), &settings).err(),
            Some(Decline::Unserved {
                why: CubeStagedDualContractMicrokernelSettings::SPLIT_KEYS_ON_ONE_HEAD
            })
        );
        let one_head = DualContractWorkItem {
            group: 1,
            ..f16_item()
        };
        assert!(CubeStagedDualContractMicrokernel::best(&hw, &one_head, &settings).is_ok());
    }

    /// Planes splitting the keys meet in every row's sum and in the maxima and sums of every
    /// plane's softmax state: four planes of sixteen rows over a value dim of 128, in `f32`.
    #[test]
    fn the_merge_counts_every_planes_softmax_state() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = f16_item();
        let microkernel = CubeStagedDualContractMicrokernel::best(&hw, &item, &split_keys(4))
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
        let microkernel = CubeStagedDualContractMicrokernel::best(&hw, &item, &split_keys(2))
            .expect("the device runs two planes along the keys");
        let merge = microkernel.planes_merge(&item);
        assert_eq!(merge.splits(), microkernel.layout().planes_along_keys);
        assert_eq!(merge.units(), microkernel.units);
        assert_eq!(merge.queries(), microkernel.plane.seq_q());
        assert_eq!(merge.val_dim(), item.val_dim);
    }

    /// The lead with one head over `planes` planes along its keys, its score read through windows.
    fn split_keys(planes: usize) -> CubeStagedDualContractMicrokernelSettings {
        CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::new(planes).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        }
    }

    /// On an `f16`-only MMA device, `walk_then_shared_memory` budgets widened `f16` stage bytes
    /// for an `e4m3` cache rather than its narrower stored element size.
    #[test]
    fn walk_then_shared_memory_counts_widened_fp8_stage_bytes() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let f16 = f16_item();
        let fp8 = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16.elements
            },
            ..f16
        };
        let settings = CubeStagedDualContractMicrokernelSettings {
            layout: StageLayout::Blocks,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let mk_f16 = CubeStagedDualContractMicrokernel::best(&hw, &f16, &settings)
            .expect("the device runs f16 fragment attention");
        let mk_fp8 = CubeStagedDualContractMicrokernel::best(&hw, &fp8, &settings)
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
        let fp8 = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16.elements
            },
            ..f16
        };
        let padded = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        let mk_f16_padded = CubeStagedDualContractMicrokernel::best(&hw, &f16, &padded)
            .expect("the device runs f16 padded fragment attention");
        let mk_fp8_padded = CubeStagedDualContractMicrokernel::best(&hw, &fp8, &padded)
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
        paged.cache = DualContractCacheKind::Pages { page_size: 64 };
        let settings = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 8),
            heads: NonZeroUsize::new(4).unwrap(),
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::Blocks,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let mk = CubeStagedDualContractMicrokernel::best(&hw, &paged, &settings)
            .expect("a paged double-buffered f16 cache resolves");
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

    /// Units hold no stage they decode in registers while it waits, so a double-buffered cache
    /// takes both slots of its ring whether its fill decodes packed codes or widens `e4m3`.
    #[test]
    fn a_decoded_cache_takes_every_slot_of_its_ring() {
        let mut hw = offering_f16(devices::bare_strix_halo(), 16);
        devices::topology(&mut hw).max_shared_memory_size = 101_376;
        let mut packed = f16_item();
        packed.cache = DualContractCacheKind::Packed;
        let mut widened = f16_item();
        widened.elements.rhs0 = E4M3;
        widened.elements.rhs1 = E4M3;
        let settings = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 8),
            heads: NonZeroUsize::new(4).unwrap(),
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::Blocks,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let slots = |item: &DualContractWorkItem| {
            CubeStagedDualContractMicrokernel::best(&hw, item, &settings)
                .map(|microkernel| microkernel.ring.slot_count)
        };
        assert_eq!(slots(&f16_item()), Ok(1));
        assert_eq!(slots(&packed), Ok(2));
        assert_eq!(slots(&widened), Ok(2));
    }

    /// Single-row-group fragment partial scratch allocates one cube-scoped `[1, seq_q, val_dim]`
    /// output window (no `TMA_STAGE_ALIGNMENT` slack) and two 128-byte-aligned softmax state
    /// buffers so every value plane drains in parallel.
    #[test]
    fn fragment_partial_bytes_aligns_window_and_state_to_128_bytes() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = DualContractWorkItem {
            group: 6,
            head_dim: 256,
            val_dim: 256,
            ..f16_item()
        };
        let settings = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::MIN,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let cube = CubeStagedDualContractMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs a 16x16 f16 fragment cube");
        // 16 * 256 * 4 = 16384 (already 128-byte aligned); state = 16 * 4 = 64 -> 128 each.
        assert_eq!(cube.partial_bytes(&item), 16_384 + 2 * 128);
    }

    /// Adding head or query planes scales only the aligned softmax state buffers while keeping
    /// the fragment output window at a single plane.
    #[test]
    fn fragment_partial_bytes_keeps_single_plane_window_across_row_groups() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let item = DualContractWorkItem {
            group: 6,
            head_dim: 256,
            val_dim: 256,
            ..f16_item()
        };
        let settings = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::new(6).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let cube = CubeStagedDualContractMicrokernel::best(&hw, &item, &settings)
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
        let item = DualContractWorkItem {
            group: 8,
            head_dim: 512,
            val_dim: 512,
            ..f16_item()
        };
        let unsplit = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 2),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::MIN,
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::SwizzledBlocks,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let split = CubeStagedDualContractMicrokernelSettings {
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

    fn manual_mma_rtx_pro_6000() -> Hardware {
        let shape = |m, n, k| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [shape(16, 8, 16), shape(16, 8, 8)],
        )
    }

    /// Fragment-score planes compose splitting keys and values within one cube on manual-MMA
    /// hardware.
    #[test]
    fn fragment_score_composes_split_keys_and_values_on_manual_mma() {
        let manual_hw = manual_mma_rtx_pro_6000();
        let both = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let resolved = CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &both)
            .expect("manual-MMA fragment attention composes split keys and values");
        assert_eq!(resolved.plane().score_holder_kind(), ScoreHolder::Fragments);
        assert_eq!(resolved.layout().planes_along_keys, 2);
        assert_eq!(resolved.layout().planes_along_values, 2);
    }

    /// Fragment-score planes compose splitting keys across multiple row groups (`heads > 1`) and
    /// values simultaneously.
    #[test]
    fn fragment_score_composes_split_keys_across_multiple_row_groups() {
        let manual_hw = manual_mma_rtx_pro_6000();
        let multi_group = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::new(2).unwrap(),
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let resolved =
            CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &multi_group).expect(
                "manual-MMA fragment attention composes multi-row-group split keys and values",
            );
        assert_eq!(resolved.plane().score_holder_kind(), ScoreHolder::Fragments);
        assert_eq!(resolved.layout().row_groups(), 2);
        assert_eq!(resolved.layout().planes_along_keys, 2);
        assert_eq!(resolved.layout().planes_along_values, 2);
    }

    /// Windowed-score planes decline splitting values across planes whether keys are split or not,
    /// both when requested explicitly on manual-MMA hardware and when forced on CMMA-only hardware.
    #[test]
    fn window_score_declines_split_values_on_cmma_and_manual_mma() {
        let cmma_hw = offering_f16(devices::bare_strix_halo(), 16);
        let manual_hw = manual_mma_rtx_pro_6000();
        let window_split_values = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let window_both = CubeStagedDualContractMicrokernelSettings {
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            ..window_split_values
        };
        assert_eq!(
            CubeStagedDualContractMicrokernel::decline(&window_split_values),
            CubeStagedDualContractMicrokernelSettings::WINDOW_SPLITS_VALUES
        );
        assert_eq!(
            CubeStagedDualContractMicrokernel::decline(&window_both),
            CubeStagedDualContractMicrokernelSettings::WINDOW_SPLITS_VALUES
        );
        assert!(
            CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &window_split_values)
                .is_err()
        );
        assert!(
            CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &window_both).is_err()
        );
        let default_split_values = CubeStagedDualContractMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        assert!(
            CubeStagedDualContractMicrokernel::best(&cmma_hw, &f16_item(), &default_split_values)
                .is_err()
        );
    }

    /// `planes_along_values` that does not divide `val_dim` yields no candidate.
    #[test]
    fn planes_along_values_not_dividing_val_dim_declines() {
        let manual_hw = manual_mma_rtx_pro_6000();
        let indivisible = CubeStagedDualContractMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(3).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        assert!(
            CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &indivisible).is_err()
        );
    }

    /// Fragment-score intra-cube split-keys past the unroll bound declines cleanly.
    #[test]
    fn fragment_split_keys_past_unroll_bound_declines() {
        let manual_hw = manual_mma_rtx_pro_6000();
        let past_bound = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .querying(LhsHolder::Registers),
            heads: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::new(
                CubeStagedDualContractMicrokernelSettings::MAX_FRAGMENT_SPLIT_KEYS_COUNT + 1,
            )
            .unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        assert_eq!(
            CubeStagedDualContractMicrokernel::best(&manual_hw, &f16_item(), &past_bound).err(),
            Some(Decline::Unserved {
                why: CubeStagedDualContractMicrokernelSettings::FRAGMENT_SPLIT_KEYS_PAST_BOUND
            })
        );
    }

    /// Fragment-score intra-cube merge shared memory counts per-plane scratch tiles, shared
    /// softmax state across all row groups and splits, and the cyclic output buffer, each aligned
    /// to 128 bytes, and `shared_memory` includes it on top of the walk budget.
    #[test]
    fn fragment_merge_bytes_counts_per_plane_shared_state_and_sums() {
        let manual_hw = manual_mma_rtx_pro_6000();
        let item = f16_item();
        let settings = CubeStagedDualContractMicrokernelSettings {
            heads: NonZeroUsize::new(2).unwrap(),
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let mk = CubeStagedDualContractMicrokernel::best(&manual_hw, &item, &settings)
            .expect("multi-group fragment split-keys resolves");
        let seq_q = mk.plane.seq_q();
        let elem = item.sum.size();
        let per_plane =
            mk.layout.planes() * (seq_q * elem).next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let shared_state = (mk.layout.row_groups() * mk.layout.planes_along_keys * seq_q * elem)
            .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let sums = (mk.layout.row_groups() * seq_q * item.val_dim * elem)
            .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let expected_merge = 2 * per_plane + 2 * shared_state + sums;
        assert_eq!(mk.plan().merge_bytes(&item), expected_merge);

        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk.seq_kv()),
            (D, item.head_dim),
            (DV, item.val_dim),
        ]);
        let storage = mk.stage_storage(&stage);
        assert_eq!(
            mk.shared_memory(&manual_hw, &item, &storage),
            mk.walk_then_shared_memory(&manual_hw, &item, &storage, 0) + expected_merge
        );
    }

    /// When `planes + query` is not a multiple of 128 bytes and `after > 0`,
    /// `walk_then_shared_memory` rounds the prefix up to 128 bytes before adding `after`.
    #[test]
    fn walk_then_shared_memory_aligns_prefix_before_after_bytes() {
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::bare_strix_halo()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 4,
                n: 8,
                k: 8,
            }],
        );
        let item = DualContractWorkItem {
            group: 1,
            head_dim: 16,
            val_dim: 16,
            ..f16_item()
        };
        let settings = CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .held_in(ScoreHolder::Window),
            heads: NonZeroUsize::MIN,
            layout: StageLayout::Strided,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let mk = CubeStagedDualContractMicrokernel::best(&hw, &item, &settings)
            .expect("4x8x8 f16 strided window cube resolves");
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk.seq_kv()),
            (D, item.head_dim),
            (DV, item.val_dim),
        ]);
        let storage = mk.stage_storage(&stage);
        let ring = mk.ring(&hw, &item, &storage).bytes();
        let prefix = mk.walk_then_shared_memory(&hw, &item, &storage, 0) - ring;
        assert_ne!(prefix % PARTIAL_SCRATCH_ALIGNMENT_BYTES, 0);
        let after = ring;
        assert_eq!(
            mk.walk_then_shared_memory(&hw, &item, &storage, after),
            prefix.next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES) + after
        );
    }

    fn staged_cache_for(item: &DualContractWorkItem) -> [StagedOperand; 2] {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let mk = CubeStagedDualContractMicrokernel::best(
            &hw,
            item,
            &CubeStagedDualContractMicrokernelSettings::DEFAULT,
        )
        .expect("the device runs f16 fragment attention");
        mk.staged_cache(&hw, item)
    }

    #[test]
    fn staged_cache_marks_key_contracted_along_d_and_value_along_s() {
        let [key, value] = staged_cache_for(&f16_item());
        assert_eq!(key.contraction, Some(StagedContraction { contracted: D }));
        assert_eq!(value.contraction, Some(StagedContraction { contracted: S }));
    }

    #[test]
    fn staged_cache_marks_widened_float_cache_as_unscaled_decoded() {
        let fp8 = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16_item().elements
            },
            ..f16_item()
        };
        let [key, value] = staged_cache_for(&fp8);
        assert!(key.unscaled_decoded && value.unscaled_decoded);
        assert!(!key.register_fetchable && !value.register_fetchable);
        assert_eq!(key.fill, MoveFill::Decoded { value_bits: 8 });
        assert_eq!(value.fill, MoveFill::Decoded { value_bits: 8 });
    }

    #[test]
    fn staged_cache_leaves_matching_float_cache_unmarked() {
        let [key, value] = staged_cache_for(&f16_item());
        assert!(!key.unscaled_decoded && !value.unscaled_decoded);
        assert!(key.register_fetchable && value.register_fetchable);
        assert_eq!(key.fill, MoveFill::AsStored);
        assert_eq!(value.fill, MoveFill::AsStored);
    }

    #[test]
    fn staged_cache_converts_packed_cache_without_unscaled_decoded() {
        let packed = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16_item().elements
            },
            cache: DualContractCacheKind::Packed,
            ..f16_item()
        };
        let [key, value] = staged_cache_for(&packed);
        assert!(!key.unscaled_decoded && !value.unscaled_decoded);
        assert_eq!(key.fill, MoveFill::Converted);
        assert_eq!(value.fill, MoveFill::Converted);
    }

    #[test]
    fn staged_cache_disables_register_fetch_for_paged_cache() {
        let paged = DualContractWorkItem {
            cache: DualContractCacheKind::Pages { page_size: 64 },
            ..f16_item()
        };
        let [key, value] = staged_cache_for(&paged);
        assert!(!key.unscaled_decoded && !value.unscaled_decoded);
        assert!(!key.register_fetchable && !value.register_fetchable);
        assert_eq!(key.fill, MoveFill::AsStored);
        assert_eq!(value.fill, MoveFill::AsStored);
    }

    #[test]
    fn staging_count_reports_decoded_fill_for_widened_fp8_cache() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let fp8 = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16_item().elements
            },
            ..f16_item()
        };
        let mk = CubeStagedDualContractMicrokernel::best(
            &hw,
            &fp8,
            &CubeStagedDualContractMicrokernelSettings::DEFAULT,
        )
        .expect("the device widens e4m3 stages to f16");
        assert_eq!(
            mk.plan().staging_count(&fp8).fill,
            MoveFill::Decoded { value_bits: 8 }
        );
    }

    #[test]
    fn staging_count_reports_converted_fill_for_packed_cache() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let packed = DualContractWorkItem {
            cache: DualContractCacheKind::Packed,
            ..f16_item()
        };
        let mk = CubeStagedDualContractMicrokernel::best(
            &hw,
            &packed,
            &CubeStagedDualContractMicrokernelSettings::DEFAULT,
        )
        .expect("the device runs packed cache fragment attention");
        assert_eq!(mk.plan().staging_count(&packed).fill, MoveFill::Converted);
    }

    /// Widening an `e4m3` cache to `f16` fetches 8-bit words without a scale word (16×128 values
    /// across 128 units: two turns of 8×8-bit = 4 registers per operand, 8 total, rather than 16
    /// for a 16-bit `f16` stage).
    #[test]
    fn widened_fp8_cache_charges_stored_bit_width_fill_registers() {
        let hw = offering_f16(devices::bare_strix_halo(), 16);
        let fp8 = DualContractWorkItem {
            elements: DualContractOperands {
                rhs0: E4M3,
                rhs1: E4M3,
                ..f16_item().elements
            },
            ..f16_item()
        };
        let (plane, total, _) = estimate_registers(
            &hw,
            &fp8,
            &CubeStagedDualContractMicrokernelSettings {
                pipelining: Pipelining::SINGLE,
                ..CubeStagedDualContractMicrokernelSettings::DEFAULT
            },
        );
        assert_eq!(total - plane, 8);
    }

    /// On an element-wise strided-read target (`strix_halo`), a `PaddedBlocks` stage transposes
    /// values along their contracted `S` dimension with bank-conflict padding (8 elements per
    /// transposed row), enlarging the value stage beyond the untransposed key stage.
    #[test]
    fn transposed_value_stage_adds_padding_bytes_on_strix_halo() {
        let hw = devices::strix_halo();
        let item = f16_item();
        let settings = CubeStagedDualContractMicrokernelSettings {
            layout: StageLayout::PaddedBlocks,
            ..CubeStagedDualContractMicrokernelSettings::DEFAULT
        };
        let mk = CubeStagedDualContractMicrokernel::best(&hw, &item, &settings)
            .expect("strix_halo runs PaddedBlocks f16 fragment attention");
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (S, mk.seq_kv()),
            (D, item.head_dim),
            (DV, item.val_dim),
        ]);
        let storage = mk.stage_storage(&stage);
        let [key, value] = mk.staged_cache(&hw, &item);
        let key_bytes = key.bytes(&hw, OperandSource::Direct, &storage);
        let value_bytes = value.bytes(&hw, OperandSource::Direct, &storage);
        // Key is 16 × (128 + 8) × 2 B = 4352 B; transposed value is 128 × (16 + 8) × 2 B = 6144 B.
        assert_eq!(key_bytes, 16 * (128 + 8) * 2);
        assert_eq!(value_bytes, 128 * (16 + 8) * 2);
    }
}
