use crate::attention::cube::{
    CubeAttentionMicrokernelSettings, CubeAttentionPlane, CubePlaneLayout, CubePlaneReads,
};
use crate::attention::{
    AttentionCacheKind, AttentionMicrokernel, AttentionOperand, AttentionOperands,
    AttentionStagingCount, AttentionWorkItem, CacheOrder, G, Q, S,
};
use crate::matmul::cube::CubeStagedDelivery;
use crate::split_keys_merge::SlotShape;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Delivery, Vectorization};
use cubecl::tile::stage::Prefetch;
use cubecl::tile::{Dimension, Levels, Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::layout::stored::OuterScale;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel, StageRing, StagedOperand};

/// A box of queries of some heads of the group a cube owns: its planes each take the rows of one
/// head with its plane microkernel. Where its planes read a stage, the cube stages the keys and
/// values once for all of them — what makes a cube worth more than its planes, since every head
/// of the group reads the same keys; where they read keys where they lie, each plane reads its
/// own.
///
/// The cube owns the staging, its ring met on `sync_cube` and laid out as its settings say; each
/// plane takes every step into its rows, in windows of its own. Where planes split the keys, each
/// takes its block of every step, and the planes holding the same rows merge their partials before
/// the cube writes them; otherwise each plane writes its own rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeAttentionMicrokernel {
    pub plane: CubeAttentionPlane,
    pub settings: CubeAttentionMicrokernelSettings,
    /// Heads of the group a cube holds, a plane each: as many as the settings ask, and no more
    /// than the group has.
    pub heads: usize,
    /// The settings' ring as this device holds its stages of keys and values
    /// ([`StageRing::resolve`]).
    pub ring: StageRing,
    /// Who moves its stages of keys and values: the settings' delivery where the device and the
    /// ring take it and its planes read a stage, the cube's units otherwise. The lines' widths
    /// have the last word ([`delivery`](AttentionMicrokernel::delivery)).
    pub delivery: CubeStagedDelivery,
    /// Units of each plane, the device's plane width: what a merged row's work is shared among
    /// where planes split the same rows' keys.
    pub units: usize,
    /// Steps of keys a page of the cache holds, where the cube walks its keys a page at a time
    /// (`over_pages`).
    pub page_steps: Option<NonZeroUsize>,
}

impl CubeAttentionMicrokernel {
    /// This cube walking `item`'s paged cache a page at a time where its planes read keys where
    /// they lie and a page holds a whole number of its steps, more than one; otherwise still
    /// walking steps.
    pub(crate) fn over_pages(self, item: &AttentionWorkItem) -> Self {
        let keys = self.seq_kv();
        let page_steps = match (self.plane.reads(), item.cache) {
            (CubePlaneReads::Global, AttentionCacheKind::Pages { page_size })
                if page_size > keys && page_size.is_multiple_of(keys) =>
            {
                NonZeroUsize::new(page_size / keys)
            }
            _ => None,
        };
        Self { page_steps, ..self }
    }

    /// Keys one region of the cube's walk covers: a step, or a page where it walks over pages.
    pub fn region_keys(&self) -> usize {
        self.seq_kv() * self.page_steps.map_or(1, NonZeroUsize::get)
    }

    /// The levels inside one step of the cube's walk through `S`, which its routine's placement
    /// states: its heads and the planes along their queries and keys,
    /// each running the plane microkernel's box.
    pub fn tiling(&self) -> Levels {
        self.plane.tiling().planes(&self.planes())
    }

    /// Its planes along each dimension of its box: a plane for every head it holds, along every
    /// plane of a head's queries, along every plane of the same rows' keys.
    pub fn planes(&self) -> Vec<(Dimension, usize)> {
        vec![
            (G, self.heads),
            (Q, self.settings.planes_along_queries.get()),
            (S, self.settings.planes_along_keys.get()),
        ]
    }

    /// Query positions of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plane.seq_q() * self.settings.planes_along_queries.get()
    }

    /// Keys one stage of the ring holds: a block for every plane along them.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv() * self.settings.planes_along_keys.get()
    }

    /// How the slots its planes that split the same rows' keys leave their rows in lie, `value`
    /// elements a row: a slot for each of those planes, a merged row's work shared among a
    /// plane's units.
    pub fn merge_shape(&self, value: usize) -> SlotShape {
        SlotShape {
            units: self.units,
            val_dim: value,
            splits: self.settings.planes_along_keys.get(),
        }
    }

    /// How it lays its planes over its box.
    pub fn layout(&self) -> CubePlaneLayout {
        CubePlaneLayout {
            heads: self.heads,
            planes_along_queries: self.settings.planes_along_queries.get(),
            planes_along_keys: self.settings.planes_along_keys.get(),
        }
    }

    /// The storage a stage of keys and values over `stage` is held in: as the settings lay it
    /// out, blocked and arranged as its planes read it and its delivery fills it.
    pub fn stage_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .stage_storage(self.settings.layout, self.delivery.fills(), stage)
    }

    /// The settings' delivery as `hw` moves its stages over `ring`: the copy engine where it was
    /// asked for, the device has one and the ring takes the lines straight into shared memory,
    /// and its planes read a stage; the cube's units otherwise. A stage of attention is never a
    /// descriptor's: its operands bind no tensor map.
    fn resolve_delivery(&self, hw: &Hardware, ring: &StageRing) -> CubeStagedDelivery {
        let staged = self.plane.reads() == CubePlaneReads::Stage;
        match self.settings.delivery {
            CubeStagedDelivery::AsyncCopy
                if staged
                    && Delivery::AsyncPerUnit.runs_on(&hw.properties).is_ok()
                    && Delivery::AsyncPerUnit.holds(ring.prefetch).is_ok() =>
            {
                CubeStagedDelivery::AsyncCopy
            }
            CubeStagedDelivery::AsyncCopy | CubeStagedDelivery::Copy | CubeStagedDelivery::Tma => {
                CubeStagedDelivery::Copy
            }
        }
    }

    /// The storage its query, staged once over `stage`, is held in: as the settings lay out the
    /// stages of keys and values, blocked and arranged as its planes read it.
    pub fn query_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .query_storage(self.settings.layout, self.delivery.fills(), stage)
    }

    /// The query as it stages it once for its walk: its heads' rows over the whole head dim.
    pub fn staged_query(&self, item: &AttentionWorkItem) -> StagedOperand {
        item.staged_query(self.heads, self.seq_q())
    }

    /// Bytes of shared memory one cube holds alone on `hw`, its stages held as `storage`: what it
    /// walks with ([`walk_shared_memory`](Self::walk_shared_memory)), and where its planes that
    /// split the same rows' keys meet.
    pub fn shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.walk_shared_memory(hw, item, storage) + self.plane.merge_bytes(item, self.layout())
    }

    /// Bytes of shared memory one cube holds on `hw` while it walks: every plane's windows, and,
    /// where its planes read a stage, its box of the query once and each stage in flight of keys
    /// and values, held as `storage`.
    pub fn walk_shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> usize {
        self.walk_then_shared_memory(hw, item, storage, 0)
    }

    /// Bytes of shared memory one cube holds on `hw` to walk, as
    /// [`walk_shared_memory`](Self::walk_shared_memory), and then `after` bytes it declares once
    /// the walk has freed its stages, which take their bytes: where the cube walks its run once.
    /// A cube that walks a box at a time, in a loop, frees nothing what follows could take.
    pub fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        let planes = self.layout().planes() * self.plane.window_bytes(item);
        let (query, ring) = match self.plane.reads() {
            CubePlaneReads::Stage => {
                let query = match self.plane.stages_query() {
                    true => {
                        let query = self.staged_query(item);
                        query.bytes(hw, &self.query_storage(&query.space))
                    }
                    false => 0,
                };
                let stage: usize = item
                    .stage(self.seq_kv(), self.cache_order())
                    .iter()
                    .map(|operand| operand.bytes(hw, storage))
                    .sum();
                (query, self.ring.bytes(stage))
            }
            CubePlaneReads::Global => (0, 0),
        };
        planes + query + ring.max(after)
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes where it stages them, once for every group of planes holding
    /// different rows where each plane reads its own.
    fn staging(&self, item: &AttentionWorkItem) -> AttentionStagingCount {
        let (key, stages_in_flight, delivery, prefetch) = match self.plane.reads() {
            CubePlaneReads::Stage => (
                1,
                self.ring.stages_in_flight.get() as u32,
                self.delivery.fills(),
                self.ring.prefetch,
            ),
            CubePlaneReads::Global => (
                self.layout().row_groups() as u64,
                1,
                Delivery::SyncPerUnit,
                Prefetch::InSlots,
            ),
        };
        AttentionStagingCount {
            seq_kv: self.seq_kv(),
            stages_in_flight,
            delivery,
            prefetch,
            runs: AttentionOperands {
                query: item.head_dim,
                key: item.head_dim,
                value: item.val_dim,
                out: item.val_dim,
            },
            readers: AttentionOperands {
                query: 1,
                key,
                value: key,
                out: 1,
            },
        }
    }
}

/// Its planes and ring, and the steps a page holds where it walks pages.
impl core::fmt::Display for CubeAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.plane, self.settings)?;
        if let Some(steps) = self.page_steps {
            write!(f, " page_steps={steps}")?;
        }
        Ok(())
    }
}

impl Microkernel for CubeAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = CubeAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the cube attention needs a plane microkernel the device runs";

    /// The cube's settings over each kind of plane, fragments then shuffles, each list led by its
    /// kind's lead ([`CubeAttentionMicrokernelSettings::listed`]).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        [
            CubeAttentionMicrokernelSettings::FRAGMENT,
            CubeAttentionMicrokernelSettings::SHUFFLE,
        ]
        .into_iter()
        .flat_map(|lead| lead.listed(hw))
        .collect()
    }

    /// The plane microkernel's candidates, a plane each for every head the cube holds along every
    /// plane of its queries and of their keys, the ring resolved against the stages the cube's
    /// units fill.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let (heads, cube) = (settings.heads.get().min(item.group), *settings);
        CubeAttentionPlane::candidates(hw, item, &settings.plane)
            .into_iter()
            .filter_map(move |plane| {
                let requested = Self {
                    plane,
                    settings: cube,
                    heads,
                    ring: cube.ring,
                    delivery: CubeStagedDelivery::Copy,
                    units: hw.plane_dim().ok()? as usize,
                    page_steps: None,
                }
                .over_pages(item);
                let ring = cube.ring.resolve(
                    hw,
                    &requested
                        .served(item)
                        .stage(requested.seq_kv(), requested.cache_order()),
                    requested.layout().planes() * requested.units,
                );
                let delivery = requested.resolve_delivery(hw, &ring);
                Some(Self {
                    ring,
                    delivery,
                    ..requested
                })
            })
    }

    /// Its plane microkernel's reason: what the device lacks for planes of that kind.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.plane.decline()
    }

    /// Its planes', whose reads its ring copies where it stages them.
    fn vectorize(&self, cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        self.plane.vectorize(cube_space, vectorization);
    }

    /// Its plane microkernel's work, and the staging, which it places: its box of the query, and
    /// every key and value of the walk in runs of a row each, as many times over as it has
    /// readers.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, cube_space, planes, estimate);
        self.staging(item).count(item, cube_space, estimate);
        self.count_shared(estimate);
    }
}

impl CubeAttentionMicrokernel {
    /// Set the shared-memory traffic of `estimate`'s staging where the cube stages its keys and
    /// values: it writes every one of them once, and each group of planes holding different rows
    /// reads all of them. Where it stages its query too, it writes its box of it once before the
    /// walk, and every plane reads its own rows of it on every stage. Planes reading their own
    /// keys from global memory stage nothing.
    fn count_shared(&self, estimate: &mut KernelEstimate) {
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        if !matches!(self.plane.reads(), CubePlaneReads::Stage) {
            return;
        }
        let staged: u64 = staging.reads[1..].iter().map(|stream| stream.bytes).sum();
        let query = match self.plane.stages_query() {
            true => staging.reads[0].bytes,
            false => 0,
        };
        let query_reads = staging.stages * self.layout().planes_along_keys as u64 * query;
        staging.shared_writes = staged + query;
        staging.shared_reads = self.layout().row_groups() as u64 * staged + query_reads;
    }
}

impl AttentionMicrokernel for CubeAttentionMicrokernel {
    /// Its planes' microkernel's.
    fn cache_order(&self) -> CacheOrder {
        self.plane.cache_order()
    }

    /// Its planes' microkernel's.
    fn values_outer_scale(&self) -> OuterScale {
        self.plane.values_outer_scale()
    }

    /// Its planes' microkernel's.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.plane.served(item)
    }

    /// Its resolved delivery, the copy engine's only where it copies the keys' and the values'
    /// lines at `widths` whole ([`Delivery::moves_lines`]).
    fn delivery(&self, widths: &AttentionOperands<usize>, item: &AttentionWorkItem) -> Delivery {
        let served = self.served(item).elements;
        let copied = [AttentionOperand::Key, AttentionOperand::Value]
            .into_iter()
            .all(|operand| {
                // Bits rather than bytes: an `e2m1` value is half of one.
                let bits = widths.get(operand) * served.get(operand).size_bits();
                Delivery::AsyncPerUnit.moves_lines(bits).is_ok()
            });
        match self.delivery {
            CubeStagedDelivery::AsyncCopy if copied => CubeStagedDelivery::AsyncCopy.bound(),
            CubeStagedDelivery::AsyncCopy | CubeStagedDelivery::Copy | CubeStagedDelivery::Tma => {
                CubeStagedDelivery::Copy.bound()
            }
        }
    }

    /// The keys and values' ([`delivery`](Self::delivery)) where the settings ask for it
    /// ([`query_as_keys`](CubeAttentionMicrokernelSettings::query_as_keys)) and the copy engine
    /// takes the query's lines too, else its units'.
    fn query_delivery(
        &self,
        widths: &AttentionOperands<usize>,
        item: &AttentionWorkItem,
    ) -> Delivery {
        let bits = widths.query * self.served(item).elements.query.size_bits();
        let copied = Delivery::AsyncPerUnit.moves_lines(bits).is_ok();
        match self.settings.query_as_keys && copied {
            true => self.delivery(widths, item),
            false => Delivery::SyncPerUnit,
        }
    }
}
