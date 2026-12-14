use crate::attention::cube::{
    CubeAttentionMicrokernelSettings, CubeAttentionPlane, CubePlaneLayout, CubePlaneReads,
};
use crate::attention::{
    AttentionCacheKind, AttentionMicrokernel, AttentionOperand, AttentionOperands,
    AttentionStagingCount, AttentionWorkItem, CacheOrder, G, Q, S,
};
use crate::attention::{B, D, DV, KV};
use crate::split_keys_merge::SlotShape;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, Vectorization};
use cubecl::tile::stage::{RingRoom, RingShape};
use cubecl::tile::{Dimension, Levels, Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    CubePlanes, FillRegisters, KernelEstimate, Microkernel, OperandSource, RingLayout,
    StagedOperand,
};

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
    /// How the tile lays out its ring of keys and values on this device: the slots it takes and
    /// where the stages behind the one its planes take wait ([`ring`](Self::ring)).
    pub ring: RingShape,
    /// The engine the tile fills its stages of keys and values with on this device, the units
    /// where they move nothing through a stage.
    pub engine: CopyEngine,
    /// Units of each plane, the device's plane width: what a merged row's work is shared among
    /// where planes split the same rows' keys.
    pub units: usize,
    /// Steps of keys a page of the cache holds, where the cube walks its keys a page at a time
    /// (`over_pages`).
    pub page_steps: Option<NonZeroUsize>,
}

impl CubeAttentionMicrokernel {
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
    /// out, blocked and arranged as its planes read it. A stage of attention is never a TMA
    /// descriptor's, its operands binding no tensor map, so every engine that fills it lands
    /// lines where the units would.
    pub fn stage_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .stage_storage(self.settings.layout, CopyEngine::Units, stage)
    }

    /// Its stages of keys and values of `item`, each moved by the engine the tile chooses for it
    /// on `hw` ([`StagedOperand::moved_on`]).
    pub fn staged_cache(&self, hw: &Hardware, item: &AttentionWorkItem) -> Vec<StagedOperand> {
        item.stage(self.seq_kv(), self.cache_order())
            .into_iter()
            .map(|operand| operand.moved_on(hw))
            .collect()
    }

    /// How the tile lays out its ring of keys and values of `item` on `hw`, each held as
    /// `storage`: the settings' stages in flight, in a slot each, or behind two slots where its
    /// units fill every stage and hold the next in their registers.
    pub fn ring(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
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
        RingLayout::new(
            room,
            self.settings.pipelining,
            StagedOperand::ring_fill(&cache),
        )
    }

    /// The storage its query, staged once over `stage`, is held in: as the settings lay out the
    /// stages of keys and values, blocked and arranged as its planes read it.
    pub fn query_storage(&self, stage: &Space) -> StageStorage {
        self.plane
            .query_storage(self.settings.layout, CopyEngine::Units, stage)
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
    pub fn walk_then_shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
        after: usize,
    ) -> usize {
        let served = self.served(item);
        let planes = self.layout().planes() * self.plane.window_bytes(&served);
        let (query, ring) = match self.plane.reads() {
            CubePlaneReads::Stage => (
                self.staged_query_bytes(hw, &served),
                self.ring(hw, &served, storage).bytes(),
            ),
            CubePlaneReads::Global => (0, 0),
        };
        planes + query + ring.max(after)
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
                    ring: AttentionStagingCount::UNPIPELINED,
                    engine: CopyEngine::Units,
                    units: hw.plane_dim().ok()? as usize,
                    page_steps: None,
                }
                .over_pages(item);
                Some(requested.placed_on(hw, item))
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
        if let Some(work) = estimate.work.as_mut() {
            work.registers += self.fill_registers(item, planes);
        }
        self.staging(item).count(item, cube_space, estimate);
        self.count_shared(estimate);
    }
}

impl CubeAttentionMicrokernel {
    /// Bytes of shared memory the cube holds for its staged query on `hw`, or none where its
    /// planes hold their query in registers or read global memory directly.
    fn staged_query_bytes(&self, hw: &Hardware, served: &AttentionWorkItem) -> usize {
        if !self.plane.stages_query() {
            return 0;
        }
        let query = self.staged_query(served);
        query.bytes(hw, OperandSource::Direct, &self.query_storage(&query.space))
    }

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

    /// This cube as the tile runs it on `hw` for `item`: its ring laid out as the tile lays it,
    /// and its stages filled by the engine the tile picks, where its planes read a stage.
    fn placed_on(self, hw: &Hardware, item: &AttentionWorkItem) -> Self {
        if self.plane.reads() != CubePlaneReads::Stage {
            return self;
        }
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
            ring: self.ring(hw, &served, &storage).shape,
            engine: StagedOperand::stage_engine(&self.staged_cache(hw, &served)),
            ..self
        }
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes where it stages them, once for every group of planes holding
    /// different rows where each plane reads its own.
    fn staging(&self, item: &AttentionWorkItem) -> AttentionStagingCount {
        let (key, ring) = match self.plane.reads() {
            CubePlaneReads::Stage => (1, self.ring),
            CubePlaneReads::Global => (
                self.layout().row_groups() as u64,
                AttentionStagingCount::UNPIPELINED,
            ),
        };
        let fill = StagedOperand::stage_fill(&item.stage(self.seq_kv(), self.cache_order()));
        AttentionStagingCount {
            seq_kv: self.seq_kv(),
            ring,
            engine: self.engine,
            fill,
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

    /// 32-bit registers one unit of `planes` holds while filling its share of a stage of keys and
    /// values ([`StagedOperand::fill_registers`]): none where its planes read global memory
    /// directly or where an engine moves memory to memory.
    fn fill_registers(&self, item: &AttentionWorkItem, planes: CubePlanes) -> u32 {
        if self.plane.reads() != CubePlaneReads::Stage {
            return 0;
        }
        let units = planes.count * planes.width;
        let fill = self
            .served(item)
            .stage(self.seq_kv(), self.cache_order())
            .into_iter()
            .map(|operand| operand.filled_by(self.engine).fill_registers(units))
            .fold(FillRegisters::default(), FillRegisters::beside);
        fill.in_ring(self.ring) as u32
    }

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
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.plane.served(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::AttentionReading;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn offering_f16(hw: Hardware, edge: u32) -> Hardware {
        devices::offering_cmma(
            hw,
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
        settings: &CubeAttentionMicrokernelSettings,
    ) -> (u32, u32, CubeAttentionMicrokernel) {
        let microkernel = CubeAttentionMicrokernel::best(hw, item, settings)
            .expect("the device runs this attention microkernel");
        let planes = CubePlanes {
            count: microkernel.layout().planes(),
            width: microkernel.units,
        };
        let cube_space = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, microkernel.heads),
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
        microkernel
            .plane
            .estimate(item, &cube_space, planes, &mut plane_only);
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
            let listed = CubeAttentionMicrokernel::settings(&hw);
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
        let hw = offering_f16(devices::strix_halo(), 16);
        let item = f16_item();
        let (plane, total, microkernel) = estimate_registers(
            &hw,
            &item,
            &CubeAttentionMicrokernelSettings {
                pipelining: Pipelining::SINGLE,
                ..CubeAttentionMicrokernelSettings::FRAGMENT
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
        let hw = offering_f16(devices::strix_halo(), 16);
        let item = f16_item();
        let lead = CubeAttentionMicrokernelSettings::FRAGMENT;
        let (plane_double, total_double, mk_double) = estimate_registers(
            &hw,
            &item,
            &CubeAttentionMicrokernelSettings {
                pipelining: Pipelining::DOUBLE,
                ..lead
            },
        );
        let (plane_triple, total_triple, mk_triple) = estimate_registers(
            &hw,
            &item,
            &CubeAttentionMicrokernelSettings {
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
        let lead = CubeAttentionMicrokernelSettings::FRAGMENT;
        for hw in [
            offering_f16(devices::h100(), 16),
            offering_f16(devices::rtx_pro_6000(), 16),
        ] {
            for pipelining in [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE] {
                let (plane, total, microkernel) = estimate_registers(
                    &hw,
                    &item,
                    &CubeAttentionMicrokernelSettings { pipelining, ..lead },
                );
                assert_eq!(microkernel.engine, CopyEngine::AsyncCopy);
                assert_eq!(total, plane, "{pipelining}");
            }
        }
    }

    /// Planes reading global memory directly stage nothing and add no fill registers.
    #[test]
    fn an_unstaged_shuffle_adds_no_fill_registers() {
        let hw = devices::strix_halo();
        let item = f16_item();
        let (plane, total, _) =
            estimate_registers(&hw, &item, &CubeAttentionMicrokernelSettings::SHUFFLE);
        assert_eq!(total, plane);
    }

    /// On an `f16`-only MMA device, `walk_then_shared_memory` budgets widened `f16` stage bytes
    /// for an `e4m3` cache rather than its narrower stored element size.
    #[test]
    fn walk_then_shared_memory_counts_widened_fp8_stage_bytes() {
        let hw = offering_f16(devices::strix_halo(), 16);
        let f16 = f16_item();
        let fp8 = AttentionWorkItem {
            elements: AttentionOperands {
                key: E4M3,
                value: E4M3,
                ..f16.elements
            },
            ..f16
        };
        let settings = CubeAttentionMicrokernelSettings::FRAGMENT;
        let mk_f16 = CubeAttentionMicrokernel::best(&hw, &f16, &settings)
            .expect("the device runs f16 fragment attention");
        let mk_fp8 = CubeAttentionMicrokernel::best(&hw, &fp8, &settings)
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
}
