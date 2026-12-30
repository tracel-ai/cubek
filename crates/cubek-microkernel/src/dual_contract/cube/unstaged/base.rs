use crate::codebook::CodebookStepReader;
use crate::dual_contract::cube::{CubePlaneLayout, CubeUnstagedDualContractMicrokernelSettings};
use crate::dual_contract::plane::PlaneShuffleDualContractMicrokernel;
use crate::dual_contract::{
    CacheOrder, DualContractCacheKind, DualContractMicrokernel, DualContractOperand,
    DualContractOperands, DualContractStagingCount, DualContractWorkItem, StepRange, VisibleSteps,
};
use crate::online_softmax_merge::SplitStateBox;
use crate::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, Vectorization};
use cubecl::tile::{Levels, Region, Space, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, CubeStaging, KernelEstimate, Microkernel, StagedOperand};

mod microkernel;

/// A box of queries of some heads of the group a cube owns: its planes each take the rows of one
/// head with the plane shuffle, reading their keys and values where they lie, so the cube stages
/// nothing and each plane reads its own keys of every step.
///
/// Where planes split the keys, each takes its block of every step, and the planes holding the
/// same rows merge their partials in slots of shared memory before the cube writes them;
/// otherwise each plane writes its own rows.
///
/// # Assumptions
///
/// - Every unit of the cube calls its task methods together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnstagedDualContractMicrokernel {
    /// What each plane runs on its rows.
    #[cube(comptime)]
    plane: PlaneShuffleDualContractMicrokernel,
    /// Heads of the group a cube holds, a plane each, as many as the settings ask and no more than
    /// the group has, and the planes along each head's queries and keys.
    #[cube(comptime)]
    layout: CubePlaneLayout,
    /// Units of each plane, the device's plane width: what a merged row's work is shared among
    /// where planes split the same rows' keys.
    #[cube(comptime)]
    units: usize,
    /// Steps of keys a page of the cache holds, where the cube walks its keys a page at a time.
    #[cube(comptime)]
    page_steps: Option<NonZeroUsize>,
}

#[cube]
impl CubeUnstagedDualContractMicrokernel {
    /// One cube's box: each plane reads its part of every step's keys and values where they lie
    /// into its rows of one head, then writes them normalized into `out`, and each row's logsumexp
    /// where the caller asks for it. Planes that split the same rows' keys first meet in slots of
    /// shared memory on `sync_cube`, and each merges its share of them into the output; otherwise
    /// the planes meet nowhere.
    ///
    /// `cube` is the region the cube owns, its walk the steps of keys or the pages of them, of
    /// which it takes `steps`; `out`, `logsumexp` and `query` are windowed to it. The query is
    /// read in `E` and the output written in `EO`, the keys and values in what `key` and `value`
    /// read them in, `value_dim` elements a value, each row seeing the keys `visible` admits.
    ///
    /// # Assumptions
    ///
    /// - `steps.first_step + steps.step_count <= cube.walk().total()`.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds `softmax(query · keyᵀ · scale) · value` over the
    ///   keys of `steps` (steps or pages of them) that `visible` admits it, normalized, and its
    ///   row of `logsumexp`, where it is given, the log-sum-exp of those scores.
    /// - Writes every row of `out`, and of `logsumexp` where it is given, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract<
        EA: Float,
        E: Float,
        EO: Float,
        N: Size,
        K: CodebookStepReader<N>,
        L: CodebookStepReader<N>,
    >(
        &self,
        cube: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &K,
        value: &L,
        visible: &VisibleSteps,
        steps: StepRange,
        scale: EA,
        #[comptime] value_dim: usize,
    ) {
        microkernel::cube_unstaged_dual_contract_microkernel::<EA, E, EO, N, K, L>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            visible,
            steps,
            scale,
            value_dim,
            comptime!(CubeUnstagedDualContractMicrokernel {
                plane: self.plane,
                layout: self.layout,
                units: self.units,
                page_steps: self.page_steps,
            }),
        )
    }
}

impl CubeUnstagedDualContractMicrokernel {
    /// Keys one region of the cube's walk covers: a step, or a page where it walks over pages.
    pub fn region_keys(&self) -> usize {
        self.plan().region_keys()
    }

    /// Steps of keys a page of the cache holds, where the cube walks its keys a page at a time:
    /// where a page holds a whole number of its steps, more than one.
    pub fn page_steps(&self) -> Option<NonZeroUsize> {
        self.page_steps
    }

    /// The levels inside one step of the cube's walk through `S`, which its routine's placement
    /// states: its heads and the planes along their queries and keys, each running the plane
    /// shuffle's box.
    pub fn tiling(&self) -> Levels {
        self.plan().tiling()
    }

    /// Query positions of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plane.seq_q() * self.layout.planes_along_queries
    }

    /// Keys one step of its walk takes: a block for every plane along them.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv() * self.layout.planes_along_keys
    }

    /// How it lays its planes over its box.
    pub fn layout(&self) -> CubePlaneLayout {
        self.layout
    }

    /// What each plane runs on its rows.
    pub fn plane(&self) -> PlaneShuffleDualContractMicrokernel {
        self.plane
    }

    /// Bytes of shared memory one cube holds: the slots its planes that split the same rows' keys
    /// meet in, a slot for every plane of every row, a line of each element of a value and its
    /// running max and sum; none where no planes split them.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item it was resolved for.
    ///
    /// # Guarantees
    ///
    /// - Counts every byte its [`dual_contract`](Self::dual_contract) task declares in shared memory.
    pub fn shared_memory(&self, item: &DualContractWorkItem) -> usize {
        self.plan().shared_memory(item)
    }
}

/// Its planes, and the steps a page holds where it walks pages.
impl core::fmt::Display for CubeUnstagedDualContractMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.plan().fmt(f)
    }
}

impl Microkernel for CubeUnstagedDualContractMicrokernel {
    type WorkItem = DualContractWorkItem;
    type Settings = CubeUnstagedDualContractMicrokernelSettings;
    type Operand = DualContractOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = PlaneShuffleDualContractMicrokernel::DECLINE;

    /// Its lead's list ([`CubeUnstagedDualContractMicrokernelSettings::listed`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        CubeUnstagedDualContractMicrokernelSettings::DEFAULT.listed()
    }

    /// The plane shuffle's candidates, a plane each for every head the cube holds along every
    /// plane of its queries and of their keys, walking `item`'s paged cache a page at a time
    /// where a page holds a whole number of its steps, more than one.
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let layout = settings.plane_layout().within_group(item.group);
        let units = hw.plane_dim().ok();
        PlaneShuffleDualContractMicrokernel::candidates(hw, item, &settings.plane).filter_map(
            move |plane| {
                let cube = Self {
                    plane,
                    layout,
                    units: units? as usize,
                    page_steps: None,
                };
                Some(cube.over_pages(item))
            },
        )
    }

    /// Its planes'.
    fn vectorize(
        &self,
        cube_space: &Space,
        vectorization: &mut Vectorization<DualContractOperand>,
    ) {
        self.plane.vectorize(cube_space, vectorization);
    }

    /// Its planes' work, and the reads of each group of planes holding different rows: its box of
    /// the query, and every key and value of the walk in runs of a row each.
    fn estimate(
        &self,
        item: &DualContractWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, cube_space, planes, estimate);
        estimate.staging = Some(self.plan().staging(item, cube_space));
    }
}

#[cube]
impl CubeUnstagedDualContractMicrokernel {
    /// [`HypercubeUnstagedDualContractMicrokernel::dual_contract_partial`](crate::dual_contract::hypercube::HypercubeUnstagedDualContractMicrokernel::dual_contract_partial)
    /// on this cube.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_contract_partial<
        EA: Float,
        E: Float,
        N: Size,
        K: CodebookStepReader<N>,
        L: CodebookStepReader<N>,
    >(
        &self,
        run: Walk,
        cube_slot: usize,
        query: &Tile,
        key: &K,
        value: &L,
        visible: &VisibleSteps,
        scale: EA,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] splits: usize,
        #[comptime] value_dim: usize,
    ) -> SplitStateBox {
        microkernel::cube_unstaged_dual_contract_partial_microkernel::<EA, E, N, K, L>(
            run,
            cube_slot,
            query,
            key,
            value,
            visible,
            scale,
            slot_out,
            slot_max,
            slot_sum,
            comptime!(CubeUnstagedDualContractMicrokernel {
                plane: self.plane,
                layout: self.layout,
                units: self.units,
                page_steps: self.page_steps,
            }),
            splits,
            value_dim,
        )
    }
}

impl CubeUnstagedDualContractMicrokernel {
    /// The merge its planes that split the same rows' keys meet in, over `item`'s value dim: a
    /// slot for each of those planes, a merged row's work shared among a plane's units.
    pub(crate) fn planes_merge(
        &self,
        item: &DualContractWorkItem,
    ) -> PlaneOnlineSoftmaxMergeMicrokernel {
        self.planes_merge_over(item.val_dim)
    }

    /// [`planes_merge`](Self::planes_merge) over `val_dim` elements a row.
    fn planes_merge_over(&self, val_dim: usize) -> PlaneOnlineSoftmaxMergeMicrokernel {
        let splits = self.layout.planes_along_keys;
        PlaneOnlineSoftmaxMergeMicrokernel::counted(self.units, val_dim, splits, self.plane.seq_q())
    }

    /// Bytes of shared memory its planes leave their rows in slots through: the slots its planes
    /// meet in first ([`shared_memory`](Self::shared_memory)).
    pub(crate) fn partial_bytes(&self, item: &DualContractWorkItem) -> usize {
        self.shared_memory(item)
    }

    /// This cube walking `item`'s paged cache a page at a time where a page holds a whole number
    /// of its steps, more than one; otherwise still walking steps.
    fn over_pages(self, item: &DualContractWorkItem) -> Self {
        let keys = self.seq_kv();
        let page_steps = match item.cache {
            DualContractCacheKind::Pages { page_size }
                if page_size > keys && page_size.is_multiple_of(keys) =>
            {
                NonZeroUsize::new(page_size / keys)
            }
            _ => None,
        };
        Self { page_steps, ..self }
    }

    /// What its host functions compute from its resolved values.
    fn plan(&self) -> CubeUnstagedDualContractPlan<'_> {
        CubeUnstagedDualContractPlan { cube: self }
    }
}

/// What the unstaged cube's host functions compute from its resolved values.
struct CubeUnstagedDualContractPlan<'a> {
    pub cube: &'a CubeUnstagedDualContractMicrokernel,
}

impl CubeUnstagedDualContractPlan<'_> {
    /// [`CubeUnstagedDualContractMicrokernel::region_keys`].
    fn region_keys(&self) -> usize {
        self.cube.seq_kv() * self.cube.page_steps.map_or(1, NonZeroUsize::get)
    }

    /// [`CubeUnstagedDualContractMicrokernel::tiling`].
    fn tiling(&self) -> Levels {
        self.cube.plane.tiling().planes(&self.cube.layout.counts())
    }

    /// [`CubeUnstagedDualContractMicrokernel::shared_memory`].
    fn shared_memory(&self, item: &DualContractWorkItem) -> usize {
        let layout = self.cube.layout;
        if layout.planes_along_keys == 1 {
            return 0;
        }
        layout.planes() * self.cube.plane.seq_q() * (item.val_dim + 2) * item.sum.size()
    }

    /// Its planes, and the steps a page holds where it walks pages.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.cube.plane, self.listed_as())?;
        if let Some(steps) = self.cube.page_steps {
            write!(f, " page_steps={steps}")?;
        }
        Ok(())
    }

    /// The settings it was resolved from.
    fn listed_as(&self) -> CubeUnstagedDualContractMicrokernelSettings {
        let layout = self.cube.layout;
        let count = |count: usize| NonZeroUsize::new(count).expect("a resolved count is positive");
        CubeUnstagedDualContractMicrokernelSettings {
            plane: self.cube.plane.listed_as(),
            heads: count(layout.heads),
            planes_along_queries: count(layout.planes_along_queries),
            planes_along_keys: count(layout.planes_along_keys),
        }
    }

    /// One cube's reads of `item` over `cube_space`: its box of the query, and every key and value
    /// of its walk once for every group of planes holding different rows, each plane reading its
    /// own.
    fn staging(&self, item: &DualContractWorkItem, cube_space: &Space) -> CubeStaging {
        let cube = self.cube;
        let readers = cube.layout.row_groups() as u64;
        let fill = StagedOperand::stage_fill(&item.stage(cube.seq_kv(), cube.cache_order()));
        let count = DualContractStagingCount {
            seq_kv: cube.seq_kv(),
            ring: DualContractStagingCount::UNPIPELINED,
            engine: CopyEngine::Units,
            fill,
            runs: DualContractOperands {
                lhs: item.head_dim,
                rhs0: item.head_dim,
                rhs1: item.val_dim,
                out: item.val_dim,
            },
            readers: DualContractOperands {
                lhs: 1,
                rhs0: readers,
                rhs1: readers,
                out: 1,
            },
        };
        count.staging(item, cube_space)
    }
}

impl DualContractMicrokernel for CubeUnstagedDualContractMicrokernel {
    /// Its planes' microkernel's.
    fn cache_order(&self) -> CacheOrder {
        self.plane.cache_order()
    }

    /// Its planes' microkernel's.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        self.plane.served(item)
    }

    /// Its planes' microkernel's.
    fn words_per_run(
        &self,
        item: &DualContractWorkItem,
        operand: DualContractOperand,
        width: usize,
    ) -> usize {
        self.plane.words_per_run(item, operand, width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::DualContractReading;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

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

    /// Planes reading global memory directly stage nothing and add no fill registers.
    #[test]
    fn an_unstaged_shuffle_adds_no_fill_registers() {
        let hw = devices::strix_halo();
        let item = f16_item();
        let microkernel = CubeUnstagedDualContractMicrokernel::best(
            &hw,
            &item,
            &CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
        )
        .expect("the device runs the plane shuffle");
        let planes = CubePlanes {
            count: microkernel.layout.planes(),
            width: microkernel.units,
        };
        let cube_space = Space::new(&[
            (crate::dual_contract::B, 1),
            (crate::dual_contract::KV, 1),
            (crate::dual_contract::G, microkernel.layout.heads),
            (crate::dual_contract::Q, microkernel.seq_q()),
            (crate::dual_contract::S, 512),
            (crate::dual_contract::D, item.head_dim),
            (crate::dual_contract::DV, item.val_dim),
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
            .estimate(&item, &cube_space, planes, &mut plane_only);
        let mut total = empty();
        microkernel.estimate(&item, &cube_space, planes, &mut total);
        assert_eq!(
            total.work.expect("cube sets work").registers,
            plane_only.work.expect("plane sets work").registers
        );
    }

    /// The merge its planes meet in reads the slots they leave: one for each plane along the
    /// keys, a row's work shared among a plane's units.
    #[test]
    fn planes_merge_reads_the_slots_attention_leaves() {
        let hw = devices::strix_halo();
        let item = f16_item();
        let microkernel = CubeUnstagedDualContractMicrokernel::best(
            &hw,
            &item,
            &CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
        )
        .expect("the device runs the plane shuffle");
        let merge = microkernel.planes_merge(&item);
        assert_eq!(merge.splits(), microkernel.layout().planes_along_keys);
        assert_eq!(merge.units(), microkernel.units);
        assert_eq!(merge.queries(), microkernel.plane.seq_q());
        assert_eq!(merge.val_dim(), item.val_dim);
    }

    /// A cube whose planes do not split the keys holds no slots, so no shared memory.
    #[test]
    fn a_cube_without_planes_along_the_keys_holds_no_shared_memory() {
        let hw = devices::strix_halo();
        let item = f16_item();
        let settings = CubeUnstagedDualContractMicrokernelSettings {
            planes_along_keys: NonZeroUsize::MIN,
            ..CubeUnstagedDualContractMicrokernelSettings::DEFAULT
        };
        let microkernel = CubeUnstagedDualContractMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs the plane shuffle");
        assert_eq!(microkernel.shared_memory(&item), 0);
    }
}
