use crate::dual_contract::cube::CubeStagedDualContractMicrokernel;
use crate::dual_contract::hypercube::HypercubeStagedDualContractMicrokernelSettings;
use crate::dual_contract::{
    CacheOrder, DualContractMicrokernel, DualContractOperand, DualContractWorkItem,
    InterleavedStepTurn, StepBias, StepRange,
};
use crate::online_softmax_merge::SplitStateBox;
use crate::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Partitioning, Region, Space, StageStorage, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A box of queries of some heads several cubes own together: every cube stages its own run of
/// the keys for its planes with the staged cube, and leaves its queries' partial in a slot of its
/// own, for the routine to merge into the output where it says the partials meet.
///
/// The keys are cut across cubes: each cube scores only its run, and the rows' running max and sum
/// are what let the cubes' sums add. Its cubes hold one plane along their run of the keys, so each
/// plane's rows are its cube's whole partial of them. No cube waits on another: a cube spinning on
/// a counter another cube moves holds the device until that cube runs, which, where cubes are not
/// preempted, as on Metal, can be never.
///
/// # Assumptions
///
/// - Every unit of a cube calls its task methods together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedDualContractMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    #[cube(comptime)]
    cube: CubeStagedDualContractMicrokernel,
}

#[cube]
impl HypercubeStagedDualContractMicrokernel {
    /// One cube's part of its box: its run of the keys walked with planes that read the cube's
    /// stage, then each plane's partial left in its slot, the cube's of `splits`: what a cube
    /// sharing its box with other cubes runs. Returns the box as the slots hold it. The cube meets
    /// on `sync_cube`, its planes each on their own `sync_plane`.
    ///
    /// `partitioning`'s walk is the cube level's, this cube's run of the steps of keys, of which
    /// the ring takes `turn`'s slice: its unmasked interior pipelined and its leading and trailing
    /// boundary steps through `TAIL_SLOT`. `out` and `query`, which span no key, are windowed to
    /// the box; `key`, `value` and `bias` are read at the walk's regions, each stage of them held
    /// as `storage`.
    ///
    /// # Assumptions
    ///
    /// - `out` spans a static `DV` dimension, `splits > 0`, `N::value()` divides each plane's
    ///   `DV` extent, `turn.walk_start + turn.step_count <= partitioning.walk().total()`,
    ///   `turn.first_global_step` matches `partitioning.walk().region(turn.walk_start)`'s global
    ///   key step, `turn.cube_slot < splits`, every step of `turn` before its last lies wholly
    ///   inside `key` and `value`'s `S` run, and every step wholly inside `bias.seen_by_all` is
    ///   visible to every in-bounds query of the box.
    /// - Every unit in the cube either terminates the launch or executes `sync_cube()` before
    ///   re-entering this task or reusing its shared memory.
    ///
    /// # Guarantees
    ///
    /// - Each row's slot holds its partial over the keys of the cube's run that it sees, as
    ///   [`cubes_merge`](Self::cubes_merge) reads it: the values weighted by the exponentials of
    ///   its scores less its running max, undivided, in `slot_out`, that max in `slot_max`, and the
    ///   exponentials' sum in `slot_sum`.
    /// - Writes each plane's unnormalized partial into `turn.cube_slot` of `slot_out`, `slot_max`
    ///   and `slot_sum`, and no other cell of them.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract_partial<EA: Float, EV: Float, N: Size>(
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
        self.cube.runtime().dual_contract_partial::<EA, EV, N>(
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
            splits,
            storage,
        )
    }

    /// One cube's interleaved turn of its box, merged on the last arrival: when
    /// `turn.active_cube_count == 1`, writes normalized rows directly into `out` (and `logsumexp`
    /// where asked) without touching slots or atomics; otherwise leaves each plane's partial in
    /// `turn.cube_slot` and counts itself in on the box's arrival counter, the last of the
    /// `turn.active_cube_count` active cubes merging slots `0..turn.active_cube_count` into `out`
    /// (and `logsumexp` where asked) and resetting the counter to zero. No cube waits on another.
    ///
    /// # Assumptions
    ///
    /// - Every active cube's stores reach the last active cube to count in
    ///   ([`HypercubeOnlineSoftmaxMergeMicrokernel::runs_on`]).
    /// - `turn.cube_slot < turn.active_cube_count <= splits`, `arrivals` holds one zero-initialized
    ///   counter per `(batch, kv, head, query_box)`, `out` spans a static `DV` dimension whose
    ///   bound vector width divides `N::value()`, `N::value()` divides each plane's `DV` extent,
    ///   `turn.walk_start + turn.step_count <= partitioning.walk().total()`, every step of `turn`
    ///   before its last lies wholly inside `key` and `value`'s `S` run, and every step wholly
    ///   inside `bias.seen_by_all` is visible to every in-bounds query of the box.
    /// - Every unit in the cube either terminates the launch or executes `sync_cube()` before
    ///   re-entering this task or reusing its shared memory.
    ///
    /// # Guarantees
    ///
    /// - Once all `turn.active_cube_count` active cubes complete, `out` (and `logsumexp` where
    ///   given) holds the box's merged normalized rows, and the box's arrival counter is back at
    ///   zero.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract_last_arrival<EA: Float, EV: Float, E: Float, N: Size>(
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
        self.cube
            .runtime()
            .dual_contract_last_arrival::<EA, EV, E, N>(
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
                splits,
                storage,
            )
    }

    /// As [`dual_contract_last_arrival`](Self::dual_contract_last_arrival) over a packed
    /// end-to-end row run whose outer cube level sits above `[Q, S]` (`split_steps` with
    /// `packed_rows = true`), clamping merged output and logsumexp rows to `run_queries`.
    ///
    /// # Assumptions
    ///
    /// - As [`dual_contract_last_arrival`](Self::dual_contract_last_arrival), with `partitioning`
    ///   having one outer cube level `[B, KV, G]` above the `[Q, S]` walk, `out` (and `logsumexp`
    ///   where given) already sliced to the current sequence's packed run, and `run_queries` equal
    ///   to the current sequence's query count (`run_queries <= slot_max.shape(3)`).
    ///
    /// # Guarantees
    ///
    /// - As [`dual_contract_last_arrival`](Self::dual_contract_last_arrival), and never reads or
    ///   writes output or logsumexp rows at or past `run_queries` within the sequence's run.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract_last_arrival_in_run<EA: Float, EV: Float, E: Float, N: Size>(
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
        self.cube
            .runtime()
            .dual_contract_last_arrival_in_run::<EA, EV, E, N>(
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
                splits,
                storage,
            )
    }

    /// One cube's run of a box whose keys several cubes may walk in runs that follow each other:
    /// the cube walks its run with planes that read its stage, then, where it is the box's only
    /// holder, normalizes its planes' rows into the box's output, and each row's logsumexp where
    /// the caller asks for it. Otherwise each plane leaves its partial in the box's slot `holder`,
    /// the cube's place among the box's `holders`, and the cube counts itself in at the box's
    /// counter of `arrivals`; the last to count merges every holder's slots into the box's output,
    /// normalized, with the logsumexp where asked, then leaves the counter at zero. No cube waits
    /// on another.
    ///
    /// The cube takes `steps` of `cube`'s walk, and `cube.walk()` is read for where the slots lie.
    /// `out`, `logsumexp` and `query`, which span no key, are windowed to `cube`, the box; `key`,
    /// `value` and `bias` are read at the walk's regions, each stage of them held as `storage`. A
    /// run of no step leaves an empty partial, which merges to nothing.
    ///
    /// # Assumptions
    ///
    /// - Every holder's stores reach the last holder to count in: the holders are one cube, or one
    ///   cube's stores reach another within the launch
    ///   ([`HypercubeOnlineSoftmaxMergeMicrokernel::runs_on`]).
    /// - `holder < holders <= splits`, `arrivals[counter]` starts at zero, `out` spans a static
    ///   `DV` dimension, `steps.first_step + steps.step_count <= cube.walk().total()`, every step
    ///   of `steps` before its last lies wholly inside `key` and `value`'s `S` run, and every step
    ///   wholly inside `bias.seen_by_all` is visible to every in-bounds query of `cube`.
    ///
    /// # Guarantees
    ///
    /// - Once all `holders` cubes complete, `out`, and `logsumexp` where it is given, hold the
    ///   box's merged normalized rows, and `arrivals[counter]` is back at zero.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract_shared<EA: Float, EV: Float, E: Float, N: Size>(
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
        self.cube.runtime().dual_contract_shared::<EA, EV, E, N>(
            cube, steps, out, logsumexp, query, key, value, bias, scale, slot_out, slot_max,
            slot_sum, arrivals, counter, holder, holders, splits, storage,
        )
    }
}

impl HypercubeStagedDualContractMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    pub fn cube(&self) -> CubeStagedDualContractMicrokernel {
        self.cube
    }

    /// Bytes of shared memory one cube holds on `hw`, its stages held as `storage`: what its cube
    /// walks with, then what its planes leave their slots through, in the bytes the walk's stages
    /// free. Each cube walks its run once.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item it was resolved for, and `storage` holds its cube's stages as the
    ///   routine launches them.
    ///
    /// # Guarantees
    ///
    /// - Counts every byte its cubes' partial task declares in shared memory.
    pub fn shared_memory(
        &self,
        hw: &Hardware,
        item: &DualContractWorkItem,
        storage: &StageStorage,
    ) -> usize {
        let partial = self.cube.partial_bytes(item);
        self.cube
            .walk_then_shared_memory(hw, item, storage, partial)
    }

    /// The merge of a box's slots over `item`'s value dim, a slot for each of the
    /// `cubes_along_keys` sharing it, its `queries` merged by one plane, a row's work shared among
    /// its units.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item it was resolved for, `cubes_along_keys` the cubes that split each
    ///   box's keys at launch, and `queries` at most the rows of a box.
    ///
    /// # Guarantees
    ///
    /// - Merges the slots as its cubes' partial task leaves them: a slot a cube along the keys,
    ///   each row over the whole value dim.
    pub fn cubes_merge(
        &self,
        item: &DualContractWorkItem,
        cubes_along_keys: NonZeroUsize,
        queries: NonZeroUsize,
    ) -> HypercubeOnlineSoftmaxMergeMicrokernel {
        HypercubeOnlineSoftmaxMergeMicrokernel::over_cubes(
            self.cube.planes_merge(item),
            cubes_along_keys,
            queries,
        )
    }
}

/// Its plane, and any multi-head or multi-plane cube counts.
impl core::fmt::Display for HypercubeStagedDualContractMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.cube.plane(), self.cube.layout())
    }
}

impl Microkernel for HypercubeStagedDualContractMicrokernel {
    type WorkItem = DualContractWorkItem;
    type Settings = HypercubeStagedDualContractMicrokernelSettings;
    type Operand = DualContractOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the staged hypercube attention needs a staged cube the device \
         runs, one plane along its run of the keys";

    /// Its lead's list ([`HypercubeStagedDualContractMicrokernelSettings::listed`]).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(hw)
    }

    /// Its staged cube's candidates at its cube's settings, where they hold one plane along the
    /// keys: a staging cube's planes drain their slots in turns through one single-plane window,
    /// with multiple value planes draining disjoint `DV` slices.
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let one_along_keys = settings.cube.planes_along_keys.get() == 1;
        CubeStagedDualContractMicrokernel::candidates(hw, item, &settings.cube)
            .filter(move |_| one_along_keys)
            .map(|cube| Self { cube })
    }

    /// Its cube's: the slots and the output are written whole lines at a time.
    fn vectorize(
        &self,
        cube_space: &Space,
        vectorization: &mut Vectorization<DualContractOperand>,
    ) {
        self.cube.vectorize(cube_space, vectorization);
    }

    /// Its cube's, walking a cube's run of the keys as it would walk them all; then its own: the
    /// cube's partial of each row of its box written to its slot
    /// ([`DualContractWorkItem::partial_stream`]). A routine that merges in the same launch counts the
    /// merge's read.
    fn estimate(
        &self,
        item: &DualContractWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, cube_space, planes, estimate);
        estimate.staging = item.with_partial_write(estimate.staging.take(), cube_space);
    }
}

impl DualContractMicrokernel for HypercubeStagedDualContractMicrokernel {
    /// Its cube's.
    fn cache_order(&self) -> CacheOrder {
        self.cube.cache_order()
    }

    /// Its cube's.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        self.cube.served(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::cube::CubeStagedDualContractMicrokernelSettings;
    use crate::dual_contract::{DualContractCacheKind, DualContractOperands, DualContractReading};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn staged_microkernel(
        heads: usize,
        planes_along_queries: usize,
    ) -> HypercubeStagedDualContractMicrokernel {
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let item = DualContractWorkItem {
            elements: DualContractOperands {
                lhs: F16,
                rhs0: F16,
                rhs1: F16,
                out: F16,
            },
            sum: F32,
            reading: DualContractReading::Rounded,
            cache: DualContractCacheKind::Sequences,
            group: heads.max(1),
            head_dim: 128,
            val_dim: 128,
        };
        let settings = HypercubeStagedDualContractMicrokernelSettings {
            cube: CubeStagedDualContractMicrokernelSettings {
                heads: NonZeroUsize::new(heads).unwrap(),
                planes_along_queries: NonZeroUsize::new(planes_along_queries).unwrap(),
                ..HypercubeStagedDualContractMicrokernelSettings::DEFAULT.cube
            },
        };
        HypercubeStagedDualContractMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs staged fragment attention")
    }

    /// Single-head, single-plane staged hypercube microkernels display only their plane.
    #[test]
    fn display_omits_unit_cube_counts() {
        let mk = staged_microkernel(1, 1);
        assert_eq!(format!("{mk}"), format!("{}", mk.cube().plane()));
    }

    /// Multi-head and multi-plane cube counts appear in `Display` output when greater than one.
    #[test]
    fn display_includes_non_unit_cube_counts() {
        let mk = staged_microkernel(4, 2);
        assert_eq!(
            format!("{mk}"),
            format!("{} heads=4 planes_along_queries=2", mk.cube().plane())
        );
    }
}
