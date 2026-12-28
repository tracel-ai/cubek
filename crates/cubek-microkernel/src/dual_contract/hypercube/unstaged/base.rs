use crate::codebook::CodebookStepReader;
use crate::dual_contract::cube::CubeUnstagedDualContractMicrokernel;
use crate::dual_contract::hypercube::HypercubeUnstagedDualContractMicrokernelSettings;
use crate::dual_contract::{
    CacheOrder, DualContractMicrokernel, DualContractOperand, DualContractWorkItem, VisibleSteps,
};
use crate::online_softmax_merge::SplitStateBox;
use crate::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Space, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A box of queries of one head several cubes own together: every cube walks its own run of the
/// keys with the unstaged cube, its planes reading the keys where they lie, and each cube leaves
/// its queries' partial in a slot of its own, for the routine to merge into the output where it
/// says the partials meet.
///
/// The keys are cut across cubes, and inside each cube across its planes: each plane scores only
/// its part of its cube's run, and the rows' running max and sum are what let the planes' sums
/// add. A cube's planes along the keys merge into its one slot before it is stored. No cube waits
/// on another.
///
/// # Assumptions
///
/// - Every unit of a cube calls its task methods together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeUnstagedDualContractMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    #[cube(comptime)]
    cube: CubeUnstagedDualContractMicrokernel,
}

#[cube]
impl HypercubeUnstagedDualContractMicrokernel {
    /// One cube's part of its box: its run of the keys walked with planes that read their keys
    /// where they lie, then each plane's partial left in the cube's slot of `splits`, the planes
    /// splitting the same queries' keys first merging on `sync_cube`. Returns the box as the slots
    /// hold it.
    ///
    /// `run` is this cube's walk ranged to the steps of keys or pages it walks, and `cube_slot` is
    /// its dense merge slot in `0..splits`. `query`, which spans no key, is windowed to the box;
    /// `key` and `value` are where each step's lines come from, `value_dim` elements of a value,
    /// each row seeing the keys `visible` admits.
    ///
    /// # Assumptions
    ///
    /// - `splits > 0`, `cube_slot < splits`, and `value_dim` matches `slot_out` and `value`'s `DV`
    ///   extent.
    ///
    /// # Guarantees
    ///
    /// - Each row's slot holds its partial over the keys of the cube's run that it sees, as
    ///   [`cubes_merge`](Self::cubes_merge) reads it: the values weighted by the exponentials of
    ///   its scores less its running max, undivided, in `slot_out`, that max in `slot_max`, and the
    ///   exponentials' sum in `slot_sum`.
    /// - Writes each row's unnormalized partial into `cube_slot` of `slot_out`, `slot_max` and
    ///   `slot_sum`, and no other cell of them.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract_partial<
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
        self.cube.runtime().dual_contract_partial::<EA, E, N, K, L>(
            run, cube_slot, query, key, value, visible, scale, slot_out, slot_max, slot_sum,
            splits, value_dim,
        )
    }
}

impl HypercubeUnstagedDualContractMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    pub fn cube(&self) -> CubeUnstagedDualContractMicrokernel {
        self.cube
    }

    /// Bytes of shared memory one cube holds: what its planes leave their slots through.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item it was resolved for.
    ///
    /// # Guarantees
    ///
    /// - Counts every byte its cubes' partial task declares in shared memory.
    pub fn shared_memory(&self, item: &DualContractWorkItem) -> usize {
        self.cube.partial_bytes(item)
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

/// Its plane, then what of its cube is not a plane of one head, and the steps a page holds where
/// it walks pages.
impl core::fmt::Display for HypercubeUnstagedDualContractMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write_listed(&self.cube, f)
    }
}

impl Microkernel for HypercubeUnstagedDualContractMicrokernel {
    type WorkItem = DualContractWorkItem;
    type Settings = HypercubeUnstagedDualContractMicrokernelSettings;
    type Operand = DualContractOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the unstaged hypercube splits one head's keys across cubes, on planes of one precise width";

    /// Its lead's list ([`HypercubeUnstagedDualContractMicrokernelSettings::listed`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT.listed()
    }

    /// Its unstaged cube's candidates at its cube's settings, where each cube holds one head.
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let single_head = settings.cube.heads.get() == 1;
        CubeUnstagedDualContractMicrokernel::candidates(hw, item, &settings.cube)
            .filter(move |_| single_head)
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

impl DualContractMicrokernel for HypercubeUnstagedDualContractMicrokernel {
    /// Its cube's.
    fn cache_order(&self) -> CacheOrder {
        self.cube.cache_order()
    }

    /// Its cube's.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        self.cube.served(item)
    }

    /// Its cube's.
    fn words_per_run(
        &self,
        item: &DualContractWorkItem,
        operand: DualContractOperand,
        width: usize,
    ) -> usize {
        self.cube.words_per_run(item, operand, width)
    }
}

/// `cube`'s plane, what of it is not a plane of one head, and the steps a page holds where it
/// walks pages.
fn write_listed(
    cube: &CubeUnstagedDualContractMicrokernel,
    f: &mut core::fmt::Formatter<'_>,
) -> core::fmt::Result {
    write!(f, "{}{}", cube.plane(), cube.layout())?;
    match cube.page_steps() {
        Some(steps) => write!(f, " page_steps={steps}"),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::cube::CubeUnstagedDualContractMicrokernelSettings;
    use crate::dual_contract::{DualContractCacheKind, DualContractOperands, DualContractReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    /// Its partial task names one head in its slot box, so a setting holding more than one head
    /// in a cube yields no candidate.
    #[test]
    fn a_multi_head_cube_declines() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let item = DualContractWorkItem {
            elements: DualContractOperands {
                lhs: f16,
                rhs0: f16,
                rhs1: f16,
                out: f16,
            },
            sum: f32,
            head_dim: 128,
            val_dim: 128,
            group: 4,
            cache: DualContractCacheKind::Sequences,
            reading: DualContractReading::Rounded,
        };
        let multi_head = HypercubeUnstagedDualContractMicrokernelSettings {
            cube: CubeUnstagedDualContractMicrokernelSettings {
                heads: NonZeroUsize::new(2).unwrap(),
                ..CubeUnstagedDualContractMicrokernelSettings::DEFAULT
            },
        };
        assert!(
            HypercubeUnstagedDualContractMicrokernel::best(&devices::m2_pro(), &item, &multi_head)
                .is_err()
        );
    }
}
