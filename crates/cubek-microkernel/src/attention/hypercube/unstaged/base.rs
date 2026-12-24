use crate::attention::cube::CubeUnstagedAttentionMicrokernel;
use crate::attention::hypercube::HypercubeUnstagedAttentionMicrokernelSettings;
use crate::attention::plane::StepReads;
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionWorkItem, CacheOrder, VisibleKeys,
};
use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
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
pub struct HypercubeUnstagedAttentionMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    #[cube(comptime)]
    cube: CubeUnstagedAttentionMicrokernel,
}

#[cube]
impl HypercubeUnstagedAttentionMicrokernel {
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
    pub fn attention_partial<EA: Float, E: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        &self,
        run: Walk,
        cube_slot: usize,
        query: &Tile,
        key: &K,
        value: &L,
        visible: &VisibleKeys,
        scale: EA,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] splits: usize,
        #[comptime] value_dim: usize,
    ) -> SlotBox {
        self.cube.runtime().attention_partial::<EA, E, N, K, L>(
            run, cube_slot, query, key, value, visible, scale, slot_out, slot_max, slot_sum,
            splits, value_dim,
        )
    }
}

impl HypercubeUnstagedAttentionMicrokernel {
    /// What each of its cubes runs on its run of the keys.
    pub fn cube(&self) -> CubeUnstagedAttentionMicrokernel {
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
    pub fn shared_memory(&self, item: &AttentionWorkItem) -> usize {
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
        item: &AttentionWorkItem,
        cubes_along_keys: NonZeroUsize,
        queries: NonZeroUsize,
    ) -> HypercubeSplitKeysMergeMicrokernel {
        HypercubeSplitKeysMergeMicrokernel::over_cubes(
            self.cube.planes_merge(item),
            cubes_along_keys,
            queries,
        )
    }
}

/// Its plane, then what of its cube is not a plane of one head, and the steps a page holds where
/// it walks pages.
impl core::fmt::Display for HypercubeUnstagedAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write_listed(&self.cube, f)
    }
}

impl Microkernel for HypercubeUnstagedAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = HypercubeUnstagedAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the unstaged hypercube splits one head's keys across cubes, on planes of one precise width";

    /// A device committing to no plane width, else settings its cubes do not take.
    fn refusal(hw: &Hardware, _item: &AttentionWorkItem, settings: &Self::Settings) -> Decline {
        Self::plane_refusal(hw, settings)
    }

    /// Its lead's list ([`HypercubeUnstagedAttentionMicrokernelSettings::listed`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        HypercubeUnstagedAttentionMicrokernelSettings::DEFAULT.listed()
    }

    /// Its unstaged cube's candidates at its cube's settings, where each cube holds one head.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let single_head = settings.cube.heads.get() == 1;
        CubeUnstagedAttentionMicrokernel::candidates(hw, item, &settings.cube)
            .filter(move |_| single_head)
            .map(|cube| Self { cube })
    }

    /// Its cube's: the slots and the output are written whole lines at a time.
    fn vectorize(&self, cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        self.cube.vectorize(cube_space, vectorization);
    }

    /// Its cube's, walking a cube's run of the keys as it would walk them all; then its own: the
    /// cube's partial of each row of its box written to its slot
    /// ([`AttentionWorkItem::partial_stream`]). A routine that merges in the same launch counts the
    /// merge's read.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, cube_space, planes, estimate);
        estimate.staging = item.with_partial_write(estimate.staging.take(), cube_space);
    }
}

impl AttentionMicrokernel for HypercubeUnstagedAttentionMicrokernel {
    /// Its cube's.
    fn cache_order(&self) -> CacheOrder {
        self.cube.cache_order()
    }

    /// Its cube's.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.cube.served(item)
    }
}

/// `cube`'s plane, what of it is not a plane of one head, and the steps a page holds where it
/// walks pages.
fn write_listed(
    cube: &CubeUnstagedAttentionMicrokernel,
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
    use crate::attention::cube::CubeUnstagedAttentionMicrokernelSettings;
    use crate::attention::{AttentionCacheKind, AttentionOperands, AttentionReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    /// Its partial task names one head in its slot box, so a setting holding more than one head
    /// in a cube yields no candidate.
    #[test]
    fn a_multi_head_cube_declines() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let item = AttentionWorkItem {
            elements: AttentionOperands {
                query: f16,
                key: f16,
                value: f16,
                out: f16,
            },
            sum: f32,
            head_dim: 128,
            val_dim: 128,
            group: 4,
            cache: AttentionCacheKind::Sequences,
            reading: AttentionReading::Rounded,
        };
        let multi_head = HypercubeUnstagedAttentionMicrokernelSettings {
            cube: CubeUnstagedAttentionMicrokernelSettings {
                heads: NonZeroUsize::new(2).unwrap(),
                ..CubeUnstagedAttentionMicrokernelSettings::DEFAULT
            },
        };
        assert!(
            HypercubeUnstagedAttentionMicrokernel::best(&devices::m2_pro(), &item, &multi_head)
                .is_err()
        );
        assert_eq!(
            HypercubeUnstagedAttentionMicrokernel::best(&devices::h100(), &item, &multi_head).err(),
            Some(Decline::Unserved {
                why: HypercubeUnstagedAttentionMicrokernel::DECLINE
            })
        );
    }
}
