use crate::attention::cube::{CubeAttentionMicrokernel, CubePlaneReads};
use crate::attention::hypercube::HypercubeAttentionMicrokernelSettings;
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionWorkItem, CacheOrder, G, Q,
};
use crate::split_keys_merge::SlotShape;
use crate::split_keys_merge::hypercube::HypercubeMergeShape;
use core::num::NonZeroUsize;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, GlobalStream, KernelEstimate, Microkernel};

/// A box of queries of one head several cubes own together: every cube walks its own run of the
/// keys with the cube microkernel, and each of its planes leaves its queries'
/// partial in a slot of its own, for the routine to merge into the output where it says the
/// partials meet.
///
/// The keys are cut across cubes, and inside each cube across its planes: they are the contracted
/// dimension of `p · value` and the columns of `query · keyᵀ`, so each plane scores only its part
/// of its cube's run, and the rows' running max and sum are what let the planes' sums add. No cube
/// waits on another: a cube spinning on a counter another cube moves holds the device until that
/// cube runs, which, where cubes are not preempted, as on Metal, can be never.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeAttentionMicrokernel {
    /// What each of its cubes runs on its run of the keys; the plane that merges a box's slots
    /// shares a row's work across its cube's units.
    pub cube: CubeAttentionMicrokernel,
}

impl Microkernel for HypercubeAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = HypercubeAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the hypercube attention needs a cube microkernel the device \
         runs and a plane width the device commits to; cubes that stage hold one plane along the \
         keys";

    /// The hypercube's settings over plane fragments, then over plane shuffles
    /// ([`HypercubeAttentionMicrokernelSettings::listed`]).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        [
            HypercubeAttentionMicrokernelSettings::FRAGMENT,
            HypercubeAttentionMicrokernelSettings::SHUFFLE,
        ]
        .into_iter()
        .flat_map(|lead| lead.listed(hw))
        .collect()
    }

    /// Its cube microkernel's candidates at its cube's settings
    /// ([`CubeAttentionMicrokernel::candidates`]).
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        // A staging cube's planes leave their slots through one window of the cube's queries, so
        // planes holding the same queries cannot split their keys.
        let one_along_keys = settings.cube.planes_along_keys.get() == 1;
        CubeAttentionMicrokernel::candidates(hw, item, &settings.cube)
            .filter(move |cube| cube.plane.reads() == CubePlaneReads::Global || one_along_keys)
            .map(|cube| Self { cube })
    }

    /// Its cube's: the slots and the output are written whole lines at a time.
    fn vectorize(&self, cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        self.cube.vectorize(cube_space, vectorization);
    }

    /// Its cube's, walking a cube's run of the keys as it would walk them all; then its own: the
    /// cube's partial of each row of its box, a row of the value dim, its max and its sum,
    /// written to its slot. A routine that merges in the same launch counts the merge's read.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, cube_space, planes, estimate);
        if let Some(staging) = estimate.staging.as_mut() {
            staging.writes.push(Self::partial_stream(item, cube_space));
        }
    }
}

impl HypercubeAttentionMicrokernel {
    /// Global stream of one cube's partial for its box: `rows` of `val_dim` elements plus max and
    /// sum, in the accumulator format.
    pub fn partial_stream(item: &AttentionWorkItem, cube_space: &Space) -> GlobalStream {
        let rows = (cube_space.extent(Q) * cube_space.extent(G)) as u64;
        let size = item.sum.size();
        GlobalStream {
            bytes: rows * (item.val_dim as u64 + 2) * size as u64,
            run_bytes: item.val_dim * size,
        }
    }
    /// Bytes of shared memory one cube holds on `hw`, its stages held as `storage`: what its cube
    /// walks with, then what its planes leave their slots through, in the bytes the walk's stages
    /// free. Each cube walks its run once.
    pub fn shared_memory(
        &self,
        hw: &Hardware,
        item: &AttentionWorkItem,
        storage: &StageStorage,
    ) -> usize {
        let partial = self.cube.plane.partial_bytes(item, self.cube.layout());
        self.cube
            .walk_then_shared_memory(hw, item, storage, partial)
    }

    /// What a merge is compiled for, over `item`'s value dim and the `cubes_along_keys` sharing a
    /// box: a slot for every cube, its planes along the keys merged into it before it is
    /// stored, the merging plane's units, and the `seq_q` queries one merging plane holds.
    pub fn merge_shape(
        &self,
        item: &AttentionWorkItem,
        cubes_along_keys: NonZeroUsize,
        seq_q: usize,
    ) -> HypercubeMergeShape {
        let cubes = cubes_along_keys.get();
        HypercubeMergeShape {
            slots: SlotShape {
                units: self.cube.units,
                val_dim: item.val_dim,
                splits: cubes,
            },
            cubes,
            seq_q,
        }
    }
}

/// Its plane, any multi-head or multi-plane cube counts, and the steps a page holds where it walks
/// pages.
impl core::fmt::Display for HypercubeAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube.plane)?;
        let layout = self.cube.layout();
        for (name, count) in [
            ("heads", layout.heads),
            ("planes_along_queries", layout.planes_along_queries),
            ("planes_along_keys", layout.planes_along_keys),
        ]
        .into_iter()
        .filter(|&(_, count)| count > 1)
        {
            write!(f, " {name}={count}")?;
        }
        if let Some(steps) = self.cube.page_steps {
            write!(f, " page_steps={steps}")?;
        }
        Ok(())
    }
}

impl AttentionMicrokernel for HypercubeAttentionMicrokernel {
    /// Its cube's.
    fn cache_order(&self) -> CacheOrder {
        self.cube.cache_order()
    }

    /// Its cube's.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        self.cube.served(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionCacheKind, AttentionOperands, AttentionReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn shuffle_microkernel(
        heads: usize,
        planes_along_queries: usize,
        planes_along_keys: usize,
        page_steps: Option<usize>,
    ) -> HypercubeAttentionMicrokernel {
        let hw = devices::strix_halo();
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
            group: heads.max(1),
            head_dim: 128,
            val_dim: 128,
        };
        let mut settings = HypercubeAttentionMicrokernelSettings::SHUFFLE;
        settings.cube.heads = NonZeroUsize::new(heads).unwrap();
        settings.cube.planes_along_queries = NonZeroUsize::new(planes_along_queries).unwrap();
        settings.cube.planes_along_keys = NonZeroUsize::new(planes_along_keys).unwrap();
        let mut mk = HypercubeAttentionMicrokernel::best(&hw, &item, &settings)
            .expect("the device runs shuffle attention");
        mk.cube.page_steps = page_steps.and_then(NonZeroUsize::new);
        mk
    }

    /// Single-head, single-plane hypercube microkernels without paging display only their plane.
    #[test]
    fn display_omits_unit_cube_counts_and_page_steps() {
        let mk = shuffle_microkernel(1, 1, 1, None);
        assert_eq!(format!("{mk}"), format!("{}", mk.cube.plane));
    }

    /// Multi-head and multi-plane cube counts appear in `Display` output when greater than one.
    #[test]
    fn display_includes_non_unit_cube_counts() {
        let mk = shuffle_microkernel(4, 2, 4, None);
        assert_eq!(
            format!("{mk}"),
            format!(
                "{} heads=4 planes_along_queries=2 planes_along_keys=4",
                mk.cube.plane
            )
        );
    }

    /// Paged hypercube microkernels append `page_steps` in `Display` output.
    #[test]
    fn display_includes_page_steps_when_present() {
        let mk = shuffle_microkernel(1, 1, 1, Some(4));
        assert_eq!(format!("{mk}"), format!("{} page_steps=4", mk.cube.plane));
    }
}
