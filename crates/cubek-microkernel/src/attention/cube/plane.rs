use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernel, PlaneFragmentAttentionMicrokernelSettings,
    PlaneShuffleAttentionMicrokernel, PlaneShuffleAttentionMicrokernelSettings, QueryHolder,
};
use crate::attention::{AttentionMicrokernel, AttentionOperand, AttentionWorkItem, CacheOrder};
use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, Decline, Vectorization};
use cubecl::tile::{Levels, Space, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel, StageLayout};

/// Shared-memory alignment in bytes applied to each scratch allocation used when draining
/// fragment partials.
const PARTIAL_SCRATCH_ALIGNMENT_BYTES: usize = 128;

/// The plane microkernel a cube runs on each of its planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::large_enum_variant,
    reason = "a setting a kernel compiles, held by value as the cube's other knobs are; the \
              fragment plane holds its two products' planes"
)]
pub enum CubeAttentionPlane {
    /// Fragments of a square matrix instruction, against the keys the cube stages.
    Fragment(PlaneFragmentAttentionMicrokernel),
    /// Teams of units scoring each key where it lies, summing across the plane.
    Shuffle(PlaneShuffleAttentionMicrokernel),
}

/// The settings of the plane microkernel a cube runs on each of its planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeAttentionPlaneSettings {
    Fragment(PlaneFragmentAttentionMicrokernelSettings),
    Shuffle(PlaneShuffleAttentionMicrokernelSettings),
}

/// Where a plane microkernel's steps read their keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubePlaneReads {
    /// The cube's stage: the cube copies each step of keys and values into shared memory once
    /// for all its planes, and stages its query before the walk.
    Stage,
    /// Where they lie: each plane reads its own keys of each step, and the cube stages nothing.
    Global,
}

/// How a cube lays its planes over its box: a plane for every head it holds, along every plane of
/// a head's queries, along every plane of the same rows' keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubePlaneLayout {
    pub heads: usize,
    pub planes_along_queries: usize,
    pub planes_along_keys: usize,
}

impl CubePlaneLayout {
    /// Planes one cube holds.
    pub fn planes(&self) -> usize {
        self.heads * self.planes_along_queries * self.planes_along_keys
    }

    /// Groups of planes holding the same rows, one for every head along every plane of its
    /// queries.
    pub fn row_groups(&self) -> usize {
        self.heads * self.planes_along_queries
    }
}

impl CubeAttentionPlaneSettings {
    /// Whether each plane holds its query in registers ([`QueryHolder::Registers`]).
    pub fn holds_query(&self) -> bool {
        match self {
            Self::Fragment(plane) => plane.query == QueryHolder::Registers,
            Self::Shuffle(_) => false,
        }
    }

    /// What the routines whose cubes run planes of this kind are named after, as a cube of
    /// fragments is `cube-fragment-attention`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Fragment(_) => PlaneFragmentAttentionMicrokernel::NAME,
            Self::Shuffle(_) => PlaneShuffleAttentionMicrokernel::NAME,
        }
    }

    /// Why a device runs no plane at these settings.
    pub fn decline(&self) -> &'static str {
        match self {
            Self::Fragment(_) => PlaneFragmentAttentionMicrokernel::DECLINE,
            Self::Shuffle(_) => PlaneShuffleAttentionMicrokernel::DECLINE,
        }
    }
}

impl core::fmt::Display for CubeAttentionPlaneSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Fragment(settings) => settings.fmt(f),
            Self::Shuffle(settings) => settings.fmt(f),
        }
    }
}

impl CubeAttentionPlane {
    /// Every plane this device can run `item` on at `settings`, best first.
    pub fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &CubeAttentionPlaneSettings,
    ) -> Vec<Self> {
        match settings {
            CubeAttentionPlaneSettings::Fragment(settings) => {
                PlaneFragmentAttentionMicrokernel::candidates(hw, item, settings)
                    .map(Self::Fragment)
                    .collect()
            }
            CubeAttentionPlaneSettings::Shuffle(settings) => {
                PlaneShuffleAttentionMicrokernel::candidates(hw, item, settings)
                    .map(Self::Shuffle)
                    .collect()
            }
        }
    }

    /// Where its steps read their keys and values: the cube's stage for fragments, which load each
    /// stage from shared memory, and where they lie for a shuffle, each team reading its keys of
    /// every step.
    pub fn reads(&self) -> CubePlaneReads {
        match self {
            Self::Fragment(_) => CubePlaneReads::Stage,
            Self::Shuffle(_) => CubePlaneReads::Global,
        }
    }

    /// Whether the cube stages its query for its planes: they read it from a stage, none where they
    /// hold it in registers ([`QueryHolder`]) or read it where it lies.
    pub fn stages_query(&self) -> bool {
        match self {
            Self::Fragment(plane) => plane.query_holder() == QueryHolder::Stage,
            Self::Shuffle(_) => false,
        }
    }

    /// The levels inside one plane's box of one step of keys, which the cube states its planes and
    /// its walk around.
    pub fn tiling(&self) -> Levels {
        match self {
            Self::Fragment(plane) => plane.tiling(),
            Self::Shuffle(plane) => plane.tiling(),
        }
    }

    /// Query positions one plane owns, of one head.
    pub fn seq_q(&self) -> usize {
        match self {
            Self::Fragment(plane) => plane.seq_q(),
            Self::Shuffle(plane) => plane.seq_q(),
        }
    }

    /// Keys one plane takes in one step.
    pub fn seq_kv(&self) -> usize {
        match self {
            Self::Fragment(plane) => plane.seq_kv(),
            Self::Shuffle(plane) => plane.seq_kv(),
        }
    }

    /// Bytes of shared memory one plane holds while the cube walks, beside the cube's own.
    pub fn window_bytes(&self, item: &AttentionWorkItem) -> usize {
        match self {
            Self::Fragment(plane) => plane.window_bytes(item),
            Self::Shuffle(plane) => plane.window_bytes(item),
        }
    }

    /// Bytes of shared memory a cube laid out as `layout` holds for its planes that split the same
    /// rows' keys to meet in once the walk ends; none where no planes split them.
    ///
    /// Fragments meet in the sum of the products of the planes holding the same rows and every
    /// plane's softmax state, beside the stages: the compiler does not hand a freed stage's bytes
    /// to what is declared after it. A shuffle meets in a slot for every plane of every row: a
    /// line of each element of a value, and its running max and sum
    /// ([`SlotShape`](crate::split_keys_merge::SlotShape)).
    pub fn merge_bytes(&self, item: &AttentionWorkItem, layout: CubePlaneLayout) -> usize {
        if layout.planes_along_keys == 1 {
            return 0;
        }
        match self {
            Self::Fragment(_) => {
                let rows = layout.row_groups() * self.seq_q();
                (rows * item.val_dim + layout.planes() * self.seq_q()) * item.sum.size()
            }
            Self::Shuffle(_) => {
                layout.planes() * self.seq_q() * (item.val_dim + 2) * item.sum.size()
            }
        }
    }

    /// Bytes of shared memory a cube laid out as `layout` holds for its planes to leave their rows
    /// in slots.
    ///
    /// Fragments drain in turns through one single-plane window over the value dim plus per-row
    /// scratch cells for each row group's softmax max and sum, each allocation aligned to 128
    /// bytes. A shuffle's rows leave their slots from its units' registers, after its planes that
    /// split the same rows' keys meet ([`merge_bytes`](Self::merge_bytes)).
    ///
    /// # Assumptions
    ///
    /// - `item.sum.size() > 0` and `item.val_dim > 0`.
    /// - `layout` describes the cube's plane counts matching this plane microkernel.
    ///
    /// # Guarantees
    ///
    /// - For [`Self::Fragment`], returns the sum of `CopyEngine::TMA_STAGE_ALIGNMENT` slack for
    ///   `smem_box()` plus the 128-byte-aligned single-plane output window bytes and two
    ///   128-byte-aligned per-row-group softmax state scratch buffers.
    /// - For [`Self::Shuffle`], returns [`Self::merge_bytes`] for `(item, layout)`.
    pub fn partial_bytes(&self, item: &AttentionWorkItem, layout: CubePlaneLayout) -> usize {
        match self {
            Self::Fragment(_) => self.fragment_partial_bytes(item, layout),
            Self::Shuffle(_) => self.merge_bytes(item, layout),
        }
    }

    /// The storage a stage over `stage` of the keys and values its steps read is held in, laid
    /// out as `layout` and filled by `engine`: as a fragment's step reads it
    /// ([`stage_storage`](PlaneFragmentAttentionMicrokernel::stage_storage)), and row-major for a
    /// shuffle, which reads no stage.
    pub fn stage_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        match self {
            Self::Fragment(plane) => plane.stage_storage(layout, engine, stage),
            Self::Shuffle(_) => StageStorage::STRIDED,
        }
    }

    /// The storage its query, staged once over `stage`, is held in, laid out as `layout` lays the
    /// keys and values and filled by `engine`: as a fragment of the score reads it
    /// ([`query_storage`](PlaneFragmentAttentionMicrokernel::query_storage)), so a fragment's rows
    /// of the query meet the banks as a step's rows of the keys do, and row-major for a shuffle,
    /// which reads no stage.
    pub fn query_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &Space,
    ) -> StageStorage {
        match self {
            Self::Fragment(plane) => plane.query_storage(layout, engine, stage),
            Self::Shuffle(_) => StageStorage::STRIDED,
        }
    }

    /// Whether its rows' softmax state merges with another plane's of the same rows, as planes that
    /// split a cube's keys merge it.
    ///
    /// # Errors
    ///
    /// Why it keeps that state where no other holder reaches it.
    pub fn merges_rows(&self) -> Result<(), Decline> {
        match self {
            Self::Fragment(plane) => plane.merges_rows(),
            Self::Shuffle(_) => Ok(()),
        }
    }

    /// The element a stage of its keys and values holds where the stage's fill decodes them, as it
    /// does an operand bound as its words: `f32` where `None`, the element the tile DSL decodes a
    /// packed operand at unless the kernel names another.
    pub fn decoded_stage(&self) -> Option<ElemType> {
        match self {
            Self::Fragment(plane) => plane.decoded_stage(),
            Self::Shuffle(_) => None,
        }
    }

    /// Its accesses' requirements of the operands' widths, its cube covering `cube_space`.
    pub fn vectorize(
        &self,
        cube_space: &Space,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        match self {
            Self::Fragment(plane) => plane.vectorize(cube_space, vectorization),
            Self::Shuffle(plane) => plane.vectorize(cube_space, vectorization),
        }
    }

    /// Its parts of a kernel running `item`, its cube covering `cube_space` on cubes of `planes`.
    pub fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        match self {
            Self::Fragment(plane) => plane.estimate(item, cube_space, planes, estimate),
            Self::Shuffle(plane) => plane.estimate(item, cube_space, planes, estimate),
        }
    }

    /// The lines its planes read the cache in ([`AttentionMicrokernel::cache_order`]).
    pub fn cache_order(&self) -> CacheOrder {
        match self {
            Self::Fragment(plane) => plane.cache_order(),
            Self::Shuffle(plane) => plane.cache_order(),
        }
    }

    /// `item` as its steps read it ([`AttentionMicrokernel::served`]).
    pub fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        match self {
            Self::Fragment(plane) => plane.served(item),
            Self::Shuffle(plane) => plane.served(item),
        }
    }
}

impl CubeAttentionPlane {
    fn fragment_partial_bytes(&self, item: &AttentionWorkItem, layout: CubePlaneLayout) -> usize {
        let elem = item.sum.size();
        let out = CopyEngine::TMA_STAGE_ALIGNMENT
            + (self.seq_q() * item.val_dim * elem)
                .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        let state = (layout.row_groups() * self.seq_q() * elem)
            .next_multiple_of(PARTIAL_SCRATCH_ALIGNMENT_BYTES);
        out + 2 * state
    }
}

impl core::fmt::Display for CubeAttentionPlane {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Fragment(plane) => plane.fmt(f),
            Self::Shuffle(plane) => plane.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionCacheKind, AttentionOperands, AttentionReading};
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn f16_item_with_val_dim_count(val_dim: usize) -> AttentionWorkItem {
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
            group: 6,
            head_dim: val_dim,
            val_dim,
        }
    }

    fn fragment_plane(item: &AttentionWorkItem) -> CubeAttentionPlane {
        let hw = devices::offering_cmma(
            devices::strix_halo(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let (row_fragments, key_fragments) = (1, 1);
        let settings = CubeAttentionPlaneSettings::Fragment(
            PlaneFragmentAttentionMicrokernelSettings::fragments(row_fragments, key_fragments),
        );
        CubeAttentionPlane::candidates(&hw, item, &settings)
            .into_iter()
            .next()
            .expect("the device runs a 16x16 f16 fragment plane")
    }

    fn shuffle_plane(item: &AttentionWorkItem) -> CubeAttentionPlane {
        let hw = devices::strix_halo();
        let settings =
            CubeAttentionPlaneSettings::Shuffle(PlaneShuffleAttentionMicrokernelSettings::DEFAULT);
        CubeAttentionPlane::candidates(&hw, item, &settings)
            .into_iter()
            .next()
            .expect("the device runs the default shuffle plane")
    }

    /// Fragment partial scratch includes `CopyEngine::TMA_STAGE_ALIGNMENT` slack for `smem_box()`
    /// and rounds both the single-plane output window and each softmax state buffer up to
    /// 128-byte alignment.
    #[test]
    fn fragment_partial_bytes_aligns_window_and_state_to_128_bytes() {
        let item = f16_item_with_val_dim_count(256);
        let plane = fragment_plane(&item);
        let layout = CubePlaneLayout {
            heads: 1,
            planes_along_queries: 1,
            planes_along_keys: 1,
        };
        // TMA slack (1024) + 16 * 256 * 4 = 16384 (already 128-byte aligned);
        // state = 16 * 4 = 64 -> 128 each.
        assert_eq!(
            plane.partial_bytes(&item, layout),
            CopyEngine::TMA_STAGE_ALIGNMENT + 16_384 + 2 * 128
        );
    }

    /// Adding head or query planes scales only the aligned softmax state buffers while keeping
    /// the fragment output window at a single plane.
    #[test]
    fn fragment_partial_bytes_keeps_single_plane_window_across_row_groups() {
        let item = f16_item_with_val_dim_count(256);
        let plane = fragment_plane(&item);
        let layout = CubePlaneLayout {
            heads: 6,
            planes_along_queries: 1,
            planes_along_keys: 1,
        };
        // TMA slack (1024) + 16 * 256 * 4 = 16384; state = 6 * 16 * 4 = 384 (multiple of 128) each.
        assert_eq!(
            plane.partial_bytes(&item, layout),
            CopyEngine::TMA_STAGE_ALIGNMENT + 16_384 + 2 * 384
        );
    }

    /// Shuffle partial bytes match `merge_bytes`, returning zero without key-splitting planes and
    /// the merge slot footprint when planes split keys.
    #[test]
    fn shuffle_partial_bytes_matches_merge_bytes() {
        let item = f16_item_with_val_dim_count(128);
        let plane = shuffle_plane(&item);
        let unsplit = CubePlaneLayout {
            heads: 2,
            planes_along_queries: 1,
            planes_along_keys: 1,
        };
        let split = CubePlaneLayout {
            heads: 2,
            planes_along_queries: 1,
            planes_along_keys: 4,
        };
        assert_eq!(plane.partial_bytes(&item, unsplit), 0);
        assert_eq!(
            plane.partial_bytes(&item, split),
            plane.merge_bytes(&item, split)
        );
    }
}
