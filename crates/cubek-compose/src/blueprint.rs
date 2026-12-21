//! Compile-time composition blueprint ([`CompositionBlueprint`]) holding only undeducible
//! launch decisions behind a shared [`Arc`] with precomputed deterministic hashing.

use core::fmt;
use core::hash::{Hash, Hasher};
use std::sync::Arc;

use cubecl::tile::{Partitioning, StageStorage};
use cubek_std::scope::Scope;

use crate::planning::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, ReduceMicrokernel,
};

const MIX_SEED_LO: u64 = 0x517c_c1b7_2722_0a95;
const MIX_SEED_HI: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULT_LO: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULT_HI: u64 = 0xbf58_476d_1ce4_e5b9;

/// Deterministic word-at-a-time 128-bit hasher used once at [`CompositionBlueprint`] construction
/// so repeated cache lookups hash a precomputed digest in constant time without byte-wise overhead.
struct FastDigest128 {
    lo: u64,
    hi: u64,
}

impl FastDigest128 {
    #[inline]
    fn new() -> Self {
        Self {
            lo: MIX_SEED_LO,
            hi: MIX_SEED_HI,
        }
    }

    #[inline]
    fn mix_word(&mut self, word: u64) {
        self.lo = self.lo.rotate_left(5).bitxor_mul(word, MIX_MULT_LO);
        self.hi = self
            .hi
            .rotate_left(7)
            .bitxor_mul(word.wrapping_add(self.lo), MIX_MULT_HI);
    }

    #[inline]
    fn finish_u128(&self) -> u128 {
        u128::from(self.lo) | (u128::from(self.hi) << 64)
    }
}

trait BitxorMul {
    fn bitxor_mul(self, rhs: u64, mult: u64) -> u64;
}

impl BitxorMul for u64 {
    #[inline]
    fn bitxor_mul(self, rhs: u64, mult: u64) -> u64 {
        (self ^ rhs).wrapping_mul(mult)
    }
}

impl Hasher for FastDigest128 {
    #[inline]
    fn finish(&self) -> u64 {
        self.lo ^ self.hi
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix_word(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix_word(u64::from_ne_bytes(tail));
            self.mix_word(rem.len() as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix_word(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix_word(i as u64);
        self.mix_word((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix_word(i as u64);
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
enum CompositionBlueprintData {
    /// Full prepared-stage blueprint carrying its partitioning and multi-step composition.
    Stage {
        partitioning: Partitioning,
        composition: MicrokernelComposition,
        storage: StageStorage,
        reduction_unroll_count: u8,
    },
    /// Lightweight contraction kernel dispatch without a duplicate `Partitioning` or `Vec`.
    Contract {
        scope: Scope,
        contract: ContractMicrokernel,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    },
    /// Lightweight pointwise map kernel dispatch without a duplicate `Partitioning` or `Vec`.
    Map { scope: Scope, map: MapMicrokernel },
    /// Lightweight reduction kernel dispatch without a duplicate `Partitioning` or `Vec`.
    Reduce {
        scope: Scope,
        reduce: ReduceMicrokernel,
    },
    /// Lightweight forward-attention kernel dispatch with the large descriptor boxed.
    Attention {
        scope: Scope,
        attention: Box<AttentionMicrokernel>,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    },
    /// Lightweight attention-backward kernel dispatch with the large descriptor boxed.
    AttentionBackward {
        scope: Scope,
        backward: Box<AttentionBackwardMicrokernel>,
    },
}

struct CompositionBlueprintInner {
    data: CompositionBlueprintData,
    stable_hash: u128,
}

/// Compile-time decisions crossed into a composition kernel launch.
///
/// Holds exclusively the partitioning (when prepared from a stage), microkernel composition, stage
/// storage layout, and reduction unroll count — omitting runtime extents, vector widths, cube
/// order, and raw settings.
///
/// # Guarantees
///
/// - [`Clone`] runs in constant time without allocating by sharing immutable storage.
/// - [`Hash`] writes a deterministic 128-bit digest precomputed at construction.
/// - [`PartialEq`] short-circuits on pointer identity and hash inequality before comparing payload
///   fields.
pub struct CompositionBlueprint {
    inner: Arc<CompositionBlueprintInner>,
}

impl CompositionBlueprint {
    /// Constructs a blueprint from its partitioning, microkernel composition, stage storage, and
    /// reduction unroll count, precomputing its deterministic hash once.
    pub fn new(
        partitioning: Partitioning,
        composition: MicrokernelComposition,
        storage: StageStorage,
        reduction_unroll_count: u8,
    ) -> Self {
        let data = CompositionBlueprintData::Stage {
            partitioning,
            composition,
            storage,
            reduction_unroll_count,
        };
        Self::from_data(data)
    }

    /// Constructs a single-node blueprint with strided storage, one tile slot, and unroll count 1.
    pub fn single(scope: Scope, partitioning: Partitioning, node: MicrokernelNode) -> Self {
        Self::single_with(scope, partitioning, node, StageStorage::STRIDED, 1, 1)
    }

    /// Constructs a single-node blueprint with explicit storage, tile-slot count, and reduction
    /// unroll count.
    pub fn single_with(
        scope: Scope,
        partitioning: Partitioning,
        node: MicrokernelNode,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::new(
            partitioning,
            MicrokernelComposition {
                scope,
                steps: vec![node],
                tile_slot_count,
                max_unroll_count: u16::from(reduction_unroll_count),
            },
            storage,
            reduction_unroll_count,
        )
    }

    /// Constructs a contraction kernel dispatch blueprint with strided storage, one tile slot, and
    /// unroll count 1, omitting a duplicate `Partitioning` when the launch already passes one.
    pub fn for_contract(scope: Scope, contract: ContractMicrokernel) -> Self {
        Self::for_contract_with(scope, contract, StageStorage::STRIDED, 1, 1)
    }

    /// Constructs a contraction kernel dispatch blueprint with explicit storage, tile-slot count,
    /// and reduction unroll count, omitting a duplicate `Partitioning`.
    pub fn for_contract_with(
        scope: Scope,
        contract: ContractMicrokernel,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::from_data(CompositionBlueprintData::Contract {
            scope,
            contract,
            storage,
            tile_slot_count,
            reduction_unroll_count,
        })
    }

    /// Constructs a pointwise map kernel dispatch blueprint omitting a duplicate `Partitioning`.
    pub fn for_map(scope: Scope, map: MapMicrokernel) -> Self {
        Self::from_data(CompositionBlueprintData::Map { scope, map })
    }

    /// Constructs a reduction kernel dispatch blueprint omitting a duplicate `Partitioning`.
    pub fn for_reduce(scope: Scope, reduce: ReduceMicrokernel) -> Self {
        Self::from_data(CompositionBlueprintData::Reduce { scope, reduce })
    }

    /// Constructs a forward-attention kernel dispatch blueprint with strided storage, omitting a
    /// duplicate `Partitioning` and boxing the attention descriptor.
    pub fn for_attention(scope: Scope, attention: AttentionMicrokernel) -> Self {
        Self::for_attention_with(scope, attention, StageStorage::STRIDED, 1, 1)
    }

    /// Constructs a forward-attention kernel dispatch blueprint with explicit storage, tile-slot
    /// count, and reduction unroll count, omitting a duplicate `Partitioning`.
    pub fn for_attention_with(
        scope: Scope,
        attention: AttentionMicrokernel,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::from_data(CompositionBlueprintData::Attention {
            scope,
            attention: Box::new(attention),
            storage,
            tile_slot_count,
            reduction_unroll_count,
        })
    }

    /// Constructs an attention-backward kernel dispatch blueprint omitting a duplicate
    /// `Partitioning` and boxing the backward descriptor.
    pub fn for_attention_backward(scope: Scope, backward: AttentionBackwardMicrokernel) -> Self {
        Self::from_data(CompositionBlueprintData::AttentionBackward {
            scope,
            backward: Box::new(backward),
        })
    }

    fn from_data(data: CompositionBlueprintData) -> Self {
        let stable_hash = hash_blueprint_data(&data);
        Self {
            inner: Arc::new(CompositionBlueprintInner { data, stable_hash }),
        }
    }

    /// Borrows the partitioning of the stage space into nested scope levels.
    ///
    /// # Panics
    ///
    /// Panics if called on a lightweight node-only dispatch blueprint constructed without a stage
    /// partitioning.
    pub fn partitioning(&self) -> &Partitioning {
        match &self.inner.data {
            CompositionBlueprintData::Stage { partitioning, .. } => partitioning,
            _ => panic!("CompositionBlueprint::partitioning called on a node-only blueprint"),
        }
    }

    /// Borrows the compile-time microkernel sequence executed within the owning scope.
    ///
    /// # Panics
    ///
    /// Panics if called on a lightweight node-only dispatch blueprint; use
    /// [`scope`](Self::scope), [`step_count`](Self::step_count), and [`step_at`](Self::step_at)
    /// for scope-uniform access across all representations.
    pub fn composition(&self) -> &MicrokernelComposition {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition,
            _ => panic!("CompositionBlueprint::composition called on a node-only blueprint"),
        }
    }

    /// Returns the execution [`Scope`] owning this blueprint.
    pub fn scope(&self) -> Scope {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.scope,
            CompositionBlueprintData::Contract { scope, .. }
            | CompositionBlueprintData::Map { scope, .. }
            | CompositionBlueprintData::Reduce { scope, .. }
            | CompositionBlueprintData::Attention { scope, .. }
            | CompositionBlueprintData::AttentionBackward { scope, .. } => *scope,
        }
    }

    /// Returns the number of microkernel steps in this blueprint.
    pub fn step_count(&self) -> usize {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps.len(),
            CompositionBlueprintData::Contract { .. }
            | CompositionBlueprintData::Map { .. }
            | CompositionBlueprintData::Reduce { .. }
            | CompositionBlueprintData::Attention { .. }
            | CompositionBlueprintData::AttentionBackward { .. } => 1,
        }
    }

    /// Returns the microkernel node at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.step_count()`.
    pub fn step_at(&self, index: usize) -> MicrokernelNode {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps[index].clone(),
            CompositionBlueprintData::Contract { contract, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::Contract(contract.clone())
            }
            CompositionBlueprintData::Map { map, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::Map(map.clone())
            }
            CompositionBlueprintData::Reduce { reduce, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::Reduce(reduce.clone())
            }
            CompositionBlueprintData::Attention { attention, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::Attention(attention.clone())
            }
            CompositionBlueprintData::AttentionBackward { backward, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::AttentionBackward(backward.clone())
            }
        }
    }

    /// Borrows the shared-memory or register stage layout used by the launch.
    pub fn storage(&self) -> &StageStorage {
        match &self.inner.data {
            CompositionBlueprintData::Stage { storage, .. }
            | CompositionBlueprintData::Contract { storage, .. }
            | CompositionBlueprintData::Attention { storage, .. } => storage,
            CompositionBlueprintData::Map { .. }
            | CompositionBlueprintData::Reduce { .. }
            | CompositionBlueprintData::AttentionBackward { .. } => &StageStorage::STRIDED,
        }
    }

    /// Returns the bounded loop unroll count along the reduction dimension.
    pub fn reduction_unroll_count(&self) -> u8 {
        match &self.inner.data {
            CompositionBlueprintData::Stage {
                reduction_unroll_count,
                ..
            }
            | CompositionBlueprintData::Contract {
                reduction_unroll_count,
                ..
            }
            | CompositionBlueprintData::Attention {
                reduction_unroll_count,
                ..
            } => *reduction_unroll_count,
            CompositionBlueprintData::Map { .. }
            | CompositionBlueprintData::Reduce { .. }
            | CompositionBlueprintData::AttentionBackward { .. } => 1,
        }
    }

    /// Returns the microkernel node at `index` for stage blueprints, if present.
    pub fn node_at(&self, index: usize) -> Option<&MicrokernelNode> {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps.get(index),
            _ => None,
        }
    }
}

impl Clone for CompositionBlueprint {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl PartialEq for CompositionBlueprint {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
            || (self.inner.stable_hash == other.inner.stable_hash
                && self.inner.data == other.inner.data)
    }
}

impl Eq for CompositionBlueprint {}

impl Hash for CompositionBlueprint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.inner.stable_hash);
    }
}

impl fmt::Debug for CompositionBlueprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner.data {
            CompositionBlueprintData::Stage {
                partitioning,
                composition,
                storage,
                reduction_unroll_count,
            } => f
                .debug_struct("CompositionBlueprint")
                .field("partitioning", partitioning)
                .field("composition", composition)
                .field("storage", storage)
                .field("reduction_unroll_count", reduction_unroll_count)
                .finish(),
            CompositionBlueprintData::Contract {
                scope,
                contract,
                storage,
                tile_slot_count,
                reduction_unroll_count,
            } => f
                .debug_struct("CompositionBlueprint")
                .field("scope", scope)
                .field("contract", contract)
                .field("storage", storage)
                .field("tile_slot_count", tile_slot_count)
                .field("reduction_unroll_count", reduction_unroll_count)
                .finish(),
            CompositionBlueprintData::Map { scope, map } => f
                .debug_struct("CompositionBlueprint")
                .field("scope", scope)
                .field("map", map)
                .finish(),
            CompositionBlueprintData::Reduce { scope, reduce } => f
                .debug_struct("CompositionBlueprint")
                .field("scope", scope)
                .field("reduce", reduce)
                .finish(),
            CompositionBlueprintData::Attention {
                scope,
                attention,
                storage,
                tile_slot_count,
                reduction_unroll_count,
            } => f
                .debug_struct("CompositionBlueprint")
                .field("scope", scope)
                .field("attention", attention)
                .field("storage", storage)
                .field("tile_slot_count", tile_slot_count)
                .field("reduction_unroll_count", reduction_unroll_count)
                .finish(),
            CompositionBlueprintData::AttentionBackward { scope, backward } => f
                .debug_struct("CompositionBlueprint")
                .field("scope", scope)
                .field("backward", backward)
                .finish(),
        }
    }
}

fn hash_blueprint_data(data: &CompositionBlueprintData) -> u128 {
    let mut hasher = FastDigest128::new();
    data.hash(&mut hasher);
    hasher.finish_u128()
}

#[cfg(test)]
mod tests {
    use core::hash::{Hash, Hasher};
    use std::collections::hash_map::DefaultHasher;
    use std::sync::Arc;

    use super::CompositionBlueprint;
    use crate::planning::{
        MapMicrokernel, MicrokernelComposition, MicrokernelNode, ReduceMicrokernel,
    };
    use cubecl::tile::{Dimension, Levels, Monoid, Partitioning, Space, StageStorage};
    use cubek_microkernel::window_reduce::WindowReduceWorkItem;
    use cubek_microkernel::window_reduce::cube::{
        CubeWindowReduceMicrokernel, CubeWindowReduceMicrokernelSettings,
    };
    use cubek_std::devices;
    use cubek_std::microkernel::Microkernel;
    use cubek_std::scope::Scope;

    fn hash_of(blueprint: &CompositionBlueprint) -> u64 {
        let mut hasher = DefaultHasher::new();
        blueprint.hash(&mut hasher);
        hasher.finish()
    }

    fn sample_blueprint(extent: usize, unroll: u8) -> CompositionBlueprint {
        const M: Dimension = Dimension(0);
        let levels = Levels::leaf(&[(M, 1)]).cubes(&[M]).build();
        let partitioning = Partitioning::new(Space::new(&[(M, extent)]).with_dynamic(&[M]), levels);
        let composition = MicrokernelComposition {
            scope: Scope::Unit,
            steps: vec![MicrokernelNode::Map(MapMicrokernel::UnitConvertQuery)],
            tile_slot_count: 1,
            max_unroll_count: 4,
        };
        CompositionBlueprint::new(partitioning, composition, StageStorage::STRIDED, unroll)
    }

    #[test]
    fn blueprint_ignores_dynamic_extent_differences() {
        let b1 = sample_blueprint(16, 2);
        let b2 = sample_blueprint(64, 2);
        assert_eq!(b1, b2);
        assert_eq!(hash_of(&b1), hash_of(&b2));
    }

    #[test]
    fn clone_shares_allocation_and_preserves_hash_and_equality() {
        assert_eq!(
            core::mem::size_of::<CompositionBlueprint>(),
            core::mem::size_of::<usize>()
        );
        let original = sample_blueprint(32, 2);
        let cloned = original.clone();
        assert!(Arc::ptr_eq(&original.inner, &cloned.inner));
        assert_eq!(original, cloned);
        assert_eq!(hash_of(&original), hash_of(&cloned));
    }

    #[test]
    fn distinct_blueprints_compare_unequal_and_differ_in_hash() {
        let b1 = sample_blueprint(16, 1);
        let b2 = sample_blueprint(16, 2);
        assert_ne!(b1, b2);
        assert_ne!(b1.inner.stable_hash, b2.inner.stable_hash);
    }

    #[test]
    fn node_only_blueprint_hashes_and_exposes_step_without_partitioning() {
        assert!(
            size_of::<super::CompositionBlueprintData>() <= 384,
            "CompositionBlueprintData grew too large: {} B",
            size_of::<super::CompositionBlueprintData>()
        );
        assert!(
            size_of::<MicrokernelNode>() <= 128,
            "MicrokernelNode grew too large: {} B",
            size_of::<MicrokernelNode>()
        );
        let map = MapMicrokernel::UnitConvertQuery;
        let a = CompositionBlueprint::for_map(Scope::Unit, map.clone());
        let b = CompositionBlueprint::for_map(Scope::Unit, map.clone());
        assert_eq!(a.scope(), Scope::Unit);
        assert_eq!(a.step_count(), 1);
        assert_eq!(a.step_at(0), MicrokernelNode::Map(map));
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));

        let window = CubeWindowReduceMicrokernel::best(
            &devices::h100(),
            &WindowReduceWorkItem {
                monoid: Monoid::Sum,
                output_count: 1,
            },
            &CubeWindowReduceMicrokernelSettings {},
        )
        .expect("default window reduce microkernel");
        let reduce = ReduceMicrokernel::CubeWindow(window);
        let ra = CompositionBlueprint::for_reduce(Scope::Cube, reduce.clone());
        let rb = CompositionBlueprint::for_reduce(Scope::Cube, reduce.clone());
        assert_eq!(ra.scope(), Scope::Cube);
        assert_eq!(ra.step_count(), 1);
        assert_eq!(ra.step_at(0), MicrokernelNode::Reduce(reduce));
        assert_eq!(ra, rb);
        assert_eq!(hash_of(&ra), hash_of(&rb));
        assert_ne!(ra, a);
    }
}
