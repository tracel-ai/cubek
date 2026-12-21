//! Compile-time composition blueprint ([`CompositionBlueprint`]) holding only undeducible
//! launch decisions behind a shared [`Arc`] with precomputed deterministic hashing.

use core::fmt;
use core::hash::{Hash, Hasher};
use std::sync::Arc;

use cubecl::tile::{Partitioning, StageStorage};
use cubek_std::scope::Scope;

use crate::planning::{MicrokernelComposition, MicrokernelNode};

const FNV1A_128_OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV1A_128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

/// Deterministic 128-bit FNV-1a hasher used once at [`CompositionBlueprint`] construction so
/// repeated cache lookups hash a precomputed digest in constant time.
struct Fnv1a128 {
    state: u128,
}

impl Fnv1a128 {
    fn new() -> Self {
        Self {
            state: FNV1A_128_OFFSET_BASIS,
        }
    }

    fn finish_u128(&self) -> u128 {
        self.state
    }
}

impl Hasher for Fnv1a128 {
    fn finish(&self) -> u64 {
        (self.state as u64) ^ ((self.state >> 64) as u64)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state ^= u128::from(byte);
            self.state = self.state.wrapping_mul(FNV1A_128_PRIME);
        }
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct CompositionBlueprintData {
    partitioning: Partitioning,
    composition: MicrokernelComposition,
    storage: StageStorage,
    reduction_unroll_count: u8,
}

struct CompositionBlueprintInner {
    data: CompositionBlueprintData,
    stable_hash: u128,
}

/// Compile-time decisions crossed into a composition kernel launch.
///
/// Holds exclusively the partitioning, microkernel composition, stage storage layout, and
/// reduction unroll count — omitting runtime extents, vector widths, cube order, and raw settings.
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
        let data = CompositionBlueprintData {
            partitioning,
            composition,
            storage,
            reduction_unroll_count,
        };
        let stable_hash = hash_blueprint_data(&data);
        Self {
            inner: Arc::new(CompositionBlueprintInner { data, stable_hash }),
        }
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

    /// Borrows the partitioning of the stage space into nested scope levels.
    pub fn partitioning(&self) -> &Partitioning {
        &self.inner.data.partitioning
    }

    /// Borrows the compile-time microkernel sequence executed within the owning scope.
    pub fn composition(&self) -> &MicrokernelComposition {
        &self.inner.data.composition
    }

    /// Borrows the shared-memory or register stage layout used by the launch.
    pub fn storage(&self) -> &StageStorage {
        &self.inner.data.storage
    }

    /// Returns the bounded loop unroll count along the reduction dimension.
    pub fn reduction_unroll_count(&self) -> u8 {
        self.inner.data.reduction_unroll_count
    }

    /// Returns the microkernel node at `index`, if present.
    pub fn node_at(&self, index: usize) -> Option<&MicrokernelNode> {
        self.inner.data.composition.steps.get(index)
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
        f.debug_struct("CompositionBlueprint")
            .field("partitioning", &self.inner.data.partitioning)
            .field("composition", &self.inner.data.composition)
            .field("storage", &self.inner.data.storage)
            .field(
                "reduction_unroll_count",
                &self.inner.data.reduction_unroll_count,
            )
            .finish()
    }
}

fn hash_blueprint_data(data: &CompositionBlueprintData) -> u128 {
    let mut hasher = Fnv1a128::new();
    data.hash(&mut hasher);
    hasher.finish_u128()
}

#[cfg(test)]
mod tests {
    use core::hash::{Hash, Hasher};
    use std::collections::hash_map::DefaultHasher;
    use std::sync::Arc;

    use super::CompositionBlueprint;
    use crate::planning::{MapMicrokernel, MicrokernelComposition, MicrokernelNode};
    use cubecl::tile::{Dimension, Levels, Partitioning, Space, StageStorage};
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
}
