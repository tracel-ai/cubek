//! Compile-time composition blueprint ([`CompositionBlueprint`]) backed by an [`Arc`]-shared
//! handle ([`SharedBlueprint`]) with precomputed deterministic 128-bit hashing.

use core::fmt;
use core::hash::{Hash, Hasher};
use std::sync::Arc;

use cubecl::tile::{Partitioning, StageStorage};
use cubek_std::scope::Scope;

use crate::digest::DigestHasher;
use crate::planning::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel,
    MicrokernelComposition, MicrokernelNode,
};

const SINGLE_TILE_SLOT_COUNT: u16 = 1;
const DEFAULT_UNROLL_COUNT: u8 = 1;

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

/// Shared immutable handle to a compiled [`CompositionBlueprint`]'s payload and precomputed
/// 128-bit digest.
///
/// # Guarantees
///
/// - [`Clone`] runs in constant time without allocating by cloning the underlying [`Arc`].
/// - [`Hash`] writes the precomputed 128-bit digest in constant time.
/// - [`PartialEq`] short-circuits on pointer identity and digest inequality before comparing
///   payload fields.
pub struct SharedBlueprint {
    inner: Arc<CompositionBlueprintInner>,
}

impl SharedBlueprint {
    /// Allocates shared storage for a full stage blueprint payload and precomputes its 128-bit
    /// digest once.
    pub fn new(
        partitioning: Partitioning,
        composition: MicrokernelComposition,
        storage: StageStorage,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::from_data(CompositionBlueprintData::Stage {
            partitioning,
            composition,
            storage,
            reduction_unroll_count,
        })
    }

    fn from_data(data: CompositionBlueprintData) -> Self {
        let mut hasher = DigestHasher::new();
        hasher.hash_value(&data);
        let stable_hash = hasher.finish_u128();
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
            _ => panic!("SharedBlueprint::partitioning called on a node-only blueprint"),
        }
    }

    /// Borrows the compile-time microkernel sequence executed within the owning scope.
    ///
    /// # Panics
    ///
    /// Panics if called on a lightweight node-only dispatch blueprint; use
    /// [`CompositionBlueprint::scope`], [`CompositionBlueprint::step_count`], and
    /// [`CompositionBlueprint::step_at`] for uniform access across all representations.
    pub fn composition(&self) -> &MicrokernelComposition {
        match &self.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition,
            _ => panic!("SharedBlueprint::composition called on a node-only blueprint"),
        }
    }

    /// Borrows the shared-memory or register stage layout used by the launch.
    pub fn storage(&self) -> &StageStorage {
        match &self.inner.data {
            CompositionBlueprintData::Stage { storage, .. }
            | CompositionBlueprintData::Contract { storage, .. }
            | CompositionBlueprintData::Attention { storage, .. } => storage,
            CompositionBlueprintData::AttentionBackward { .. } => &StageStorage::STRIDED,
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
            CompositionBlueprintData::AttentionBackward { .. } => DEFAULT_UNROLL_COUNT,
        }
    }

    /// Returns the precomputed 128-bit digest of this blueprint's compile-time payload.
    pub fn digest(&self) -> u128 {
        self.inner.stable_hash
    }
}

impl Clone for SharedBlueprint {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl PartialEq for SharedBlueprint {
    fn eq(&self, other: &Self) -> bool {
        blueprints_equal(&self.inner, &other.inner)
    }
}

fn blueprints_equal(
    left: &Arc<CompositionBlueprintInner>,
    right: &Arc<CompositionBlueprintInner>,
) -> bool {
    Arc::ptr_eq(left, right) || (left.stable_hash == right.stable_hash && left.data == right.data)
}

impl Eq for SharedBlueprint {}

impl Hash for SharedBlueprint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.inner.stable_hash);
    }
}

impl fmt::Debug for SharedBlueprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner.data {
            CompositionBlueprintData::Stage {
                partitioning,
                composition,
                storage,
                reduction_unroll_count,
            } => f
                .debug_struct("SharedBlueprint")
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
                .debug_struct("SharedBlueprint")
                .field("scope", scope)
                .field("contract", contract)
                .field("storage", storage)
                .field("tile_slot_count", tile_slot_count)
                .field("reduction_unroll_count", reduction_unroll_count)
                .finish(),
            CompositionBlueprintData::Attention {
                scope,
                attention,
                storage,
                tile_slot_count,
                reduction_unroll_count,
            } => f
                .debug_struct("SharedBlueprint")
                .field("scope", scope)
                .field("attention", attention)
                .field("storage", storage)
                .field("tile_slot_count", tile_slot_count)
                .field("reduction_unroll_count", reduction_unroll_count)
                .finish(),
            CompositionBlueprintData::AttentionBackward { scope, backward } => f
                .debug_struct("SharedBlueprint")
                .field("scope", scope)
                .field("backward", backward)
                .finish(),
        }
    }
}

/// Compile-time decisions crossed into a composition kernel launch.
///
/// Holds exclusively the partitioning (when prepared from a stage), microkernel composition, stage
/// storage layout, and reduction unroll count — omitting runtime extents, vector widths, cube
/// order, and raw settings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompositionBlueprint {
    /// Shared immutable blueprint payload with precomputed 128-bit digest.
    pub shared: SharedBlueprint,
}

impl CompositionBlueprint {
    /// Constructs a blueprint from its partitioning, microkernel composition, stage storage, and
    /// reduction unroll count.
    pub fn new(
        partitioning: Partitioning,
        composition: MicrokernelComposition,
        storage: StageStorage,
        reduction_unroll_count: u8,
    ) -> Self {
        Self {
            shared: SharedBlueprint::new(
                partitioning,
                composition,
                storage,
                reduction_unroll_count,
            ),
        }
    }

    /// Constructs a single-node blueprint with strided storage, one tile slot, and unroll count 1.
    pub fn single(scope: Scope, partitioning: Partitioning, node: MicrokernelNode) -> Self {
        Self::single_with(
            scope,
            partitioning,
            node,
            StageStorage::STRIDED,
            SINGLE_TILE_SLOT_COUNT,
            DEFAULT_UNROLL_COUNT,
        )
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
        Self::for_contract_with(
            scope,
            contract,
            StageStorage::STRIDED,
            SINGLE_TILE_SLOT_COUNT,
            DEFAULT_UNROLL_COUNT,
        )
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
        Self {
            shared: SharedBlueprint::from_data(CompositionBlueprintData::Contract {
                scope,
                contract,
                storage,
                tile_slot_count,
                reduction_unroll_count,
            }),
        }
    }

    /// Constructs a forward-attention kernel dispatch blueprint with strided storage, omitting a
    /// duplicate `Partitioning` and boxing the attention descriptor.
    pub fn for_attention(scope: Scope, attention: AttentionMicrokernel) -> Self {
        Self::for_attention_with(
            scope,
            attention,
            StageStorage::STRIDED,
            SINGLE_TILE_SLOT_COUNT,
            DEFAULT_UNROLL_COUNT,
        )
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
        Self {
            shared: SharedBlueprint::from_data(CompositionBlueprintData::Attention {
                scope,
                attention: Box::new(attention),
                storage,
                tile_slot_count,
                reduction_unroll_count,
            }),
        }
    }

    /// Constructs an attention-backward kernel dispatch blueprint omitting a duplicate
    /// `Partitioning` and boxing the backward descriptor.
    pub fn for_attention_backward(scope: Scope, backward: AttentionBackwardMicrokernel) -> Self {
        Self {
            shared: SharedBlueprint::from_data(CompositionBlueprintData::AttentionBackward {
                scope,
                backward: Box::new(backward),
            }),
        }
    }

    /// Borrows the partitioning of the stage space into nested scope levels.
    ///
    /// # Panics
    ///
    /// Panics if called on a lightweight node-only dispatch blueprint constructed without a stage
    /// partitioning.
    pub fn partitioning(&self) -> &Partitioning {
        self.shared.partitioning()
    }

    /// Borrows the compile-time microkernel sequence executed within the owning scope.
    ///
    /// # Panics
    ///
    /// Panics if called on a lightweight node-only dispatch blueprint.
    pub fn composition(&self) -> &MicrokernelComposition {
        self.shared.composition()
    }

    /// Returns the execution [`Scope`] owning this blueprint.
    pub fn scope(&self) -> Scope {
        match &self.shared.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.scope,
            CompositionBlueprintData::Contract { scope, .. }
            | CompositionBlueprintData::Attention { scope, .. }
            | CompositionBlueprintData::AttentionBackward { scope, .. } => *scope,
        }
    }

    /// Returns the number of microkernel steps in this blueprint.
    pub fn step_count(&self) -> usize {
        match &self.shared.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps.len(),
            CompositionBlueprintData::Contract { .. }
            | CompositionBlueprintData::Attention { .. }
            | CompositionBlueprintData::AttentionBackward { .. } => 1,
        }
    }

    /// Returns the microkernel node at `index`.
    ///
    /// # Assumptions
    ///
    /// - `index < self.step_count()`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.step_count()`, violating its Assumption.
    pub fn step_at(&self, index: usize) -> MicrokernelNode {
        match &self.shared.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps[index].clone(),
            CompositionBlueprintData::Contract { contract, .. } => {
                assert_eq!(index, 0, "node-only blueprint has exactly one step");
                MicrokernelNode::Contract(contract.clone())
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

    /// Borrows the microkernel node at `index`, if present on a prepared-stage blueprint.
    pub fn node_at(&self, index: usize) -> Option<&MicrokernelNode> {
        match &self.shared.inner.data {
            CompositionBlueprintData::Stage { composition, .. } => composition.steps.get(index),
            CompositionBlueprintData::Contract { .. }
            | CompositionBlueprintData::Attention { .. }
            | CompositionBlueprintData::AttentionBackward { .. } => None,
        }
    }

    /// Borrows the shared-memory or register stage layout used by the launch.
    pub fn storage(&self) -> &StageStorage {
        self.shared.storage()
    }

    /// Returns the bounded loop unroll count along the reduction dimension.
    pub fn reduction_unroll_count(&self) -> u8 {
        self.shared.reduction_unroll_count()
    }
}

#[cfg(test)]
mod tests {
    use core::hash::{Hash, Hasher};
    use core::mem::size_of;
    use std::collections::hash_map::DefaultHasher;
    use std::sync::Arc;

    use super::CompositionBlueprint;
    use crate::planning::{
        AttentionMicrokernel, MapMicrokernel, MicrokernelComposition, MicrokernelNode,
    };
    use cubecl::tile::{Dimension, Levels, Partitioning, Space, StageStorage};
    use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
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
            steps: vec![MicrokernelNode::Map(MapMicrokernel::UnitZero(
                UnitDirectZeroMicrokernel {},
            ))],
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
        assert_eq!(size_of::<CompositionBlueprint>(), size_of::<usize>());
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
        let original = sample_blueprint(32, 2);
        let cloned = original.clone();
        assert!(Arc::ptr_eq(&original.shared.inner, &cloned.shared.inner));
        assert_eq!(original, cloned);
        assert_eq!(hash_of(&original), hash_of(&cloned));
    }

    #[test]
    fn distinct_blueprints_compare_unequal_and_differ_in_hash() {
        let b1 = sample_blueprint(16, 1);
        let b2 = sample_blueprint(16, 2);
        assert_ne!(b1, b2);
        assert_ne!(b1.shared.digest(), b2.shared.digest());
    }

    #[test]
    fn node_only_attention_blueprint_hashes_and_exposes_step_without_partitioning() {
        let a = CompositionBlueprint::for_attention(
            Scope::Unit,
            AttentionMicrokernel::UnitConvertQuery,
        );
        let b = CompositionBlueprint::for_attention(
            Scope::Unit,
            AttentionMicrokernel::UnitConvertQuery,
        );
        assert_eq!(a.scope(), Scope::Unit);
        assert_eq!(a.step_count(), 1);
        assert_eq!(
            a.step_at(0),
            MicrokernelNode::Attention(Box::new(AttentionMicrokernel::UnitConvertQuery))
        );
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
        assert_ne!(a, sample_blueprint(16, 1));
    }
}
