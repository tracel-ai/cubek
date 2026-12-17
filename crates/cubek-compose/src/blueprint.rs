//! Compile-time composition blueprint ([`CompositionBlueprint`]) holding only undeducible
//! launch decisions.

use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, StageStorage};
use cubek_microkernel::attention::AttentionVisibility;
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::unit::UnitAttentionMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::hypercube::HypercubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::unit::UnitKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::cube::CubeQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::unit::UnitQueryGradientMicrokernel;
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::rms_norm::cube::{CubeGroupsRmsNormMicrokernel, CubeRmsNormMicrokernel};
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::scope::Scope;

use crate::compile::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, ReduceMicrokernel, RowNormMicrokernel,
};

/// Compile-time decisions crossed into a composition kernel launch.
///
/// Holds exclusively the partitioning, microkernel composition, stage storage layout, and
/// reduction unroll count — omitting runtime extents, vector widths, cube order, and raw settings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompositionBlueprint {
    /// Partitioning of the stage space into nested scope levels.
    pub partitioning: Partitioning,
    /// Compile-time microkernel sequence executed within the owning scope.
    pub composition: MicrokernelComposition,
    /// Shared-memory or register stage layout used by the launch.
    pub storage: StageStorage,
    /// Bounded loop unroll count along the reduction dimension.
    pub reduction_unroll_count: u8,
}

impl CompositionBlueprint {
    /// Constructs a unit-scope blueprint executing a single tiled-row register contraction.
    pub fn for_unit_registers(
        partitioning: Partitioning,
        microkernel: UnitRegistersMatmulMicrokernel,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Unit,
            partitioning,
            ContractMicrokernel::UnitRegisters(microkernel),
            StageStorage::STRIDED,
            1,
            reduction_unroll_count,
        )
    }

    /// Constructs a unit-scope blueprint executing a single whole-row contraction.
    pub fn for_unit_whole_k(
        partitioning: Partitioning,
        microkernel: UnitRegistersMatmulMicrokernel,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Unit,
            partitioning,
            ContractMicrokernel::UnitWholeK(microkernel),
            StageStorage::STRIDED,
            1,
            reduction_unroll_count,
        )
    }

    /// Constructs a plane-scope blueprint executing a single shuffle contraction.
    pub fn for_plane_shuffle(
        partitioning: Partitioning,
        microkernel: PlaneShuffleMatmulMicrokernel,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Plane,
            partitioning,
            ContractMicrokernel::PlaneShuffle(microkernel),
            StageStorage::STRIDED,
            1,
            reduction_unroll_count,
        )
    }

    /// Constructs a cube-scope blueprint executing a single cube-shuffle contraction.
    pub fn for_cube_shuffle(
        partitioning: Partitioning,
        microkernel: CubeShuffleMatmulResolved,
        reads: MatmulOperands<MatmulRead>,
        persistent: bool,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Cube,
            partitioning,
            ContractMicrokernel::CubeShuffle {
                microkernel,
                reads,
                persistent,
            },
            StageStorage::STRIDED,
            1,
            reduction_unroll_count,
        )
    }

    /// Constructs a cube-scope blueprint executing a single resolved staged contraction.
    pub fn for_cube_staged(
        partitioning: Partitioning,
        walk: CubeStagedMatmulResolved,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Cube,
            partitioning,
            ContractMicrokernel::CubeStaged(walk),
            storage,
            tile_slot_count,
            reduction_unroll_count,
        )
    }

    /// Constructs a hypercube-scope blueprint executing a single staged last-arrival contraction.
    pub fn for_hypercube_staged(
        partitioning: Partitioning,
        walk: HypercubeStagedMatmulResolved,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_contract(
            Scope::Hypercube,
            partitioning,
            ContractMicrokernel::HypercubeStaged(walk),
            storage,
            tile_slot_count,
            reduction_unroll_count,
        )
    }

    /// Constructs a plane-scope blueprint executing a single RMS normalization microkernel.
    pub fn for_plane_rms_norm(
        partitioning: Partitioning,
        microkernel: PlaneRmsNormMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::RowNorm(RowNormMicrokernel::PlaneRmsNorm(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single plane-split RMS normalization
    /// microkernel with rows written or encoded according to `store`.
    pub fn for_cube_rms_norm(
        partitioning: Partitioning,
        microkernel: CubeRmsNormMicrokernel,
        store: RowStore,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm { microkernel, store }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single unit-group RMS normalization
    /// microkernel with rows written or encoded according to `store`.
    pub fn for_cube_groups_rms_norm(
        partitioning: Partitioning,
        microkernel: CubeGroupsRmsNormMicrokernel,
        store: RowStore,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::RowNorm(RowNormMicrokernel::CubeGroupsRmsNorm { microkernel, store }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single SwiGLU microkernel with rows written
    /// or encoded according to `store`.
    pub fn for_cube_swiglu(
        partitioning: Partitioning,
        microkernel: CubeSwigluMicrokernel,
        store: RowStore,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Map(MapMicrokernel::CubeSwiglu { microkernel, store }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single storage relayout copy.
    pub fn for_cube_relayout(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Map(MapMicrokernel::CubeRelayout),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint executing a single zero-fill microkernel.
    pub fn for_unit_zero(
        partitioning: Partitioning,
        microkernel: UnitDirectZeroMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Map(MapMicrokernel::UnitZero(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint executing a single direct reduction microkernel.
    pub fn for_unit_reduce(
        partitioning: Partitioning,
        microkernel: UnitDirectReduceMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint executing a single shuffle reduction microkernel.
    pub fn for_plane_shuffle_reduce(
        partitioning: Partitioning,
        microkernel: PlaneShuffleReduceMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single staged reduction microkernel.
    pub fn for_cube_staged_reduce(
        partitioning: Partitioning,
        microkernel: CubeStagedReduceMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing a single last-arrival split reduction.
    pub fn for_hypercube_last_arrival_reduce(
        partitioning: Partitioning,
        microkernel: HypercubeLastArrivalReduceMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing a single atomic split reduction.
    pub fn for_hypercube_atomic_reduce(
        partitioning: Partitioning,
        microkernel: HypercubeAtomicReduceMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(microkernel)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Returns whether the node at `index` is a cube-scope storage relayout copy.
    pub fn is_cube_relayout_at(&self, index: usize) -> bool {
        matches!(
            self.composition.nodes.get(index),
            Some(MicrokernelNode::Map(MapMicrokernel::CubeRelayout))
        )
    }

    /// Returns the resolved unit zero-fill node at `index`, if present.
    pub fn unit_zero_at(&self, index: usize) -> Option<UnitDirectZeroMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Map(MapMicrokernel::UnitZero(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved unit direct-reduction node at `index`, if present.
    pub fn unit_reduce_at(&self, index: usize) -> Option<UnitDirectReduceMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved plane shuffle-reduction node at `index`, if present.
    pub fn plane_shuffle_reduce_at(&self, index: usize) -> Option<PlaneShuffleReduceMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved cube staged-reduction node at `index`, if present.
    pub fn cube_staged_reduce_at(&self, index: usize) -> Option<CubeStagedReduceMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved hypercube last-arrival reduction node at `index`, if present.
    pub fn hypercube_last_arrival_reduce_at(
        &self,
        index: usize,
    ) -> Option<HypercubeLastArrivalReduceMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved hypercube atomic reduction node at `index`, if present.
    pub fn hypercube_atomic_reduce_at(
        &self,
        index: usize,
    ) -> Option<HypercubeAtomicReduceMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved plane RMS-norm node at `index`, if present.
    pub fn plane_rms_norm_at(&self, index: usize) -> Option<PlaneRmsNormMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::RowNorm(RowNormMicrokernel::PlaneRmsNorm(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved cube RMS-norm node at `index`, if present.
    pub fn cube_rms_norm_at(&self, index: usize) -> Option<(CubeRmsNormMicrokernel, RowStore)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm {
                microkernel,
                store,
            })) => Some((*microkernel, *store)),
            _ => None,
        }
    }

    /// Returns the resolved cube-groups RMS-norm node at `index`, if present.
    pub fn cube_groups_rms_norm_at(
        &self,
        index: usize,
    ) -> Option<(CubeGroupsRmsNormMicrokernel, RowStore)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::RowNorm(RowNormMicrokernel::CubeGroupsRmsNorm {
                microkernel,
                store,
            })) => Some((*microkernel, *store)),
            _ => None,
        }
    }

    /// Returns the resolved cube SwiGLU node at `index`, if present.
    pub fn cube_swiglu_at(&self, index: usize) -> Option<(CubeSwigluMicrokernel, RowStore)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Map(MapMicrokernel::CubeSwiglu { microkernel, store })) => {
                Some((*microkernel, *store))
            }
            _ => None,
        }
    }

    /// Returns the resolved unit-registers contraction node at `index`, if present.
    pub fn unit_registers_at(&self, index: usize) -> Option<UnitRegistersMatmulMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::UnitRegisters(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved unit-whole-K contraction node at `index`, if present.
    pub fn unit_whole_k_at(&self, index: usize) -> Option<UnitRegistersMatmulMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved plane-shuffle contraction node at `index`, if present.
    pub fn plane_shuffle_at(&self, index: usize) -> Option<PlaneShuffleMatmulMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(mk))) => Some(*mk),
            _ => None,
        }
    }

    /// Returns the resolved cube-shuffle contraction node at `index`, if present.
    pub fn cube_shuffle_at(
        &self,
        index: usize,
    ) -> Option<(CubeShuffleMatmulResolved, MatmulOperands<MatmulRead>, bool)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
                microkernel,
                reads,
                persistent,
            })) => Some((*microkernel, *reads, *persistent)),
            _ => None,
        }
    }

    /// Returns the resolved cube-staged contraction node at `index`, if present.
    pub fn cube_staged_at(&self, index: usize) -> Option<CubeStagedMatmulResolved> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(walk))) => Some(*walk),
            _ => None,
        }
    }

    /// Returns the resolved hypercube-staged contraction node at `index`, if present.
    pub fn hypercube_staged_at(&self, index: usize) -> Option<HypercubeStagedMatmulResolved> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeStaged(walk))) => {
                Some(*walk)
            }
            _ => None,
        }
    }

    /// Constructs a unit-scope blueprint composing listed block indices with a cache page table.
    pub fn for_unit_block_pages(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Map(MapMicrokernel::UnitBlockPages),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint converting a strided query into a contiguous buffer.
    pub fn for_unit_convert_query(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Map(MapMicrokernel::UnitConvertQuery),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint executing a single unit attention microkernel.
    pub fn for_unit_attention(
        partitioning: Partitioning,
        microkernel: UnitAttentionMicrokernel,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::Unit {
                microkernel,
                visibility,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single staged attention microkernel.
    pub fn for_cube_staged_attention(
        partitioning: Partitioning,
        microkernel: CubeStagedAttentionMicrokernel,
        storage: StageStorage,
        visibility: AttentionVisibility,
        compact: bool,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::CubeStaged {
                microkernel,
                visibility,
                compact,
            }),
            storage,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing a single shuffle attention microkernel.
    pub fn for_cube_shuffle_attention(
        partitioning: Partitioning,
        microkernel: CubeUnstagedAttentionMicrokernel,
        value_dim_count: usize,
        visibility: AttentionVisibility,
        compact: bool,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::CubeShuffle {
                microkernel,
                value_dim_count,
                visibility,
                compact,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing last-arrival shuffle attention.
    pub fn for_hypercube_last_arrival_shuffle_attention(
        partitioning: Partitioning,
        microkernel: HypercubeUnstagedAttentionMicrokernel,
        merge: HypercubeSplitKeysMergeMicrokernel,
        visibility: AttentionVisibility,
        packed: bool,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::HypercubeLastArrivalShuffle {
                microkernel,
                merge,
                visibility,
                packed,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing partial shuffle attention.
    pub fn for_hypercube_shuffle_partial_attention(
        partitioning: Partitioning,
        microkernel: HypercubeUnstagedAttentionMicrokernel,
        cube_count: usize,
        value_dim_count: usize,
        visibility: AttentionVisibility,
        packed: bool,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::HypercubeShufflePartial {
                microkernel,
                cube_count,
                value_dim_count,
                visibility,
                packed,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing partial staged fragment attention.
    pub fn for_hypercube_fragment_partial_attention(
        partitioning: Partitioning,
        microkernel: HypercubeStagedAttentionMicrokernel,
        cube_count: usize,
        visibility: AttentionVisibility,
        storage: StageStorage,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::HypercubeFragmentPartial {
                microkernel,
                cube_count,
                visibility,
            }),
            storage,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing streaming staged fragment attention.
    pub fn for_hypercube_stream_fragment_attention(
        partitioning: Partitioning,
        microkernel: HypercubeStagedAttentionMicrokernel,
        split_count: usize,
        visibility: AttentionVisibility,
        storage: StageStorage,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::HypercubeStreamFragment {
                microkernel,
                split_count,
                visibility,
            }),
            storage,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint executing a split-keys merge microkernel.
    pub fn for_plane_split_keys_merge(
        partitioning: Partitioning,
        merge: PlaneSplitKeysMergeMicrokernel,
    ) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::Attention(AttentionMicrokernel::PlaneSplitKeysMerge(merge)),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint executing unit query-gradient backward attention.
    pub fn for_unit_query_gradient(
        partitioning: Partitioning,
        microkernel: UnitQueryGradientMicrokernel,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::UnitQueryGradient {
                microkernel,
                visibility,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a unit-scope blueprint executing unit key/value-gradient backward attention.
    pub fn for_unit_key_gradient(
        partitioning: Partitioning,
        microkernel: UnitKeyGradientMicrokernel,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Unit,
            partitioning,
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::UnitKeyGradient {
                microkernel,
                visibility,
            }),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint executing fragment query-gradient backward attention.
    pub fn for_plane_fragment_query_gradient(
        partitioning: Partitioning,
        microkernel: PlaneQueryGradientMicrokernel,
        pipelining: Pipelining,
        plane_count: usize,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneFragmentQueryGradient {
                    microkernel,
                    pipelining,
                    plane_count,
                    visibility,
                },
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint executing fragment key/value-gradient backward attention.
    pub fn for_plane_fragment_key_gradient(
        partitioning: Partitioning,
        microkernel: PlaneKeyGradientMicrokernel,
        pipelining: Pipelining,
        plane_count: usize,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneFragmentKeyGradient {
                    microkernel,
                    pipelining,
                    plane_count,
                    visibility,
                },
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint executing attention backward `delta` dot products.
    pub fn for_plane_delta(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::PlaneDelta),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint casting atomic key and value gradient sums.
    pub fn for_plane_cast_key_gradient(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::PlaneCastKeyGradient),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a plane-scope blueprint casting an atomic query gradient sum.
    pub fn for_plane_cast_query_gradient(partitioning: Partitioning) -> Self {
        Self::single_node(
            Scope::Plane,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneCastQueryGradient,
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing staged query-gradient backward attention.
    pub fn for_cube_staged_query_gradient(
        partitioning: Partitioning,
        microkernel: CubeQueryGradientMicrokernel,
        pipelining: Pipelining,
        visibility: AttentionVisibility,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::CubeStagedQueryGradient {
                    microkernel,
                    pipelining,
                    visibility,
                },
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a cube-scope blueprint executing staged key/value-gradient backward attention.
    pub fn for_cube_staged_key_gradient(
        partitioning: Partitioning,
        microkernel: CubeKeyGradientMicrokernel,
        pipelining: Pipelining,
        visibility: AttentionVisibility,
        atomic_sum: bool,
    ) -> Self {
        Self::single_node(
            Scope::Cube,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::CubeStagedKeyGradient {
                    microkernel,
                    pipelining,
                    visibility,
                    atomic_sum,
                },
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Constructs a hypercube-scope blueprint executing staged key/value/query backward attention.
    pub fn for_hypercube_key_gradient(
        partitioning: Partitioning,
        microkernel: HypercubeKeyGradientMicrokernel,
        pipelining: Pipelining,
        visibility: AttentionVisibility,
        atomic_kv: bool,
    ) -> Self {
        Self::single_node(
            Scope::Hypercube,
            partitioning,
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::HypercubeKeyGradient {
                    microkernel,
                    pipelining,
                    visibility,
                    atomic_kv,
                },
            ),
            StageStorage::STRIDED,
            1,
            1,
        )
    }

    /// Returns whether the node at `index` is a unit-scope block-pages composition.
    pub fn is_unit_block_pages_at(&self, index: usize) -> bool {
        matches!(
            self.composition.nodes.get(index),
            Some(MicrokernelNode::Map(MapMicrokernel::UnitBlockPages))
        )
    }

    /// Returns whether the node at `index` is a unit-scope query conversion.
    pub fn is_unit_convert_query_at(&self, index: usize) -> bool {
        matches!(
            self.composition.nodes.get(index),
            Some(MicrokernelNode::Map(MapMicrokernel::UnitConvertQuery))
        )
    }

    /// Returns the resolved unit attention node at `index`, if present.
    pub fn unit_attention_at(
        &self,
        index: usize,
    ) -> Option<(UnitAttentionMicrokernel, AttentionVisibility)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::Unit {
                microkernel,
                visibility,
            })) => Some((*microkernel, *visibility)),
            _ => None,
        }
    }

    /// Returns the resolved cube staged attention node at `index`, if present.
    pub fn cube_staged_attention_at(
        &self,
        index: usize,
    ) -> Option<(CubeStagedAttentionMicrokernel, AttentionVisibility, bool)> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::CubeStaged {
                microkernel,
                visibility,
                compact,
            })) => Some((*microkernel, *visibility, *compact)),
            _ => None,
        }
    }

    /// Returns the resolved cube shuffle attention node at `index`, if present.
    pub fn cube_shuffle_attention_at(
        &self,
        index: usize,
    ) -> Option<(
        CubeUnstagedAttentionMicrokernel,
        usize,
        AttentionVisibility,
        bool,
    )> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::CubeShuffle {
                microkernel,
                value_dim_count,
                visibility,
                compact,
            })) => Some((*microkernel, *value_dim_count, *visibility, *compact)),
            _ => None,
        }
    }

    /// Returns the resolved hypercube last-arrival shuffle attention node at `index`, if present.
    pub fn hypercube_last_arrival_shuffle_attention_at(
        &self,
        index: usize,
    ) -> Option<(
        HypercubeUnstagedAttentionMicrokernel,
        HypercubeSplitKeysMergeMicrokernel,
        AttentionVisibility,
        bool,
    )> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(
                AttentionMicrokernel::HypercubeLastArrivalShuffle {
                    microkernel,
                    merge,
                    visibility,
                    packed,
                },
            )) => Some((*microkernel, *merge, *visibility, *packed)),
            _ => None,
        }
    }

    /// Returns the resolved hypercube shuffle partial attention node at `index`, if present.
    pub fn hypercube_shuffle_partial_attention_at(
        &self,
        index: usize,
    ) -> Option<(
        HypercubeUnstagedAttentionMicrokernel,
        usize,
        usize,
        AttentionVisibility,
        bool,
    )> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::HypercubeShufflePartial {
                microkernel,
                cube_count,
                value_dim_count,
                visibility,
                packed,
            })) => Some((
                *microkernel,
                *cube_count,
                *value_dim_count,
                *visibility,
                *packed,
            )),
            _ => None,
        }
    }

    /// Returns the resolved hypercube fragment partial attention node at `index`, if present.
    pub fn hypercube_fragment_partial_attention_at(
        &self,
        index: usize,
    ) -> Option<(
        HypercubeStagedAttentionMicrokernel,
        usize,
        AttentionVisibility,
    )> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::HypercubeFragmentPartial {
                microkernel,
                cube_count,
                visibility,
            })) => Some((*microkernel, *cube_count, *visibility)),
            _ => None,
        }
    }

    /// Returns the resolved hypercube stream fragment attention node at `index`, if present.
    pub fn hypercube_stream_fragment_attention_at(
        &self,
        index: usize,
    ) -> Option<(
        HypercubeStagedAttentionMicrokernel,
        usize,
        AttentionVisibility,
    )> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::HypercubeStreamFragment {
                microkernel,
                split_count,
                visibility,
            })) => Some((*microkernel, *split_count, *visibility)),
            _ => None,
        }
    }

    /// Returns the resolved plane split-keys merge node at `index`, if present.
    pub fn plane_split_keys_merge_at(
        &self,
        index: usize,
    ) -> Option<PlaneSplitKeysMergeMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::Attention(AttentionMicrokernel::PlaneSplitKeysMerge(merge))) => {
                Some(*merge)
            }
            _ => None,
        }
    }

    /// Returns the resolved attention backward node at `index`, if present.
    pub fn attention_backward_at(&self, index: usize) -> Option<AttentionBackwardMicrokernel> {
        match self.composition.nodes.get(index) {
            Some(MicrokernelNode::AttentionBackward(node)) => Some(*node),
            _ => None,
        }
    }
}

impl CompositionBlueprint {
    fn single_contract(
        scope: Scope,
        partitioning: Partitioning,
        contract: ContractMicrokernel,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self::single_node(
            scope,
            partitioning,
            MicrokernelNode::Contract(contract),
            storage,
            tile_slot_count,
            reduction_unroll_count,
        )
    }

    fn single_node(
        scope: Scope,
        partitioning: Partitioning,
        node: MicrokernelNode,
        storage: StageStorage,
        tile_slot_count: u16,
        reduction_unroll_count: u8,
    ) -> Self {
        Self {
            partitioning,
            composition: MicrokernelComposition {
                scope,
                nodes: vec![node],
                tile_slot_count,
                max_unroll_count: u16::from(reduction_unroll_count),
            },
            storage,
            reduction_unroll_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CompositionBlueprint;
    use crate::compile::{MapMicrokernel, MicrokernelComposition, MicrokernelNode};
    use cubecl::tile::{Dimension, Levels, Partitioning, Space, StageStorage};
    use cubek_std::scope::Scope;

    #[test]
    fn blueprint_ignores_dynamic_extent_differences() {
        const M: Dimension = Dimension(0);
        let levels = Levels::leaf(&[(M, 1)]).cubes(&[M]).build();
        let p1 = Partitioning::new(Space::new(&[(M, 16)]).with_dynamic(&[M]), levels.clone());
        let p2 = Partitioning::new(Space::new(&[(M, 64)]).with_dynamic(&[M]), levels);
        let comp = MicrokernelComposition {
            scope: Scope::Unit,
            nodes: vec![
                MicrokernelNode::Load,
                MicrokernelNode::Map(MapMicrokernel::Unbound),
                MicrokernelNode::Store,
            ],
            tile_slot_count: 1,
            max_unroll_count: 4,
        };
        let b1 = CompositionBlueprint {
            partitioning: p1,
            composition: comp.clone(),
            storage: StageStorage::STRIDED,
            reduction_unroll_count: 2,
        };
        let b2 = CompositionBlueprint {
            partitioning: p2,
            composition: comp,
            storage: StageStorage::STRIDED,
            reduction_unroll_count: 2,
        };
        assert_eq!(b1, b2);
    }
}
