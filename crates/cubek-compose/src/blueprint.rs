//! Compile-time composition blueprint ([`CompositionBlueprint`]) holding only undeducible
//! launch decisions.

use cubecl::tile::{Partitioning, StageStorage};
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_std::scope::Scope;

use crate::compile::{ContractMicrokernel, MicrokernelComposition, MicrokernelNode};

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
        Self {
            partitioning,
            composition: MicrokernelComposition {
                scope,
                nodes: vec![MicrokernelNode::Contract(contract)],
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
    use crate::compile::{MicrokernelComposition, MicrokernelNode};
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
                MicrokernelNode::Map,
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
