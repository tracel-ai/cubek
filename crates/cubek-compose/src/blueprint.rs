//! Compile-time composition blueprint ([`CompositionBlueprint`]) holding only undeducible
//! launch decisions.

use cubecl::tile::{Partitioning, StageStorage};

use crate::compile::MicrokernelComposition;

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
