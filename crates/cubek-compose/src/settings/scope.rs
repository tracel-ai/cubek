//! Scope-tagged settings union ([`ScopeSettings`]).

use super::{
    CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
    UnitCompositionSettings,
};

/// Settings selecting one of the four composition execution scopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopeSettings {
    /// Unit-scope settings.
    Unit(UnitCompositionSettings),
    /// Plane-scope settings.
    Plane(PlaneCompositionSettings),
    /// Cube-scope settings.
    Cube(CubeCompositionSettings),
    /// Hypercube-scope settings.
    Hypercube(HypercubeCompositionSettings),
}

#[cfg(test)]
mod tests {
    use super::ScopeSettings;
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
        UnitCompositionSettings,
    };
    use cubecl::tile::space::CubeOrder;
    use cubecl::tile::stage::Pipelining;
    use cubek_std::microkernel::StageLayout;

    #[test]
    fn scope_settings_wrap_each_scope_struct() {
        let cube = CubeCompositionSettings {
            stage_layout: StageLayout::Strided,
            pipelining: Pipelining::SINGLE,
            planes_per_cube_count: 4,
            reduction_unroll_count: 2,
            ..CubeCompositionSettings::DEFAULT
        };
        let variants = [
            ScopeSettings::Unit(UnitCompositionSettings {
                units_per_cube_count: 128,
                reduction_unroll_count: 1,
            }),
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count: 4,
                reduction_unroll_count: 2,
            }),
            ScopeSettings::Cube(cube),
            ScopeSettings::Hypercube(HypercubeCompositionSettings {
                split_count: 4,
                cube_order: CubeOrder::RowMajor,
                cube,
                ..HypercubeCompositionSettings::DEFAULT
            }),
        ];
        assert_eq!(variants.len(), 4);
        assert_ne!(variants[0], variants[1]);
        assert_ne!(variants[2], variants[3]);
    }
}
