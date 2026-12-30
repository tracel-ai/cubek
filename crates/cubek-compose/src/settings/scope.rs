//! Scope-tagged settings union ([`ScopeSettings`]).

use super::{
    CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
    UnitCompositionSettings,
};

/// Settings selecting one of the four composition execution scopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "ScopeSettings is Copy for zero-allocation cache lookups and is passed by reference"
)]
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

    #[test]
    fn scope_settings_wrap_each_scope_struct() {
        let cube = CubeCompositionSettings {
            planes_per_cube_count: 4,
            ..CubeCompositionSettings::DEFAULT
        };
        let variants = [
            ScopeSettings::Unit(UnitCompositionSettings {
                units_per_cube_count: 128,
                ..UnitCompositionSettings::DEFAULT
            }),
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count: 4,
                ..PlaneCompositionSettings::DEFAULT
            }),
            ScopeSettings::Cube(cube),
            ScopeSettings::Hypercube(HypercubeCompositionSettings {
                planes_per_cube_count: 4,
                unit_line_count: 8,
                ..HypercubeCompositionSettings::DEFAULT
            }),
        ];
        assert_eq!(variants.len(), 4);
        assert_ne!(variants[0], variants[1]);
        assert_ne!(variants[2], variants[3]);
    }
}
