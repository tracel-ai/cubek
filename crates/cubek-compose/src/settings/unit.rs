//! Unit-scope composition settings ([`UnitCompositionSettings`]).

use core::num::NonZeroUsize;

use cubek_microkernel::map::TranscendentalForm;
use cubek_std::Hardware;

/// Tunable knobs for a unit-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct UnitCompositionSettings {
    /// Number of units spawned per cube.
    pub units_per_cube_count: u32,
    /// Target pseudorandom draws per unit in a unit-scope generator launch; uses the default when
    /// `None`.
    pub draws_per_unit_count: Option<NonZeroUsize>,
    /// Transcendental evaluation form for Box-Muller draws; uses hardware preference when `None`.
    pub transcendental_form: Option<TranscendentalForm>,
}

impl UnitCompositionSettings {
    /// Baseline unit-scope configuration with 128 units per cube.
    pub const DEFAULT: Self = Self {
        units_per_cube_count: 128,
        draws_per_unit_count: None,
        transcendental_form: None,
    };

    /// Returns the dispatch plane width on `hw` clamped to cube unit and x-dimension limits (at
    /// least 1).
    pub fn clamped_dispatch_plane(hw: &Hardware) -> u32 {
        let limits = &hw.properties.hardware;
        hw.dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1)
    }
}

impl Default for UnitCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
