//! What a caller can ask random for ([`RandomStrategy`], [`RandomKernel`]).

use crate::kernels::RandomTensor;
use cubecl::tile::launch::Decline;
use cubek_compose::settings::{PlaneCompositionSettings, ScopeSettings, UnitCompositionSettings};
use cubek_std::Hardware;

const DEFAULT_PLANE_COUNTS: [usize; 3] = [8, 4, 16];

/// How a draw picks its kernel: the scope the selector reads off the device, or one kernel named
/// outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RandomStrategy {
    /// Plane-scope coalesced draws where cubes spread over the device's workers, unit-scope
    /// independent runs where a core sweeps the units, each at its default.
    #[default]
    Selected,
    /// Run exactly this kernel, for measuring it or holding it to the other.
    Specific(RandomKernel),
}

/// The random kernels, each selecting a `cubek-compose` scope and settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RandomKernel {
    /// Plane-scope coalesced pseudorandom generator.
    Plane(PlaneCompositionSettings),
    /// Unit-scope independent-run pseudorandom generator.
    Unit(UnitCompositionSettings),
}

impl RandomKernel {
    /// Default plane-scope generator settings for `hw`.
    pub fn default_plane_settings(hw: &Hardware) -> PlaneCompositionSettings {
        let fit = hw.full_cube_planes().max(1);
        let planes = DEFAULT_PLANE_COUNTS
            .into_iter()
            .find(|&planes| planes <= fit)
            .unwrap_or(fit);
        PlaneCompositionSettings {
            planes_per_cube_count: planes as u32,
            ..PlaneCompositionSettings::DEFAULT
        }
    }

    /// Default unit-scope generator settings for `hw`.
    pub fn default_unit_settings(hw: &Hardware) -> UnitCompositionSettings {
        let units = UnitCompositionSettings::clamped_dispatch_plane(hw)
            .saturating_mul(hw.full_cube_planes().max(1) as u32)
            .min(hw.properties.hardware.max_units_per_cube.max(1))
            .max(1);
        UnitCompositionSettings {
            units_per_cube_count: units,
            ..UnitCompositionSettings::DEFAULT
        }
    }

    /// Default plane-scope kernel for `hw`.
    pub fn default_plane(hw: &Hardware) -> Self {
        Self::Plane(Self::default_plane_settings(hw))
    }

    /// Default unit-scope kernel for `hw`.
    pub fn default_unit(hw: &Hardware) -> Self {
        Self::Unit(Self::default_unit_settings(hw))
    }

    /// `tensor` filled by this kernel on `hw` with draws at `params` off `seeds`.
    ///
    /// # Errors
    ///
    /// Why composition preparation or binding cannot run the problem here.
    pub fn launch(
        &self,
        hw: &Hardware,
        tensor: &RandomTensor,
        params: [f32; 2],
        seeds: [u32; 4],
    ) -> Result<(), Decline> {
        let settings = match *self {
            Self::Plane(settings) => ScopeSettings::Plane(settings),
            Self::Unit(settings) => ScopeSettings::Unit(settings),
        };
        tensor.launch(hw, &settings, params, seeds)
    }
}
