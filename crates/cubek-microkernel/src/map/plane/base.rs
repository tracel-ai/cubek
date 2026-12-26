use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::operand::PrngDistribution;

use super::microkernel::plane_generate_microkernel;
use super::{PlaneMapMicrokernelSettings, PlaneMapWorkItem};
use crate::map::{MapGenerator, TranscendentalForm, admits_uniform_element};

/// Lower bound on live registers per component (four generator states plus the written line).
const DRAW_REGISTER_COUNT: u32 = 5;

/// Feature-free plane-scope map microkernel for coalesced pseudorandom draws: each lane of the
/// plane advances its own coordinate-seeded generator and writes adjacent lines side-by-side at
/// every step.
///
/// Uses [`Hardware::dispatch_plane_size`] without requiring subgroup/plane intrinsics, so it runs
/// on WebGPU without subgroups, ranged-wave RDNA, and CPU runtimes alike.
///
/// # Assumptions
///
/// - Each step of `plane`'s walk holds [`lines_per_draw_count`](Self::lines_per_draw_count) rows,
///   each row dealt one line per lane across the plane's `x` units.
/// - `E` matches the element `run` is bound in.
///
/// # Guarantees
///
/// - Never references `ABSOLUTE_POS`; streams are seeded from `plane.origin(dim)` and `UNIT_POS_X`
///   together with the four runtime `u32` seeds.
/// - Unrolls the step loop when the compile-time step count is at most 8, and issues no barriers.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneMapMicrokernel {
    #[cube(comptime)]
    distribution: PrngDistribution,
    #[cube(comptime)]
    form: TranscendentalForm,
    #[cube(comptime)]
    dispatch_plane_size_count: u32,
}

impl PlaneMapMicrokernel {
    /// Returns the pseudorandom distribution drawn by this microkernel.
    pub const fn distribution(&self) -> PrngDistribution {
        self.distribution
    }

    /// Returns the transcendental evaluation form selected for Box-Muller draws.
    pub const fn transcendental_form(&self) -> TranscendentalForm {
        self.form
    }

    /// Returns the feature-free dispatch plane width settled from hardware.
    pub const fn dispatch_plane_size_count(&self) -> u32 {
        self.dispatch_plane_size_count
    }

    /// Returns the number of output vector lines written per draw step.
    pub const fn lines_per_draw_count(&self) -> usize {
        self.distribution.lines_per_draw_count()
    }
}

#[cube]
impl PlaneMapMicrokernel {
    /// Fills `run` over `plane`'s coalesced steps along `dim` with draws from
    /// [`distribution`](Self::distribution).
    ///
    /// # Assumptions
    ///
    /// - `E` matches the element `run` is bound in.
    #[allow(clippy::too_many_arguments)]
    pub fn map_generate<E: Numeric>(
        &self,
        plane: &Region,
        run: &Tile,
        #[comptime] dim: Dimension,
        param0: f32,
        param1: f32,
        seed0: u32,
        seed1: u32,
        seed2: u32,
        seed3: u32,
    ) {
        let generator = comptime!(MapGenerator::from_distribution(
            self.distribution,
            self.form
        ));
        let size!(N) = run.vector_size();
        plane_generate_microkernel::<E, N>(
            plane, run, dim, param0, param1, seed0, seed1, seed2, seed3, generator,
        );
    }
}

impl Microkernel for PlaneMapMicrokernel {
    type WorkItem = PlaneMapWorkItem;
    type Settings = PlaneMapMicrokernelSettings;
    type Operand = ();
    type CubeSpace = ();

    const DECLINE: &'static str = "plane map runs on every device via dispatch_plane_size";

    fn admits(item: &PlaneMapWorkItem) -> Result<(), Decline> {
        match item.distribution {
            PrngDistribution::Uniform => admits_uniform_element(item.element),
            PrngDistribution::Normal | PrngDistribution::Bernoulli => Ok(()),
        }
    }

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        TranscendentalForm::from_hardware(hw)
            .map(|form| PlaneMapMicrokernelSettings { form })
            .to_vec()
    }

    fn candidates(
        hw: &Hardware,
        item: &PlaneMapWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let dispatch_plane_size_count = hw.dispatch_plane_size().max(1);
        core::iter::once(Self {
            distribution: item.distribution,
            form: settings.form,
            dispatch_plane_size_count,
        })
    }

    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<()>) {}

    fn estimate(
        &self,
        _item: &PlaneMapWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: DRAW_REGISTER_COUNT,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    #[test]
    fn plane_map_runs_on_wgpu_rdna_range_and_featureless_devices() {
        let item = PlaneMapWorkItem {
            distribution: PrngDistribution::Uniform,
            element: ElemType::Float(FloatKind::F32),
        };
        for hw in [
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::lacking_every_feature(devices::h100()),
            devices::cpu_12(),
        ] {
            let settings = PlaneMapMicrokernel::settings(&hw);
            let mk = PlaneMapMicrokernel::best(&hw, &item, &settings[0])
                .expect("feature-free plane map runs on every device");
            assert_eq!(
                mk.dispatch_plane_size_count(),
                hw.dispatch_plane_size().max(1)
            );
        }
    }

    #[test]
    fn plane_map_declines_bool_and_e4m3_for_uniform() {
        let hw = devices::h100();
        let settings = PlaneMapMicrokernelSettings::default();
        for elem in [ElemType::Bool, ElemType::Float(FloatKind::E4M3)] {
            let item = PlaneMapWorkItem {
                distribution: PrngDistribution::Uniform,
                element: elem,
            };
            assert!(PlaneMapMicrokernel::best(&hw, &item, &settings).is_err());
        }
    }
}
