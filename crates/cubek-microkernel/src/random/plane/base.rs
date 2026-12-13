use super::microkernel::plane_random_microkernel;
use super::settings::PlaneRandomMicrokernelSettings;
use crate::random::{Distribution, Seeds, TranscendentalForm};
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Registers one component of a draw holds at least: its four generators and the line it writes.
const DRAW_REGISTER_COUNT: u32 = 5;

/// Values a lane writes by default: enough draws to hide the generator's latency.
const DEFAULT_VALUES_PER_LANE: usize = 128;

/// One plane's run of the output, each lane drawing from its own generator, at every draw the
/// plane writing one line a lane side by side: what a GPU's memory coalesces.
///
/// Every device runs it: its lanes share nothing, so a plane of one unit is a plane.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRandomMicrokernel {
    #[cube(comptime)]
    form: TranscendentalForm,
}

#[cube]
impl PlaneRandomMicrokernel {
    /// `run`, this plane's tile of the output at `plane`, filled with draws of `D` at `args`, in
    /// `E`, one draw a step of `plane`'s walk off each lane's generator.
    ///
    /// # Assumptions
    ///
    /// - `plane` is this plane's region, which no other plane writes, and this plane calls it once
    ///   a launch.
    /// - Each step of `plane`'s walk is `D::LINES_PER_DRAW` rows walked in turn, each row a line a
    ///   lane, dealt to the plane's units: one line a unit, its leaf one line of `run`.
    /// - `E` is the element `run` is bound in.
    ///
    /// # Guarantees
    ///
    /// - Component `c` of the line a lane holds in row `r` of step `s` is component `c` of line
    ///   `r` of draw `s` off the generator of stream `ABSOLUTE_POS · N + c`, `N` the width `run` is
    ///   bound at.
    /// - Each lane writes its own lines and no other, none past the output; it issues no barrier.
    pub fn random<D: Distribution, E: Numeric>(
        &self,
        plane: &Region,
        run: &Tile,
        args: &D,
        seeds: &Seeds,
    ) {
        let size!(N) = run.vector_size();
        plane_random_microkernel::<D, E, N>(plane, run, args, seeds, comptime!(self.form))
    }
}

impl Microkernel for PlaneRandomMicrokernel {
    type WorkItem = ();
    type Settings = PlaneRandomMicrokernelSettings;
    type Operand = ();
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane random draw runs on every device";

    /// 128 values a lane, at both transcendental forms, the one the device is expected to run
    /// faster first.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        listed_settings(hw)
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self {
            form: settings.form,
        })
    }

    /// It reads nothing, and writes whole lines, masked past the output: any width.
    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<()>) {}

    /// It holds its four generators and the line it writes: a lower bound, one component's worth,
    /// whatever width the output binds at.
    fn estimate(&self, _item: &(), _: &(), _planes: CubePlanes, estimate: &mut KernelEstimate) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: DRAW_REGISTER_COUNT,
        });
    }
}

/// The default values a lane at each transcendental form, `hw`'s preferred first.
fn listed_settings(hw: &Hardware) -> Vec<PlaneRandomMicrokernelSettings> {
    TranscendentalForm::by_preference(hw)
        .map(|form| PlaneRandomMicrokernelSettings {
            values_per_lane: DEFAULT_VALUES_PER_LANE,
            form,
        })
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn it_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let settings = PlaneRandomMicrokernel::settings(&hw)[0];
        assert!(PlaneRandomMicrokernel::best(&hw, &(), &settings).is_ok());
    }

    /// A GPU's first setting evaluates its transcendentals as instructions, and the other as
    /// polynomials.
    #[test]
    fn a_gpu_tries_its_instructions_first() {
        let forms: Vec<_> = PlaneRandomMicrokernel::settings(&devices::m2_pro())
            .iter()
            .map(|settings| settings.form)
            .collect();
        assert_eq!(
            forms,
            [
                TranscendentalForm::Instructions,
                TranscendentalForm::Polynomial
            ]
        );
    }

    #[test]
    fn its_settings_name_their_values_and_form() {
        let settings = PlaneRandomMicrokernelSettings {
            values_per_lane: DEFAULT_VALUES_PER_LANE,
            form: TranscendentalForm::Instructions,
        };
        assert_eq!(
            settings.to_string(),
            "values-per-lane=128 transcendentals=instructions"
        );
    }
}
