use super::microkernel::unit_random_microkernel;
use super::settings::UnitRandomMicrokernelSettings;
use crate::random::{Distribution, Seeds, TranscendentalForm};
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Registers one component of a draw holds at least: its four generators and the line it writes.
const DRAW_REGISTER_COUNT: u32 = 5;

/// One unit's run of the output, drawn from its own generator line after line.
///
/// Every device runs it: it asks nothing of the plane.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRandomMicrokernel {
    #[cube(comptime)]
    form: TranscendentalForm,
}

#[cube]
impl UnitRandomMicrokernel {
    /// Every line of `out` a draw of `D` at `args`, in `E`, off this unit's generator: the lines
    /// in order, `D::LINES_PER_DRAW` a draw.
    ///
    /// # Assumptions
    ///
    /// - `out` is this unit's own tile of the output, its window of the run, which no other unit
    ///   writes, and this unit calls it once a launch.
    /// - `E` is the element `out` is bound in.
    ///
    /// # Guarantees
    ///
    /// - Component `c` of line `i` of `out` is component `c` of line `i % D::LINES_PER_DRAW` of
    ///   draw `i / D::LINES_PER_DRAW` off the generator of stream `ABSOLUTE_POS · N + c`, `N` the
    ///   width `out` is bound at.
    /// - It writes every line of `out`, and none past it; it issues no barrier.
    pub fn random<D: Distribution, E: Numeric>(&self, out: &mut Tile, args: &D, seeds: &Seeds) {
        let size!(N) = out.vector_size();
        unit_random_microkernel::<D, E, N>(out, args, seeds, comptime!(self.form))
    }
}

impl Microkernel for UnitRandomMicrokernel {
    type WorkItem = ();
    type Settings = UnitRandomMicrokernelSettings;
    type Operand = ();
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit random draw runs on every device";

    /// Both transcendental forms, the one the device is expected to run faster first.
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

    /// It reads nothing, and writes whole lines of its run, masked past the output: any width.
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

/// The settings at each transcendental form, `hw`'s preferred first.
fn listed_settings(hw: &Hardware) -> Vec<UnitRandomMicrokernelSettings> {
    TranscendentalForm::by_preference(hw)
        .map(|form| UnitRandomMicrokernelSettings { form })
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn it_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let settings = UnitRandomMicrokernel::settings(&hw)[0];
        assert!(UnitRandomMicrokernel::best(&hw, &(), &settings).is_ok());
    }

    /// A CPU runtime's first setting evaluates its transcendentals as polynomials, and the other
    /// as instructions.
    #[test]
    fn a_cpu_runtime_tries_polynomials_first() {
        let forms: Vec<_> = UnitRandomMicrokernel::settings(&devices::cpu_12())
            .iter()
            .map(|settings| settings.form)
            .collect();
        assert_eq!(
            forms,
            [
                TranscendentalForm::Polynomial,
                TranscendentalForm::Instructions
            ]
        );
    }

    #[test]
    fn its_settings_name_their_form() {
        let settings = UnitRandomMicrokernelSettings {
            form: TranscendentalForm::Polynomial,
        };
        assert_eq!(settings.to_string(), "transcendentals=polynomial");
    }
}
