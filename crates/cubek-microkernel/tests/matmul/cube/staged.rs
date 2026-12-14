//! The cube staged microkernel alone: a cube's units fill its stages, its planes contract them.

use crate::launch::Lines;
use crate::launch::matmul::{CubeStagedLaunch, MatmulElements, MatmulLaunch};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, ScopeChecker, Written};

use crate::matmul::{F16, F32, HostMatmul, Matmul, MatmulCase, MatmulSettings};

impl MatmulSettings for CubeStagedMatmulMicrokernelSettings {
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Launch = CubeStagedLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedLaunch, Decline> {
        CubeStagedLaunch::new(hw, elements, self, lines, steps)
    }
}

/// Every cube staged microkernel the test device runs, at each of its settings, over one and three
/// of its stages of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn cube_staged_matmul_matches_the_cpu() {
    let matmul = Matmul::<CubeStagedMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}

/// The cube staged microkernel at each place among the candidates a case's settings list that
/// stage their inputs as they lie ([`CubeStagedLaunch::nth`]), not only the first.
struct EveryCandidate {
    hw: Hardware,
}

impl EveryCandidate {
    /// The launch of `case`'s candidate in its place.
    fn launch_of(
        &self,
        case: &(MatmulCase<CubeStagedMatmulMicrokernelSettings>, usize),
    ) -> Result<CubeStagedLaunch, Decline> {
        let (case, nth) = case;
        CubeStagedLaunch::nth(
            &self.hw,
            case.elements,
            &case.settings,
            case.lines,
            case.steps,
            *nth,
        )
    }
}

impl ScopeChecker for EveryCandidate {
    type Case = (MatmulCase<CubeStagedMatmulMicrokernelSettings>, usize);

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        HostMatmul::written_by(&self.launch_of(case)?, client, -1e4)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .launch_of(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        vec![HostMatmul::new(launch.shape()).out()]
    }

    /// Whole numbers whose products and sums every element here holds exactly.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        1e-2
    }
}

/// Every cube staged candidate the test device lists at the default settings past the first, which
/// [`cube_staged_matmul_matches_the_cpu`] runs, each in its place, over three stages of `K` for
/// `f16` inputs summed in `f32`, its operands as wide as a routine binds them. A place past those
/// staging their inputs as they lie is passed over; one skip is reported where the device lists
/// no second.
#[test]
fn every_cube_staged_candidate_matches_the_cpu() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let elements = MatmulElements {
        input: F16,
        sum: F32,
        out: F32,
    };
    let settings = CubeStagedMatmulMicrokernelSettings::DEFAULT;
    let listed =
        CubeStagedMatmulMicrokernel::candidates(&hw, &elements.work_item(), &settings).count();
    let cases = (1..listed.max(2))
        .map(|nth| {
            let case = MatmulCase {
                elements,
                settings,
                lines: Lines::Widest,
                steps: 3,
            };
            (case, nth)
        })
        .collect::<Vec<_>>();
    EveryCandidate { hw }.check_some(cases);
}
