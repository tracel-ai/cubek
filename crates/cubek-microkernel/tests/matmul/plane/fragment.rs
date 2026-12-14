//! The plane fragment microkernel alone: one plane walks its tile through its own stages.

use crate::launch::Lines;
use crate::launch::matmul::{MatmulElements, MatmulLaunch, PlaneFragmentLaunch};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::FRAGMENTS_AHEAD;
use cubek_test_utils::{HostData, ScopeChecker, Written};

use crate::matmul::{HostMatmul, Matmul, MatmulCase, MatmulSettings};

impl MatmulSettings for PlaneFragmentMatmulMicrokernelSettings {
    type Microkernel = PlaneFragmentMatmulMicrokernel;
    type Launch = PlaneFragmentLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<PlaneFragmentLaunch, Decline> {
        PlaneFragmentLaunch::new(hw, elements, self, lines, steps, Pipelining::SINGLE)
    }
}

/// Every plane fragment microkernel the test device runs, at each of its settings, over one and
/// three stages of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn plane_fragment_matmul_matches_the_cpu() {
    let matmul = Matmul::<PlaneFragmentMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}

/// The plane fragment microkernel with its fragments loaded ahead of each instruction: each case
/// of [`Matmul`] at one schedule of [`FRAGMENTS_AHEAD`].
struct AheadMatmul {
    matmul: Matmul<PlaneFragmentMatmulMicrokernelSettings>,
}

impl AheadMatmul {
    /// The launch `case` picks, its stages walked one at a time, its fragments loaded as
    /// `fragments` says.
    fn launch_of(
        &self,
        case: &(
            MatmulCase<PlaneFragmentMatmulMicrokernelSettings>,
            FragmentLoads,
        ),
    ) -> Result<PlaneFragmentLaunch, Decline> {
        let (case, fragments) = case;
        PlaneFragmentLaunch::new(
            &self.matmul.hw,
            case.elements,
            &case.settings,
            case.lines,
            case.steps,
            Pipelining::SINGLE.with_fragments(*fragments),
        )
    }
}

impl ScopeChecker for AheadMatmul {
    type Case = (
        MatmulCase<PlaneFragmentMatmulMicrokernelSettings>,
        FragmentLoads,
    );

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

/// [`plane_fragment_matmul_matches_the_cpu`]'s every case with its fragments loaded none and one
/// step ahead of each instruction: three stages of `K` take more than one instruction, so a step
/// loads while another contracts.
#[test]
fn plane_fragment_matmul_with_fragments_ahead_matches_the_cpu() {
    let ahead = AheadMatmul {
        matmul: Matmul::new(Hardware::from_client(&cubecl::test_device().client())),
    };
    let cases = ahead
        .matmul
        .every_setting()
        .into_iter()
        .flat_map(|case| FRAGMENTS_AHEAD.map(|fragments| (case, fragments)))
        .collect::<Vec<_>>();
    ahead.check(cases);
}
