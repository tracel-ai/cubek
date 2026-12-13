//! The cube shuffle microkernel alone: a cube's planes take `K` in turns and meet in one accumulator.

use crate::launch::Lines;
use crate::launch::matmul::{CubeShuffleLaunch, MatmulElements, MatmulLaunch, WholeRows};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::{HostData, ScopeChecker, Written};

use crate::matmul::{HostMatmul, Matmul, MatmulCase, MatmulSettings};

/// The rows the product holds whole.
const ROWS: WholeRows = WholeRows(4);

impl MatmulSettings for CubeShuffleMatmulMicrokernelSettings {
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Launch = CubeShuffleLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeShuffleLaunch, Decline> {
        CubeShuffleLaunch::new(hw, elements, self, ROWS, lines, steps)
    }
}

/// Every cube shuffle microkernel the test device runs, at each of its settings, over one and three
/// of its steps of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn cube_shuffle_matmul_matches_the_cpu() {
    let matmul = Matmul::<CubeShuffleMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}

/// The cube shuffle microkernel over other counts of rows than [`ROWS`]: each case of [`Matmul`]
/// at one count.
struct OtherRows {
    matmul: Matmul<CubeShuffleMatmulMicrokernelSettings>,
}

impl OtherRows {
    /// The launch `case` picks over its rows.
    fn launch_of(
        &self,
        case: &(MatmulCase<CubeShuffleMatmulMicrokernelSettings>, WholeRows),
    ) -> Result<CubeShuffleLaunch, Decline> {
        let (case, rows) = case;
        CubeShuffleLaunch::new(
            &self.matmul.hw,
            case.elements,
            &case.settings,
            *rows,
            case.lines,
            case.steps,
        )
    }
}

impl ScopeChecker for OtherRows {
    type Case = (MatmulCase<CubeShuffleMatmulMicrokernelSettings>, WholeRows);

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

/// [`cube_shuffle_matmul_matches_the_cpu`]'s every case over one row, a decode step's, and over
/// eight.
#[test]
fn cube_shuffle_matmul_over_other_rows_matches_the_cpu() {
    let other = OtherRows {
        matmul: Matmul::new(Hardware::from_client(&cubecl::test_device().client())),
    };
    let cases = other
        .matmul
        .every_setting()
        .into_iter()
        .flat_map(|case| [WholeRows(1), WholeRows(8)].map(|rows| (case, rows)))
        .collect::<Vec<_>>();
    other.check(cases);
}
