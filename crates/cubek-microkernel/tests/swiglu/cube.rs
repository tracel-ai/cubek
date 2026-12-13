//! The cube SwiGLU microkernel alone: each cube's group of units shares one row's run.

use crate::launch::{Lines, RowBatch};
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::swiglu::{F16, F32, Swiglu, SwigluCase};

/// A cube gates every row as the host does, at each of its settings, for `f16` and `f32` rows:
/// bound a value a line, as wide as it admits, and planned that wide but bound a value a line,
/// which its Guarantee of every narrower width promises.
#[test]
fn a_cube_gates_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let [one, widest] = Lines::EVERY.map(|lines| (lines, lines));
    let widths = [one, widest, (Lines::Widest, Lines::One)];
    let cases: Vec<_> = CubeSwigluMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|settings| {
            [F16, F32].into_iter().flat_map(move |element| {
                widths.into_iter().flat_map(move |(planned, bound)| {
                    RowBatch::SHAPES.map(|batch| SwigluCase {
                        element,
                        batch,
                        settings,
                        planned,
                        bound,
                    })
                })
            })
        })
        .collect();
    Swiglu { hw }.check(cases);
}
