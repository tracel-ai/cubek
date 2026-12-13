//! The cube interpolate microkernel alone: each block of a cube's walk, its units each a run of
//! channels of one output position, contracting the window's taps against their weights.

use crate::launch::WindowDimension;
use cubek_std::{Hardware, devices};
use cubek_test_utils::ScopeChecker;

use crate::interpolate::{F16, F32, Interpolate, InterpolateCase};

/// A cube sums every window's weighted taps as the host does, in the register layouts a CPU
/// runtime and a GPU pick: windows that tile the input, that overlap and are padded, and whose
/// taps are spread apart, square and not, a unit one channel a step and four, over one block of
/// the plane and over three, four channels in lines of one and of four.
#[test]
fn a_cube_sums_every_window_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let windows = [
        [
            WindowDimension {
                taps: 2,
                stride: 2,
                dilation: 1,
                padding: 0,
            },
            WindowDimension {
                taps: 2,
                stride: 2,
                dilation: 1,
                padding: 0,
            },
        ],
        [
            WindowDimension {
                taps: 3,
                stride: 2,
                dilation: 1,
                padding: 1,
            },
            WindowDimension {
                taps: 3,
                stride: 1,
                dilation: 1,
                padding: 1,
            },
        ],
        [
            WindowDimension {
                taps: 2,
                stride: 1,
                dilation: 2,
                padding: 0,
            },
            WindowDimension {
                taps: 3,
                stride: 2,
                dilation: 2,
                padding: 2,
            },
        ],
    ];
    let picks: [fn() -> Hardware; 2] = [devices::cpu_12, devices::m2_pro];
    let cases: Vec<_> = picks
        .into_iter()
        .flat_map(|picked_on| [F16, F32].map(move |element| (picked_on, element)))
        .flat_map(|(picked_on, element)| {
            windows.into_iter().flat_map(move |windows| {
                [(1, 1, 1), (4, 3, 1), (4, 3, 4)].map(|(channel_block, walks, widest)| {
                    InterpolateCase {
                        picked_on,
                        element,
                        windows,
                        input: [9, 7],
                        channel_block,
                        walks,
                        widest,
                    }
                })
            })
        })
        .collect();
    Interpolate { hw }.check(cases);
}
