//! Component tests for [`CubeWindowReduceMicrokernel`] across `Max`, `Min`, and `Sum`.

use crate::launch::WindowDimension;
use crate::window_reduce::{F16, F32, WindowReduceCase, WindowReduceChecker};
use cubecl::tile::Monoid;
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

#[test]
fn a_cube_window_reduces_max_min_and_sum_like_the_host() {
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
    let cases: Vec<_> = [Monoid::Max, Monoid::Min, Monoid::Sum]
        .into_iter()
        .flat_map(|monoid| {
            [F16, F32].into_iter().flat_map(move |element| {
                windows.into_iter().flat_map(move |windows| {
                    [(1, 1, 1), (4, 3, 4)].map(move |(channel_block, walks, widest)| {
                        WindowReduceCase {
                            monoid,
                            element,
                            windows,
                            input: [9, 7],
                            channel_block,
                            walks,
                            widest,
                            nan_tap: None,
                        }
                    })
                })
            })
        })
        .collect();
    WindowReduceChecker { hw }.check(cases);
}

#[test]
fn a_nan_tap_wins_every_max_window_it_is_in() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let windows = [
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
    ];
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| {
            [(1, 1, 1), (4, 3, 4)].map(move |(channel_block, walks, widest)| WindowReduceCase {
                monoid: Monoid::Max,
                element,
                windows,
                input: [9, 7],
                channel_block,
                walks,
                widest,
                nan_tap: Some(0),
            })
        })
        .collect();
    WindowReduceChecker { hw }.check(cases);
}
