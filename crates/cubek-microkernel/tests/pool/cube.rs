//! The cube max pool microkernel alone: each block of a cube's walk, its units each a run of
//! channels of one output position.

use crate::launch::WindowDimension;
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::pool::{F16, F32, Pool, PoolCase};

/// A cube max pools every window as the host does: windows that tile the input, that overlap
/// and are padded, and whose taps are spread apart, square and not, a unit one channel a step and
/// four, over one block of the plane and over three, four channels in lines of one and of four.
#[test]
fn a_cube_max_pools_every_window_like_the_host() {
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
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| {
            windows.into_iter().flat_map(move |windows| {
                [(1, 1, 1), (4, 3, 1), (4, 3, 4)].map(|(channel_block, walks, widest)| PoolCase {
                    element,
                    windows,
                    input: [9, 7],
                    channel_block,
                    walks,
                    widest,
                    lowest: -15.0,
                    nan_tap: None,
                })
            })
        })
        .collect();
    Pool { hw }.check(cases);
}

/// A padded tap never wins a window: every tap of the input is negative, so a padded one read as
/// zero would, at the edges of windows that overlap padding on one side and on both. A window
/// padded through holds `-inf`.
#[test]
fn a_padded_tap_never_wins_a_window() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let windows = [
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
        [
            WindowDimension {
                taps: 1,
                stride: 1,
                dilation: 1,
                padding: 1,
            },
            WindowDimension {
                taps: 2,
                stride: 1,
                dilation: 1,
                padding: 1,
            },
        ],
    ];
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| {
            windows.into_iter().flat_map(move |windows| {
                [(1, 1, 1), (4, 3, 4)].map(|(channel_block, walks, widest)| PoolCase {
                    element,
                    windows,
                    input: [9, 7],
                    channel_block,
                    walks,
                    widest,
                    lowest: -32.0,
                    nan_tap: None,
                })
            })
        })
        .collect();
    Pool { hw }.check(cases);
}

/// A NaN tap wins every window it is in: on the input's corner, which padded windows overlap, the
/// rest of each window negative.
#[test]
fn a_nan_tap_wins_every_window_it_is_in() {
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
            [(1, 1, 1), (4, 3, 4)].map(|(channel_block, walks, widest)| PoolCase {
                element,
                windows,
                input: [9, 7],
                channel_block,
                walks,
                widest,
                lowest: -32.0,
                nan_tap: Some(0),
            })
        })
        .collect();
    Pool { hw }.check(cases);
}
