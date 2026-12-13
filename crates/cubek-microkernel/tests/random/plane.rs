//! The plane random microkernel alone: every lane of one plane draws one line of each row of
//! every step of the plane's run.

use cubek_microkernel::random::plane::PlaneRandomMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::random::{F16, F32, Random, RandomCase, RandomScope};

/// A plane draws every distribution value for value as the host replays it, at each of its
/// settings, over three steps, which it writes out one after another, and nine, which it loops
/// over, one and four values a line, in `f32` and `f16`. Last, at its first settings over three
/// steps, it never writes a uniform draw's upper bound.
#[test]
fn a_plane_draws_every_distribution_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneRandomMicrokernel::settings(&hw);
    let cases: Vec<_> = settings
        .iter()
        .flat_map(|&settings| {
            [3, 9].into_iter().flat_map(move |steps| {
                let scope = RandomScope::Plane { settings, steps };
                RandomCase::every_distribution(scope, &[1, 4], &[F32, F16])
            })
        })
        .chain(RandomCase::upper_bounds(RandomScope::Plane {
            settings: settings[0],
            steps: 3,
        }))
        .collect();
    Random { hw }.check(cases);
}

/// A run the output's end cuts short, partway through a row of its last step, writes every line
/// of the output, as the host replays it.
#[test]
fn a_plane_run_cut_short_writes_up_to_the_outputs_end() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneRandomMicrokernel::settings(&hw)[0];
    let scope = RandomScope::Plane { settings, steps: 3 };
    let cases: Vec<_> = RandomCase::every_distribution(scope, &[4], &[F32])
        .into_iter()
        .map(|case| RandomCase {
            cut_line_count: 3,
            ..case
        })
        .collect();
    Random { hw }.check(cases);
}
