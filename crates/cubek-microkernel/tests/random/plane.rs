//! The plane random microkernel alone: every lane of one plane draws one line of each row of
//! every step of the plane's run.

use cubek_microkernel::random::plane::PlaneRandomMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::random::{BF16, F16, F32, HostDistribution, Random, RandomCase, RandomScope};

/// A plane draws every distribution value for value as the host replays it, at each of its
/// settings, over three steps, which it writes out one after another, and nine, which it loops
/// over, one and four values a line, in `f32` and `f16`.
#[test]
fn a_plane_draws_every_distribution_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = PlaneRandomMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|settings| {
            [3, 9].into_iter().flat_map(move |steps| {
                let scope = RandomScope::Plane { settings, steps };
                RandomCase::every_distribution(scope, &[1, 4], &[F32, F16])
            })
        })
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
            cut_lines: 3,
            ..case
        })
        .collect();
    Random { hw }.check(cases);
}

/// A uniform draw never writes its upper bound, where the element rounds half the interval up to
/// it: a step of one at 1024 in `f16`, at 128 in `bf16` and at 2^23 in `f32`.
#[test]
fn a_plane_never_writes_a_uniform_upper_bound() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneRandomMicrokernel::settings(&hw)[0];
    let cases = [
        (F16, 1024.0, 1025.0),
        (BF16, 128.0, 129.0),
        (F32, 8_388_608.0, 8_388_609.0),
    ]
    .map(|(element, lower, upper)| RandomCase {
        distribution: HostDistribution::Uniform { lower, upper },
        scope: RandomScope::Plane { settings, steps: 3 },
        width: 4,
        element,
        cut_lines: 0,
        spare_lines: 0,
    });
    Random { hw }.check(cases);
}
