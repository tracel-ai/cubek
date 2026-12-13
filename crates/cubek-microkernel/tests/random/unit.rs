//! The unit random microkernel alone: each unit draws its run line after line.

use cubek_microkernel::random::unit::UnitRandomMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::random::{BF16, F16, F32, HostDistribution, Random, RandomCase, RandomScope};

/// A unit draws every distribution value for value as the host replays it, at each of its
/// settings, over an odd run whose last normal draw has one line past it, one and four values a
/// line, in `f32` and `f16`.
#[test]
fn a_unit_draws_every_distribution_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = UnitRandomMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|settings| {
            let scope = RandomScope::Unit {
                settings,
                lines: 63,
                units: 1,
            };
            RandomCase::every_distribution(scope, &[1, 4], &[F32, F16])
        })
        .collect();
    Random { hw }.check(cases);
}

/// A run the output's end cuts short writes every line of the output, as the host replays it.
#[test]
fn a_unit_run_cut_short_writes_up_to_the_outputs_end() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = UnitRandomMicrokernel::settings(&hw)[0];
    let scope = RandomScope::Unit {
        settings,
        lines: 63,
        units: 1,
    };
    let cases: Vec<_> = RandomCase::every_distribution(scope, &[4], &[F32])
        .into_iter()
        .map(|case| RandomCase {
            cut_lines: 6,
            ..case
        })
        .collect();
    Random { hw }.check(cases);
}

/// A uniform draw never writes its upper bound, where the element rounds half the interval up to
/// it: a step of one at 1024 in `f16`, at 128 in `bf16` and at 2^23 in `f32`.
#[test]
fn a_unit_never_writes_a_uniform_upper_bound() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = UnitRandomMicrokernel::settings(&hw)[0];
    let cases = [
        (F16, 1024.0, 1025.0),
        (BF16, 128.0, 129.0),
        (F32, 8_388_608.0, 8_388_609.0),
    ]
    .map(|(element, lower, upper)| RandomCase {
        distribution: HostDistribution::Uniform { lower, upper },
        scope: RandomScope::Unit {
            settings,
            lines: 63,
            units: 1,
        },
        width: 4,
        element,
        cut_lines: 0,
        spare_lines: 0,
    });
    Random { hw }.check(cases);
}

/// Two cubes of odd runs side by side, bound unchecked as an output they fill exactly is, in a
/// buffer one line longer: each unit's last normal draw writes its one line inside its run,
/// leaving the next unit's first line, and past the last unit the buffer's spare line, alone.
#[test]
fn odd_unit_runs_bound_unchecked_write_only_their_own_lines() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = UnitRandomMicrokernel::settings(&hw)[0];
    let scope = RandomScope::Unit {
        settings,
        lines: 63,
        units: 2 * hw.dispatch_plane_size() as usize,
    };
    let cases: Vec<_> = RandomCase::every_distribution(scope, &[1], &[F32])
        .into_iter()
        .map(|case| RandomCase {
            spare_lines: 1,
            ..case
        })
        .collect();
    Random { hw }.check(cases);
}
