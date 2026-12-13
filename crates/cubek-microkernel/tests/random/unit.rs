//! The unit random microkernel alone: one unit draws its run line after line.

use cubek_microkernel::random::unit::UnitRandomMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::random::{F32, Random, RandomCase, RandomScope};

/// A unit draws every distribution value for value as the host replays it, at each of its
/// settings, one and four values a line.
#[test]
fn a_unit_draws_every_distribution_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = UnitRandomMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|settings| {
            let scope = RandomScope::Unit {
                settings,
                lines: 64,
            };
            RandomCase::every_distribution(scope, &[1, 4], &[F32])
        })
        .collect();
    Random { hw }.check(cases);
}
