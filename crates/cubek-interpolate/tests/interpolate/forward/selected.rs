//! The strategies a build states nothing for: each routine at the settings the selector picks on
//! this device, which has to land on the reference, or a build that states nothing runs a kernel
//! nothing validates.

use cubek_interpolate::InterpolateStrategy;
use cubek_interpolate::definition::{InterpolateMode, InterpolateOptions};
use cubek_test_utils::ScopeChecker;

use crate::interpolate::forward::{Forward, ForwardCase, Resampling};

/// Both routines at the settings the selector picks.
#[test]
fn test_interpolate_kernel_selected_strategies() {
    let options = InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false);
    Forward.check(
        [InterpolateStrategy::Cube, InterpolateStrategy::CubeStaged].map(|strategy| ForwardCase {
            strategy,
            resampling: Resampling::usual(options),
        }),
    );
}

/// A staged window no device holds, which a steep downsample reaches: the staged strategy reads
/// in place instead and still lands on the reference. An autotune key buckets the extents this
/// window is sized from, so a strategy that refused here would abort on a problem the tuner cached
/// under a shape that fit. The staged routine's own decline is a test of its `prepare`.
#[test]
fn test_interpolate_kernel_staged_strategy_reads_in_place_when_the_stage_cannot_fit() {
    let resampling = Resampling {
        options: InterpolateOptions::new(InterpolateMode::Lanczos3).with_align_corners(false),
        input: [1, 64, 64, 64],
        output: [2, 2],
    };
    Forward.check([ForwardCase {
        strategy: InterpolateStrategy::CubeStaged,
        resampling,
    }]);
}
