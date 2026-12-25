//! The cube attention microkernels alone: a cube's planes over one box of queries, of fragments or
//! of units in their registers contracting the stages the cube fills, or of shuffles reading each
//! step's keys where they lie.

use crate::launch::Lines;
use crate::launch::attention::{
    AttentionElements, CubeStagedAttentionLaunch, CubeStagedIntegerAttentionLaunch,
    CubeStagedRegistersAttentionLaunch, CubeUnstagedAttentionLaunch,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeStagedAttentionMicrokernelSettings,
    CubeStagedIntegerAttentionMicrokernel, CubeStagedIntegerAttentionMicrokernelSettings,
    CubeStagedRegistersAttentionMicrokernel, CubeStagedRegistersAttentionMicrokernelSettings,
    CubeUnstagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostDataVec, ScopeChecker};

use crate::attention::{Attention, AttentionSettings, DIMS, HostAttention, HostDots};
use crate::matmul::F32;
use cubek_microkernel::attention::AttentionVisibility;

/// The dots of the microkernel that rounds its rows.
const ROUNDED: HostDots = HostDots::Rounded {
    values_per_scale: CubeStagedIntegerAttentionMicrokernel::VALUES_PER_SCALE,
};

impl AttentionSettings for CubeStagedAttentionMicrokernelSettings {
    type Launch = CubeStagedAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeStagedAttentionMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedAttentionLaunch, Decline> {
        CubeStagedAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

impl AttentionSettings for CubeStagedIntegerAttentionMicrokernelSettings {
    type Launch = CubeStagedIntegerAttentionLaunch;

    const HIDING_STEPS: usize = 5;

    /// The raced settings, whose planes share the keys and the values a cube stages, then the first
    /// of them on one plane.
    fn listed(hw: &Hardware) -> Vec<Self> {
        let mut settings = CubeStagedIntegerAttentionMicrokernel::settings(hw);
        settings.push(Self {
            planes: NonZeroUsize::MIN,
            ..settings[0]
        });
        settings
    }

    fn host(seq: [usize; 2]) -> HostAttention {
        HostAttention::uneven(seq, DIMS, ROUNDED)
    }

    /// Under what an exact dot, or one rounded another way, would give.
    fn tolerance(elements: &AttentionElements) -> f32 {
        match elements.input == F32 {
            true => 2e-4,
            false => 2e-3,
        }
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedIntegerAttentionLaunch, Decline> {
        CubeStagedIntegerAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

impl AttentionSettings for CubeStagedRegistersAttentionMicrokernelSettings {
    type Launch = CubeStagedRegistersAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeStagedRegistersAttentionMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedRegistersAttentionLaunch, Decline> {
        CubeStagedRegistersAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

impl AttentionSettings for CubeUnstagedAttentionMicrokernelSettings {
    type Launch = CubeUnstagedAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeUnstagedAttentionMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeUnstagedAttentionLaunch, Decline> {
        CubeUnstagedAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

/// Every staged cube attention microkernel the test device runs, at each of its settings, over one
/// and three stages of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_staged_attention_matches_the_cpu() {
    let attention = Attention::<CubeStagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// The cube attention microkernel scoring rounded keys, at each of its settings and on one plane,
/// over one and three stages of keys, for `f16` and `f32` inputs, against a host that rounds the same
/// rows the same way.
#[test]
fn cube_staged_integer_attention_rounds_as_the_host() {
    let attention = Attention::<CubeStagedIntegerAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// Exact dots over the same rows, and dots of rows under one scale each, lie past the tolerance the
/// rounded ones are checked at, so a microkernel that did not round, or rounded at another grain,
/// would fail.
#[test]
fn scores_rounded_otherwise_lie_past_the_tolerance() {
    let out = |dots| {
        let [out, _] =
            HostAttention::uneven([32, 64], DIMS, dots).out(AttentionVisibility::Attended, false);
        match out.data {
            HostDataVec::F32(out) => out,
            _ => unreachable!("the host attention is in f32"),
        }
    };
    let rounded = out(ROUNDED);
    let one_scale_a_row = HostDots::Rounded {
        values_per_scale: DIMS[0],
    };
    for dots in [HostDots::Exact, one_scale_a_row] {
        let farthest = rounded
            .iter()
            .zip(&out(dots))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(farthest > 2.0 * 2e-3, "{dots:?}: {farthest}");
    }
}

/// The cube attention microkernel staging for its units' registers, at each of its settings, over
/// one and three stages of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_staged_registers_attention_matches_the_cpu() {
    let attention = Attention::<CubeStagedRegistersAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// Every unstaged cube attention microkernel the test device runs, at each of its settings, over
/// one and three steps of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_unstaged_attention_matches_the_cpu() {
    let attention = Attention::<CubeUnstagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// The staged cube attention microkernel at its first setting with each seen score summed with a
/// distance bias, causal with the queries last.
#[test]
fn cube_staged_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeStagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The cube attention microkernel scoring rounded keys at its first setting with each seen score
/// summed with a distance bias, causal with the queries last.
#[test]
fn cube_staged_integer_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeStagedIntegerAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The cube attention microkernel staging for its units' registers at its first setting with each
/// seen score summed with a distance bias, causal with the queries last.
#[test]
fn cube_staged_registers_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeStagedRegistersAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The unstaged cube attention microkernel at its first setting with each seen score summed with a
/// distance bias, causal with the queries last.
#[test]
fn cube_unstaged_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeUnstagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}
