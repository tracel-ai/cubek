//! The cube attention microkernels alone: a cube's planes over one box of queries, of fragments or
//! of units in their registers contracting the stages the cube fills, or of shuffles reading each
//! step's keys where they lie.

use crate::launch::Lines;
use crate::launch::attention::{
    AttentionElements, CubeStagedAttentionLaunch, CubeStagedRegistersAttentionLaunch,
    CubeUnstagedAttentionLaunch,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeStagedAttentionMicrokernelSettings,
    CubeStagedRegistersAttentionMicrokernel, CubeStagedRegistersAttentionMicrokernelSettings,
    CubeUnstagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{Attention, AttentionSettings, DIMS};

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
