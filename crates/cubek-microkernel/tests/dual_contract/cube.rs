//! The cube attention microkernels alone: a cube's planes over one box of queries, of fragments or
//! of units in their registers contracting the stages the cube fills, or of shuffles reading each
//! step's keys where they lie.

use crate::launch::Lines;
use crate::launch::dual_contract::{
    AttentionElements, CubeStagedAttentionLaunch, CubeStagedRegistersAttentionLaunch,
    CubeUnstagedAttentionLaunch,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernel, CubeStagedDualContractMicrokernelSettings,
    CubeStagedRegistersDualContractMicrokernel, CubeStagedRegistersDualContractMicrokernelSettings,
    CubeUnstagedDualContractMicrokernel, CubeUnstagedDualContractMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract::{Attention, AttentionSettings, DIMS};

impl AttentionSettings for CubeStagedDualContractMicrokernelSettings {
    type Launch = CubeStagedAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeStagedDualContractMicrokernel::settings(hw)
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

impl AttentionSettings for CubeStagedRegistersDualContractMicrokernelSettings {
    type Launch = CubeStagedRegistersAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeStagedRegistersDualContractMicrokernel::settings(hw)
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

impl AttentionSettings for CubeUnstagedDualContractMicrokernelSettings {
    type Launch = CubeUnstagedAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        CubeUnstagedDualContractMicrokernel::settings(hw)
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
    let attention = Attention::<CubeStagedDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// The cube attention microkernel staging for its units' registers, at each of its settings, over
/// one and three stages of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_staged_registers_attention_matches_the_cpu() {
    let attention = Attention::<CubeStagedRegistersDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// Every unstaged cube attention microkernel the test device runs, at each of its settings, over
/// one and three steps of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_unstaged_attention_matches_the_cpu() {
    let attention = Attention::<CubeUnstagedDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// The staged cube attention microkernel at its first setting with each seen score summed with a
/// distance bias, causal with the queries last.
#[test]
fn cube_staged_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeStagedDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The cube attention microkernel staging for its units' registers at its first setting with each
/// seen score summed with a distance bias, causal with the queries last.
#[test]
fn cube_staged_registers_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeStagedRegistersDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The unstaged cube attention microkernel at its first setting with each seen score summed with a
/// distance bias, causal with the queries last.
#[test]
fn cube_unstaged_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeUnstagedDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}
