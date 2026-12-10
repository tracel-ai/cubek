//! The cube attention microkernel alone: a cube's planes over one box of queries, of shuffles
//! reading each step's keys where they lie, or of fragments contracting the stages the cube fills.

use crate::launch::Lines;
use crate::launch::attention::{AttentionElements, CubeAttentionLaunch};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::{
    CubeAttentionMicrokernel, CubeAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::attention::{Attention, AttentionSettings, DIMS};

impl AttentionSettings for CubeAttentionMicrokernelSettings {
    type Microkernel = CubeAttentionMicrokernel;
    type Launch = CubeAttentionLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeAttentionLaunch, Decline> {
        CubeAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

/// Every cube attention microkernel the test device runs, at each of its settings, over one and
/// three steps of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn cube_attention_matches_the_cpu() {
    let attention = Attention::<CubeAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(attention.every_setting());
}

/// The cube attention microkernel at its first setting with each seen score summed with a distance
/// bias, causal with the queries last.
#[test]
fn cube_attention_adds_a_distance_bias() {
    let attention = Attention::<CubeAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(attention.with_distance_bias(|_| true));
}
