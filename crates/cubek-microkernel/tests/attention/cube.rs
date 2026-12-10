//! The cube attention microkernel alone: a cube's planes over one box of queries, of shuffles
//! reading each step's keys where they lie, or of fragments contracting the stages the cube fills.

use crate::launch::Lines;
use crate::launch::attention::{AttentionElements, CubeAttentionLaunch};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::{
    CubeAttentionMicrokernel, CubeAttentionMicrokernelSettings, CubeAttentionPlaneSettings,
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

/// The cube attention microkernel at its first listed setting of planes of fragments and of plane
/// shuffles, taking in a logit with no value a query, as one more score of the host's softmax.
#[test]
fn cube_attention_takes_in_sinks() {
    let attention = Attention::<CubeAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(Attention::first_settings_taking_sinks(
        attention.every_setting(),
        |settings| matches!(settings.plane, CubeAttentionPlaneSettings::Shuffle(_)),
    ));
}
