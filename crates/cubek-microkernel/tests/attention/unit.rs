//! The unit attention microkernel alone: one unit's query rows over every key.

use crate::launch::Lines;
use crate::launch::attention::{AttentionElements, UnitAttentionLaunch};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::unit::{
    UnitAttentionMicrokernel, UnitAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{Attention, AttentionSettings, DIMS};

impl AttentionSettings for UnitAttentionMicrokernelSettings {
    type Launch = UnitAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        UnitAttentionMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<UnitAttentionLaunch, Decline> {
        UnitAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

/// Every unit attention microkernel the test device runs, at each of its settings, over one and
/// three steps of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn unit_attention_matches_the_cpu() {
    let attention = Attention::<UnitAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(attention.every_setting());
}

/// The unit attention microkernel at its first setting with each seen score summed with a distance
/// bias, causal with the queries last.
#[test]
fn unit_attention_adds_a_distance_bias() {
    let attention = Attention::<UnitAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(attention.with_distance_bias(|_| true));
}

/// The unit attention microkernel at its first setting with each query taking in a logit with no
/// value, causal with the queries last.
#[test]
fn unit_attention_takes_in_sinks() {
    let attention = Attention::<UnitAttentionMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    attention.check(attention.with_sinks(|_| true));
}
