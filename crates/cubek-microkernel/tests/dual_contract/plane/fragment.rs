//! The plane fragment attention microkernel alone: one plane's queries over every key.

use crate::launch::Lines;
use crate::launch::dual_contract::{AttentionElements, PlaneFragmentAttentionLaunch};
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract::plane::{
    PlaneFragmentDualContractMicrokernel, PlaneFragmentDualContractMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract::{Attention, AttentionSettings, DIMS};

impl AttentionSettings for PlaneFragmentDualContractMicrokernelSettings {
    type Launch = PlaneFragmentAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        PlaneFragmentDualContractMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<PlaneFragmentAttentionLaunch, Decline> {
        PlaneFragmentAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

/// Every plane fragment attention microkernel the test device runs, at each of its settings, over
/// one and three stages of keys, for `f16` and `f32` inputs summed in `f32` and written as read.
#[test]
fn plane_fragment_attention_matches_the_cpu() {
    let attention = Attention::<PlaneFragmentDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.every_setting());
}

/// The plane fragment attention microkernel at its first setting with each seen score summed with
/// a distance bias, causal with the queries last.
#[test]
fn plane_fragment_attention_adds_a_distance_bias() {
    let attention = Attention::<PlaneFragmentDualContractMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}
