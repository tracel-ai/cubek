//! The hypercube attention microkernels alone: cubes sharing one box of queries' keys, each walking
//! its run into its slot, the slots merged by the last of them to arrive or by a second launch.

use crate::launch::Lines;
use crate::launch::attention::{
    AttentionElements, HypercubeAttentionLaunch, HypercubeStagedAttentionLaunch,
    HypercubeStagedTask,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::AttentionVisibility;
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeStagedAttentionMicrokernelSettings,
    HypercubeUnstagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{Attention, AttentionCase, AttentionSettings, DIMS};

impl AttentionSettings for HypercubeUnstagedAttentionMicrokernelSettings {
    type Launch = HypercubeAttentionLaunch;

    fn listed(hw: &Hardware) -> Vec<Self> {
        HypercubeUnstagedAttentionMicrokernel::settings(hw)
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<HypercubeAttentionLaunch, Decline> {
        HypercubeAttentionLaunch::new(hw, elements, DIMS, self, lines, steps)
    }
}

/// Every unstaged hypercube attention microkernel the test device runs, at each of its
/// settings, its keys shared by three cubes: one step long, where two cubes walk nothing; three,
/// one step each; and four and five, where the runs differ in length. For `f16` and `f32` inputs
/// summed in `f32` and written as read, every key attended; and over three and five steps under
/// each visibility that hides keys, where a cube's whole run may lie past what its queries see.
#[test]
fn hypercube_attention_matches_the_cpu() {
    let attention = Attention::<HypercubeUnstagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    let cases: Vec<_> = attention
        .every_setting()
        .into_iter()
        .flat_map(|case| {
            let steps: &[usize] = match (case.visibility, case.steps) {
                (AttentionVisibility::Attended, 1) => &[1, 3, 4, 5],
                (AttentionVisibility::Attended, _) => &[],
                _ => &[3, 5],
            };
            steps
                .iter()
                .map(move |&steps| AttentionCase { steps, ..case })
        })
        .collect();
    attention.check(cases);
}

/// A staged hypercube's settings and the task it runs at them.
#[derive(Debug, Clone, Copy)]
struct HypercubeStagedCase {
    settings: HypercubeStagedAttentionMicrokernelSettings,
    task: HypercubeStagedTask,
}

impl AttentionSettings for HypercubeStagedCase {
    type Launch = HypercubeStagedAttentionLaunch;

    /// Every setting the device lists, running each task.
    fn listed(hw: &Hardware) -> Vec<Self> {
        HypercubeStagedAttentionMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|settings| {
                [HypercubeStagedTask::Partial, HypercubeStagedTask::Shared]
                    .map(|task| Self { settings, task })
            })
            .collect()
    }

    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<HypercubeStagedAttentionLaunch, Decline> {
        HypercubeStagedAttentionLaunch::new(
            hw,
            elements,
            DIMS,
            &self.settings,
            self.task,
            lines,
            steps,
        )
    }
}

/// Every staged hypercube attention microkernel the test device runs, at each of its settings and
/// through each task, its keys shared by three holders: one step long, where two walk nothing;
/// three, one step each; and four and five, where the runs differ in length. For `f16` and `f32`
/// inputs summed in `f32` and written as read, every key attended; and over three and five steps
/// under each visibility that hides keys, where a holder's whole run may lie past what its queries
/// see.
#[test]
fn hypercube_staged_attention_matches_the_cpu() {
    let attention = Attention::<HypercubeStagedCase>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    let cases: Vec<_> = attention
        .every_setting()
        .into_iter()
        .flat_map(|case| {
            let steps: &[usize] = match (case.visibility, case.steps) {
                (AttentionVisibility::Attended, 1) => &[1, 3, 4, 5],
                (AttentionVisibility::Attended, _) => &[],
                _ => &[3, 5],
            };
            steps
                .iter()
                .map(move |&steps| AttentionCase { steps, ..case })
        })
        .collect();
    attention.check(cases);
}

/// The unstaged hypercube attention microkernel at its first setting with each seen score summed
/// with a distance bias, causal with the queries last, each cube's partial holding the bias of its
/// own keys.
#[test]
fn hypercube_attention_adds_a_distance_bias() {
    let attention = Attention::<HypercubeUnstagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_distance_bias(|_| true));
}

/// The staged hypercube attention microkernel at its first setting, through each task, with each
/// seen score summed with a distance bias, causal with the queries last.
#[test]
fn hypercube_staged_attention_adds_a_distance_bias() {
    let attention = Attention::<HypercubeStagedCase>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    let cases = [HypercubeStagedTask::Partial, HypercubeStagedTask::Shared]
        .into_iter()
        .flat_map(|task| attention.with_distance_bias(|case| case.task == task))
        .collect::<Vec<_>>();
    attention.check(cases);
}

/// The unstaged hypercube attention microkernel taking in a logit with no value a query: the box's
/// last arrival takes it in once, after merging the slots.
#[test]
fn hypercube_attention_takes_in_sinks() {
    let attention = Attention::<HypercubeUnstagedAttentionMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    attention.check(attention.with_sinks(|_| true));
}

/// The staged hypercube attention microkernel at its first setting, through each task, each query
/// taking in a logit with no value where its partials are merged.
#[test]
fn hypercube_staged_attention_takes_in_sinks() {
    let attention = Attention::<HypercubeStagedCase>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    let cases = [HypercubeStagedTask::Partial, HypercubeStagedTask::Shared]
        .into_iter()
        .flat_map(|task| attention.with_sinks(|case| case.task == task))
        .collect::<Vec<_>>();
    attention.check(cases);
}
