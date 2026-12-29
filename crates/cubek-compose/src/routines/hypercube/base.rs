//! Hypercube-scope canonical routine ([`HypercubeRoutine`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{BufferArg, ComptimeOptionArgs, LaunchArg};
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::{Decline, DestinationLaunch, TileOperand};
use cubek_std::Hardware;
use cubek_std::routine::Grid;
use cubek_std::sink::SinkContract;

use super::kernel::hypercube_composition_kernel;
use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::planning::StagePlan;
use crate::prepare::workspace::WorkspacePolicy;
use crate::prepare::{PreparedStage, StagePreparer};
use crate::settings::{HypercubeCompositionSettings, ScopeSettings};

/// Canonical hypercube-scope routine: enumerates settings, prepares, and launches hypercube-scope
/// stages through [`hypercube_composition_kernel`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HypercubeRoutine;

impl HypercubeRoutine {
    /// Lists hardware-admitted hypercube-scope settings for `stage`.
    #[allow(dead_code, reason = "scope routine facade delegating to StagePreparer")]
    pub fn settings(hw: &Hardware, stage: &StagePlan) -> Vec<HypercubeCompositionSettings> {
        StagePreparer::new().hypercube_settings(hw, stage)
    }

    /// Purely prepares a hypercube-scope `stage` on `hw` under `settings` and `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `stage` is not a supported hypercube stage (split
    /// reduction, split contraction, forward dual contraction, or joint adjoint dual contraction),
    /// when `hw` lacks cube-meeting or required atomic support, when `workspace` cannot hold the
    /// split partials, or when `contract` is violated.
    #[allow(dead_code, reason = "scope routine facade delegating to StagePreparer")]
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &HypercubeCompositionSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        StagePreparer::new().prepare(
            hw,
            stage,
            &ScopeSettings::Hypercube(*settings),
            workspace,
            contract,
            include_estimate,
        )
    }

    /// Dispatches a validated hypercube-scope composition launch onto `client`.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by [`HypercubeRoutine::prepare`] on `client`'s
    ///   hardware.
    /// - Every operand in `operands`, `unbound_in`, `out`, `aux_out0`, `aux_out1`, `slots`, and
    ///   zeroed `arrivals` was bound through the launcher matching `partitioning`, `blueprint`,
    ///   and `output_width_count`, with `out` non-aliasing any input or scratch buffer.
    /// - For last-arrival blueprints, `slots`, `arrivals`, `operands.u32_scalar0`,
    ///   `operands.u32_scalar1`, and (when indexed) `aux_out1` are `Some`.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated hypercube launch arguments straight to hypercube_composition_kernel"
    )]
    pub unsafe fn launch<O: DestinationLaunch, I: TileOperand>(
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out0: Option<TileTensorLaunch>,
        aux_out1: Option<TileTensorLaunch>,
        raw_outputs: Option<RawOutputsLaunch>,
        slots: Option<TileTensorLaunch>,
        arrivals: Option<BufferArg>,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        // SAFETY: caller upholds this function's `# Safety` contract.
        unsafe {
            hypercube_composition_kernel::launch_unchecked::<O, I>(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                output_width_count,
                operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg(out),
                ComptimeOptionArgs::from(aux_out0.map(Box::new)),
                ComptimeOptionArgs::from(aux_out1.map(Box::new)),
                ComptimeOptionArgs::from(raw_outputs),
                ComptimeOptionArgs::from(slots),
                ComptimeOptionArgs::from(arrivals),
                partitioning,
                blueprint,
                elements,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HypercubeRoutine;
    use crate::plan::ExecutionPlan;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::ProblemComposition;
    use crate::settings::{HypercubeCompositionSettings, HypercubeReduceMode};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    #[test]
    fn declines_cleanly_without_device_features() {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let hw = devices::lacking_every_feature(devices::h100());
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 1024)]));
        let x = pc.input(&[R, K]);
        let out = pc.reduce(x, Monoid::Sum, &[K]);
        pc.output(out).dynamic(&[R, K]);
        let stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, f32_elem),
                OperandBindingSpec::plain(out, f32_elem),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        for mode in [
            HypercubeReduceMode::LastArrival,
            HypercubeReduceMode::Atomic,
        ] {
            let settings = HypercubeCompositionSettings {
                reduce_mode: mode,
                ..HypercubeCompositionSettings::DEFAULT
            };
            let err = HypercubeRoutine::prepare(
                &hw,
                &stage,
                &settings,
                WorkspacePolicy::Unbounded,
                None,
                false,
            )
            .expect_err("hypercube routine declines without device features");
            assert!(!err.is_broken());
        }
    }
}
