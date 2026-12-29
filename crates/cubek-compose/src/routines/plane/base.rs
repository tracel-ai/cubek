//! Plane-scope canonical routine ([`PlaneRoutine`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{ComptimeOptionArgs, LaunchArg};
use cubecl::tile::TileTensorLaunch;
#[cfg(test)]
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{DestinationLaunch, TileOperand};
#[cfg(test)]
use cubek_std::Hardware;
use cubek_std::routine::Grid;
#[cfg(test)]
use cubek_std::sink::SinkContract;

use super::kernel::plane_composition_kernel;
use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::raw_outputs::RawOutputsLaunch;
#[cfg(test)]
use crate::planning::StagePlan;
#[cfg(test)]
use crate::prepare::workspace::WorkspacePolicy;
#[cfg(test)]
use crate::prepare::{PreparedStage, StagePreparer};
#[cfg(test)]
use crate::settings::{PlaneCompositionSettings, ScopeSettings};

/// Canonical plane-scope routine: enumerates settings, prepares, and launches plane-scope stages
/// through [`plane_composition_kernel`].
#[derive(Debug, Default, Clone, Copy)]
pub struct PlaneRoutine;

impl PlaneRoutine {
    /// Lists hardware-admitted plane-scope settings for `stage`.
    #[cfg(test)]
    pub fn settings(hw: &Hardware, stage: &StagePlan) -> Vec<PlaneCompositionSettings> {
        StagePreparer::new().plane_settings(hw, stage)
    }

    /// Purely prepares a plane-scope `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `stage` is not a supported plane reduction or
    /// plain-store row reduction, when `hw` lacks committed plane width, or when `contract` is
    /// violated.
    #[cfg(test)]
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        StagePreparer::new().prepare(
            hw,
            stage,
            &ScopeSettings::Plane(*settings),
            WorkspacePolicy::Absent,
            contract,
            include_estimate,
        )
    }

    /// Dispatches a validated plane-scope composition launch onto `client`.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by [`StagePreparer::prepare`](crate::prepare::StagePreparer::prepare)
    ///   on `client`'s hardware.
    /// - Every operand in `operands`, `unbound_in`, `out`, and `aux_out` was bound through the
    ///   launcher matching `partitioning`, `blueprint`, and `output_width_count`, with `out`
    ///   non-aliasing any input buffer.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to plane_composition_kernel"
    )]
    pub unsafe fn launch<O: DestinationLaunch, I: TileOperand>(
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        // SAFETY: caller upholds this function's `# Safety` contract.
        unsafe {
            Self::launch_with_raw::<O, I>(
                client,
                grid,
                output_width_count,
                operands,
                unbound_in,
                out,
                aux_out,
                None,
                partitioning,
                blueprint,
                elements,
            );
        }
    }

    /// Dispatches a validated plane-scope composition launch onto `client` with optional writable
    /// [`RawOutputsLaunch`].
    ///
    /// # Safety
    ///
    /// - As [`launch`](Self::launch), plus every writable raw buffer in `raw_outputs` must match
    ///   `blueprint` and not alias read-only inputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to plane_composition_kernel"
    )]
    pub unsafe fn launch_with_raw<O: DestinationLaunch, I: TileOperand>(
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        raw_outputs: Option<RawOutputsLaunch>,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        // SAFETY: caller upholds this function's `# Safety` contract.
        unsafe {
            plane_composition_kernel::launch_unchecked::<O, I>(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                output_width_count,
                operands,
                ComptimeOptionArgs::from(unbound_in),
                O::arg(out),
                ComptimeOptionArgs::from(aux_out.map(Box::new)),
                ComptimeOptionArgs::from(raw_outputs),
                partitioning,
                blueprint,
                elements,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PlaneRoutine;
    use crate::plan::ExecutionPlan;
    use crate::problem::ProblemComposition;
    use crate::settings::PlaneCompositionSettings;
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
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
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
        let err =
            PlaneRoutine::prepare(&hw, &stage, &PlaneCompositionSettings::DEFAULT, None, false)
                .expect_err("plane routine declines without plane features");
        assert!(!err.is_broken());
    }
}
