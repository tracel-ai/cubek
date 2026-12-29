//! Unit-scope canonical routine ([`UnitRoutine`]).

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType};
use cubecl::prelude::{ComptimeOptionArgs, LaunchArg};
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::{Decline, DestinationLaunch, TileOperand};
use cubek_std::Hardware;
use cubek_std::routine::Grid;
use cubek_std::sink::SinkContract;

use super::kernel::unit_composition_kernel;
use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::planning::StagePlan;
use crate::prepare::workspace::WorkspacePolicy;
use crate::prepare::{PreparedStage, StagePreparer};
use crate::settings::{ScopeSettings, UnitCompositionSettings};

/// Canonical unit-scope routine: enumerates settings, prepares, and launches unit-scope stages
/// through [`unit_composition_kernel`].
///
/// Runs without requiring subgroup/plane-width guarantees or shared memory.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnitRoutine;

impl UnitRoutine {
    /// Lists hardware-admitted unit-scope settings for `stage`.
    #[allow(dead_code, reason = "scope routine facade delegating to StagePreparer")]
    pub fn settings(hw: &Hardware, stage: &StagePlan) -> Vec<UnitCompositionSettings> {
        StagePreparer::new().unit_settings(hw, stage)
    }

    /// Purely prepares a unit-scope `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `stage` is not a supported unit reduction or zero-fill
    /// stage, when `hw` declines the microkernel or grid, or when `contract` is violated.
    #[allow(dead_code, reason = "scope routine facade delegating to StagePreparer")]
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        StagePreparer::new().prepare(
            hw,
            stage,
            &ScopeSettings::Unit(*settings),
            WorkspacePolicy::Absent,
            contract,
            include_estimate,
        )
    }

    /// Dispatches a validated unit-scope composition launch onto `client`.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by [`UnitRoutine::prepare`] on `client`'s hardware.
    /// - Every operand in `operands`, `unbound_in`, `out`, and `aux_out` was bound through the
    ///   launcher matching `partitioning`, `blueprint`, and `output_width_count`, with `out`
    ///   non-aliasing any input buffer.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to unit_composition_kernel"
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
        let address_type = operands.required_address_type();
        // SAFETY: caller upholds this function's `# Safety` contract.
        unsafe {
            Self::launch_with_raw::<O, I>(
                client,
                grid,
                address_type,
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

    /// Dispatches a validated unit-scope composition launch onto `client` with optional writable
    /// [`RawOutputsLaunch`].
    ///
    /// # Safety
    ///
    /// - As [`launch`](Self::launch), plus every writable raw buffer in `raw_outputs` must match
    ///   `blueprint` and not alias read-only inputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to unit_composition_kernel"
    )]
    pub unsafe fn launch_with_raw<O: DestinationLaunch, I: TileOperand>(
        client: &Client,
        grid: &Grid,
        address_type: AddressType,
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
        let address_type = address_type.max(operands.required_address_type()).max(
            raw_outputs
                .as_ref()
                .map_or(AddressType::U32, RawOutputsLaunch::required_address_type),
        );
        // SAFETY: caller upholds this function's `# Safety` contract.
        unsafe {
            unit_composition_kernel::launch_unchecked::<O, I>(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                address_type,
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
    use super::UnitRoutine;
    use crate::plan::ExecutionPlan;
    use crate::problem::ProblemComposition;
    use crate::settings::UnitCompositionSettings;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    #[test]
    fn prepares_without_device_features() {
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
        assert!(
            UnitRoutine::prepare(&hw, &stage, &UnitCompositionSettings::DEFAULT, None, false)
                .is_ok()
        );
    }
}
