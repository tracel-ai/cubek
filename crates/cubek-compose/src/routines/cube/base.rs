//! Cube-scope canonical routine ([`CubeRoutine`]).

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

use super::kernel::cube_composition_kernel;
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
use crate::settings::{CubeCompositionSettings, ScopeSettings};

/// Canonical cube-scope routine: enumerates settings, prepares, and launches cube-scope stages
/// through [`cube_composition_kernel`].
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeRoutine;

impl CubeRoutine {
    /// Lists hardware-admitted cube-scope settings for `stage`.
    #[cfg(test)]
    pub fn settings(hw: &Hardware, stage: &StagePlan) -> Vec<CubeCompositionSettings> {
        StagePreparer::new().cube_settings(hw, stage)
    }

    /// Purely prepares a cube-scope `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `settings.planes_per_cube_count` is zero, when `stage`
    /// is unsupported, when `hw` declines the microkernel or grid, or when `contract` is violated.
    #[cfg(test)]
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        StagePreparer::new().prepare(
            hw,
            stage,
            &ScopeSettings::Cube(*settings),
            WorkspacePolicy::Absent,
            contract,
            include_estimate,
        )
    }

    /// Dispatches a validated cube-scope composition launch onto `client`.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by [`StagePreparer::prepare`](crate::prepare::StagePreparer::prepare)
    ///   on `client`'s hardware.
    /// - Every operand in `operands`, `unbound_in`, `out`, and `aux_out` was bound through the
    ///   launcher matching `partitioning`, `blueprint`, and `output_width_count`, with `out`
    ///   non-aliasing any input buffer.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`,
    ///   with `elements[1]` carrying the fallback float element for nullary pointwise maps.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to cube_composition_kernel"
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

    /// Dispatches a validated cube-scope composition launch onto `client` with optional writable
    /// [`RawOutputsLaunch`].
    ///
    /// # Safety
    ///
    /// - As [`launch`](Self::launch), plus every writable raw buffer in `raw_outputs` must match
    ///   `blueprint` and not alias read-only inputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated scope launch arguments straight to cube_composition_kernel"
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
            cube_composition_kernel::launch_unchecked::<O, I>(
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
    use super::CubeRoutine;
    use crate::launch::operands::KernelOperandsLaunch;
    use crate::launch::prepared::{LaunchOperands, PreparedLaunch};
    use crate::plan::ExecutionPlan;
    use crate::problem::{Composable, CompositionRecorder, MapOp, ProblemComposition};
    use crate::settings::{CubeCompositionSettings, ScopeSettings};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::CubeElement;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::kind::Write;
    use cubecl::tile::launch::Buffered;
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_microkernel::row_store::{ROWS, WIDTH};
    use cubek_std::{Hardware, devices, operand::OperandBindingSpec};

    #[test]
    fn prepares_and_declines_cleanly_without_device_features() {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let hw = devices::lacking_every_feature(devices::h100());

        let mut reduce_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
        let rx = reduce_pc.input(&[R, K]);
        let rout = reduce_pc.reduce(rx, Monoid::Sum, &[K]);
        reduce_pc.output(rout).dynamic(&[R, K]);
        let reduce_stage = ExecutionPlan::plan(
            &hw,
            reduce_pc,
            &[
                OperandBindingSpec::plain(rx, f32_elem),
                OperandBindingSpec::plain(rout, f32_elem),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        let err = CubeRoutine::prepare(
            &hw,
            &reduce_stage,
            &CubeCompositionSettings::DEFAULT,
            None,
            false,
        )
        .expect_err("cube staged reduce declines without plane features");
        assert!(!err.is_broken());

        let mut map_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
        let mx = map_pc.input(&[R, K]);
        let mout = map_pc.map(MapOp::Silu, &[mx]);
        map_pc.output(mout).dynamic(&[R]);
        let map_stage = ExecutionPlan::plan(
            &hw,
            map_pc,
            &[
                OperandBindingSpec::plain(mx, f32_elem),
                OperandBindingSpec::plain(mout, f32_elem),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        assert!(
            CubeRoutine::prepare(
                &hw,
                &map_stage,
                &CubeCompositionSettings::DEFAULT,
                None,
                false
            )
            .is_ok()
        );
    }

    #[test]
    fn cube_map_executes_nullary_zero_without_panicking() {
        struct CubeZeroFixture;
        impl Composable for CubeZeroFixture {
            fn describe(&self, recorder: &mut CompositionRecorder) {
                let f32_elem = ElemType::Float(FloatKind::F32);
                recorder.dims(&[(ROWS, 4), (WIDTH, 16)]);
                let out = recorder.map_into(MapOp::Zero, &[], &[ROWS, WIDTH]);
                recorder.output(out).dynamic(&[ROWS]);
                recorder.bind_plain(out, f32_elem);
            }
        }

        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let prepared = PreparedLaunch::prepare_composable(&hw, &CubeZeroFixture, &settings)
            .expect("cube zero prepares");
        let launcher = prepared.launcher(&client).expect("launcher builds");
        let width = prepared.width();
        let memory = client.create_from_slice(f32::as_bytes(&[5.0f32; 64]));
        let out_handle = TensorHandle::new_contiguous([4, 16], memory.clone(), f32_elem);
        let out = launcher
            .arg(out_handle.binding(), f32_elem)
            .dimensions(&[ROWS, WIDTH])
            .vectorize(width)
            .build()
            .expect("output binds");
        prepared
            .execute::<Buffered>(
                &client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::empty(),
                    elements: [f32_elem; 4],
                    output_width_count: width,
                },
                (out, Write::Replace),
                None,
            )
            .expect("nullary cube zero executes");
        let bytes = client.read_one(memory).expect("reads back");
        assert!(f32::from_bytes(&bytes).iter().all(|&v| v == 0.0));
    }
}
