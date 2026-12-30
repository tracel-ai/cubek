//! Operands ([`InterpolateTensors`], [`InterpolateBinding`]) and composable launch for 2-D
//! forward interpolation.

use crate::definition::{InterpolateForwardProblem, InterpolateOptions, mode_properties};
use crate::kernels::InterpolateRoutineProblem;
use crate::kernels::space::{self, BATCH, CHANNEL, OUTPUT_H, OUTPUT_W};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Launcher;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, BoundaryPolicy, Buffered, Decline};
use cubecl::tile::layout::ElemAlignment;
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings};
use cubek_compose::{
    ContractMicrokernel, KernelOperandsLaunch, LaunchOperands, MicrokernelNode, PreparedLaunch,
};
use cubek_std::Hardware;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// The NHWC input and output of one interpolation, and the problem they state.
#[derive(Clone)]
pub struct InterpolateTensors {
    client: Client,
    input: TensorBinding,
    output: TensorBinding,
    problem: InterpolateRoutineProblem,
}

impl InterpolateTensors {
    /// `input` resampled into `output`, both NHWC in `element`, as `options` say.
    ///
    /// # Assumptions
    ///
    /// As [`interpolate`](crate::interpolate) checks: `input` and `output` are both of rank four,
    /// `output` holds the input's batches and channels, both are stored in `element`, and both
    /// live on `client`'s device.
    ///
    /// # Panics
    ///
    /// On an `input` or an `output` of another rank, against its Assumption.
    pub fn new(
        client: &Client,
        input: TensorBinding,
        output: TensorBinding,
        options: InterpolateOptions,
        element: ElemType,
    ) -> Self {
        assert!(
            input.shape.len() == 4 && output.shape.len() == 4,
            "the input and the output are NHWC, of rank four"
        );
        let problem = InterpolateRoutineProblem {
            forward: InterpolateForwardProblem::from_input_output_shapes(
                &input.shape,
                &[output.shape[1], output.shape[2]],
                options,
            ),
            element,
            elem_alignments: [&input, &output]
                .map(|binding| ElemAlignment::new(&binding.shape, &binding.strides)),
            start_bytes: [&input, &output].map(|binding| binding.handle.offset_start.unwrap_or(0)),
        };
        Self {
            client: client.clone(),
            input,
            output,
            problem,
        }
    }

    pub fn problem(&self) -> &InterpolateRoutineProblem {
        &self.problem
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Both operands bound on `prepared`: the input gathered over every output position's taps,
    /// its reads masked when taps reach past the edge or the stage pads channels.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<InterpolateBinding, Decline> {
        let launcher = prepared.launcher(&self.client)?;
        let width = prepared.width();
        let problem = &self.problem;
        let padded = matches!(
            prepared.blueprint().node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeWindow(node)))
                if node.padded_width_count.is_some()
        );
        let checked = !problem.taps_in_bounds() || padded;
        let mode_boundary = mode_properties(problem.forward.options.mode).boundary;
        let boundary = match checked {
            true => BoundaryPolicy::Every(mode_boundary),
            false => BoundaryPolicy::Overhanging(mode_boundary),
        };
        let input = launcher
            .arg(self.input.clone(), problem.element)
            .gathered(space::input_projection(
                problem.row(),
                problem.col(),
                problem.radius(),
            ))
            .boundary(boundary)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let output = launcher
            .arg(self.output.clone(), problem.element)
            .dimensions(&[BATCH, OUTPUT_H, OUTPUT_W, CHANNEL])
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(InterpolateBinding {
            launcher,
            input,
            output,
        })
    }

    /// Prepares, binds, and launches forward interpolation on `hw` at cube `settings` through
    /// `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when preparation declines on `hw` or the tile engine refuses the bound
    /// operands.
    pub fn launch(&self, hw: &Hardware, settings: &CubeCompositionSettings) -> Result<(), Decline> {
        let prepared =
            PreparedLaunch::prepare_composable(hw, &self.problem, &ScopeSettings::Cube(*settings))?;
        let binding = self.bind(&prepared)?;
        let elem = self.problem.element;
        prepared.execute::<Buffered>(
            &self.client,
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::one_input(binding.input.arg()),
                elements: [elem, elem, elem, elem],
                output_width_count: prepared.width(),
            },
            (binding.output, Write::Replace),
            None,
        )
    }
}

/// The operands of one launch, bound, and the launcher they were bound through.
pub struct InterpolateBinding {
    pub launcher: Launcher,
    pub input: Bound,
    pub output: Bound,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::{InterpolateMode, InterpolateOptions};
    use crate::kernels::select;
    use crate::{InterpolateKernel, InterpolateStrategy};
    use cubecl::ir::FloatKind;

    /// A steep Lanczos3 downsample gathers a window the test device's shared memory cannot hold,
    /// so the staged configuration declines before launch with `SharedMemoryPastDevice`.
    #[test]
    fn a_window_past_the_shared_memory_declines() {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        let options = InterpolateOptions::new(InterpolateMode::Lanczos3).with_align_corners(false);
        let problem = InterpolateRoutineProblem {
            forward: InterpolateForwardProblem::from_input_output_shapes(
                &[1, 256, 256, 64].into(),
                &[2, 2],
                options,
            ),
            element: ElemType::Float(FloatKind::F32),
            elem_alignments: [ElemAlignment::dense_rows(64); 2],
            start_bytes: [0, 0],
        };
        let strategy = InterpolateStrategy::CubeStaged;
        let InterpolateKernel::CubeStaged(settings) =
            select(strategy, &hw.properties.hardware, &problem.forward)[0]
        else {
            panic!("the staged strategy lists the staged kernel first");
        };
        let declined = PreparedLaunch::prepare_composable(
            &hw,
            &problem,
            &ScopeSettings::Cube(settings.to_compose_settings(true)),
        );
        assert!(
            matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
            "the stage fits after all: {:?}",
            declined.err()
        );
    }
}
