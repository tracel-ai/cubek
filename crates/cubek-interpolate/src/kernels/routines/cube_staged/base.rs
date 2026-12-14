use super::kernel::cube_staged_interpolate_kernel;
use crate::kernels::filter::SeparableFilterFamily;
use crate::kernels::geometry::TileGeometry;
use crate::kernels::space;
use crate::kernels::{
    CubeInterpolateRoutine, CubeInterpolateRoutineSettings, InterpolateBinding, InterpolateRoutine,
    InterpolateRoutineProblem, InterpolateTensors,
};
use cubecl::tile::Partitioning;
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_microkernel::interpolate::cube::CubeInterpolateMicrokernel;
use cubek_microkernel::interpolate::{InterpolateCubeSpace, InterpolateOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Every cube a box of output rows and columns, walking its channels a block at a time, each
/// block's tap window staged in shared memory once and read there by every tap.
///
/// It declines where the window outgrows the device's shared memory.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubeStagedInterpolateRoutine;

/// What a launch of [`CubeStagedInterpolateRoutine`] compiles.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedInterpolateRoutineBlueprint {
    pub microkernel: CubeInterpolateMicrokernel,
    pub partitioning: Partitioning,
    /// The width both operands bind at.
    pub width: usize,
    /// Whether some read of the input is masked: a tap past its edge, or a stage line past its
    /// channels.
    pub checked: bool,
    /// The line width the stage lays a unit's channel run out in, where the tensors bind narrower
    /// than the run: `C = 3` has no 4-aligned row start, but a stage padding the run to 4 does.
    pub padded: Option<usize>,
}

impl Routine for CubeStagedInterpolateRoutine {
    type Problem = InterpolateRoutineProblem;
    type Microkernel = CubeInterpolateMicrokernel;
    type Settings = CubeInterpolateRoutineSettings;
    type Blueprint = CubeStagedInterpolateRoutineBlueprint;
    type Partitioning = Partitioning;

    /// Four planes of two rows a cube by default, then one and two planes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeInterpolateMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|microkernel| {
                [4, 1, 2].map(|planes| CubeInterpolateRoutineSettings {
                    microkernel,
                    ..CubeInterpolateRoutineSettings::new(planes, 2, 1)
                })
            })
            .collect()
    }

    /// As [`CubeInterpolateRoutine`]'s: the stage changes no access its microkernel makes.
    fn vectorize(
        microkernel: &CubeInterpolateMicrokernel,
        partitioning: &Partitioning,
        vectorization: &mut Vectorization<InterpolateOperand>,
    ) {
        CubeInterpolateRoutine::vectorize(microkernel, partitioning, vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &InterpolateRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let plane_width = hw.dispatch_plane_size() as usize;
        let geometry = TileGeometry::new(settings, problem.forward.channels, plane_width);
        let partitioning = problem.space(geometry, plane_width).partitioning();
        let microkernel = CubeInterpolateMicrokernel::best(
            hw,
            &space::work_item(&partitioning),
            &settings.microkernel,
        )?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let width = problem.width(hw, &partitioning, vectorization);
        let run = geometry.channel_block;
        let padded =
            (run != width && run.is_power_of_two() && run <= hw.vector_ceiling(problem.element))
                .then_some(run);
        let shared_memory = space::stage_window_bytes(
            problem.row(),
            problem.col(),
            problem.taps(),
            problem.radius(),
            geometry,
            padded.unwrap_or(width),
            problem.element.size(),
        );
        let cube = CubeResources {
            plane_width: plane_width as u32,
            shared_memory,
        };
        let grid = Grid::new(hw, &partitioning, cube)?;
        let blueprint = CubeStagedInterpolateRoutineBlueprint {
            microkernel,
            partitioning,
            width,
            checked: !problem.taps_in_bounds() || padded.is_some(),
            padded,
        };
        Ok((blueprint, grid))
    }

    fn estimate(
        _problem: &InterpolateRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let cube_space = InterpolateCubeSpace {
            channel_count: blueprint.partitioning.leaf().extent(space::CHANNEL),
        };
        blueprint.microkernel.estimate(
            &space::work_item(&blueprint.partitioning),
            &cube_space,
            grid.planes(),
            estimate,
        );
    }
}

impl InterpolateRoutine for CubeStagedInterpolateRoutine {
    fn bind(
        &self,
        tensors: &InterpolateTensors,
        blueprint: &CubeStagedInterpolateRoutineBlueprint,
        grid: &Grid,
    ) -> Result<InterpolateBinding, Decline> {
        tensors.bind(
            &blueprint.partitioning,
            blueprint.width,
            blueprint.checked,
            grid,
        )
    }

    fn dispatch<F: SeparableFilterFamily>(
        &self,
        tensors: &InterpolateTensors,
        binding: InterpolateBinding,
        blueprint: CubeStagedInterpolateRoutineBlueprint,
        grid: Grid,
    ) {
        let problem = tensors.problem();
        cube_staged_interpolate_kernel::launch::<F>(
            tensors.client(),
            grid.launch.cube_count,
            grid.launch.cube_dim,
            binding.input.arg(),
            binding.output.arg(),
            binding.launcher.partitioning_arg(),
            problem.row(),
            problem.col(),
            blueprint.padded,
            blueprint.microkernel,
            problem.element,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::{InterpolateForwardProblem, InterpolateMode, InterpolateOptions};
    use crate::kernels::select;
    use crate::{InterpolateKernel, InterpolateStrategy};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;

    /// A steep Lanczos3 downsample gathers a window the test device's shared memory cannot hold,
    /// so the staged routine declines it at the settings the staged strategy picks.
    #[test]
    fn a_window_past_the_shared_memory_declines() {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        let options = InterpolateOptions::new(InterpolateMode::Lanczos3).with_align_corners(false);
        let problem = InterpolateRoutineProblem {
            forward: InterpolateForwardProblem::from_input_output_shapes(
                &[1, 64, 64, 64].into(),
                &[2, 2],
                options,
            ),
            element: ElemType::Float(FloatKind::F32),
            elem_alignments: [ElemAlignment::dense_rows(64); 2],
        };
        let strategy = InterpolateStrategy::CubeStaged;
        let InterpolateKernel::CubeStaged(settings) =
            select(strategy, &hw.properties.hardware, &problem.forward)[0]
        else {
            panic!("the staged strategy lists the staged routine first");
        };
        let declined = CubeStagedInterpolateRoutine::prepare(&hw, &problem, &settings);
        assert!(
            matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
            "the stage fits after all: {:?}",
            declined.err()
        );
    }
}
