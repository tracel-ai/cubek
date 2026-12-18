use crate::kernels::RmsNormPartitioning;
use crate::kernels::{
    RmsNormBinding, RmsNormBlueprint, RmsNormCubeRows, RmsNormRoutine, RmsNormRoutineProblem,
    RmsNormTensors,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::DestinationLaunch;
use cubecl::tile::launch::Vectorization;
use cubek_compose::settings::{CubeCompositionSettings, CubeRowNormMode, ScopeSettings};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode, ReduceMicrokernel,
    cube_composition_kernel,
};
use cubek_microkernel::row_reduce::RowReduceOperand;
use cubek_microkernel::row_reduce::cube::{
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;

/// The norm with every row owned by a cube, its planes each summing a contiguous run of the row
/// and meeting once in shared memory. What a single row of the model's width wants: more units
/// on it than a plane has, and a meeting of a few planes rather than of every unit.
///
/// It runs where its plane microkernel does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeRmsNormRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRmsNormRoutineSettings {
    pub microkernel: CubeRowReduceMicrokernelSettings,
}

impl CubeRmsNormRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeRowReduceMicrokernelSettings::DEFAULT,
    };
}

impl core::fmt::Display for CubeRmsNormRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-rms-norm {}", self.microkernel)
    }
}

pub type CubeRmsNormRoutineBlueprint = RmsNormBlueprint<CubeRowReduceMicrokernel>;

impl Routine for CubeRmsNormRoutine {
    type Problem = RmsNormRoutineProblem;
    type Microkernel = CubeRowReduceMicrokernel;
    type Settings = CubeRmsNormRoutineSettings;
    type Blueprint = CubeRmsNormRoutineBlueprint;
    type Partitioning = RmsNormPartitioning;

    /// Its microkernel's settings ([`CubeRowReduceMicrokernel::settings`]): it has no knob of its
    /// own.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeRowReduceMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings { microkernel })
            .collect()
    }

    /// Nothing of its own: it walks cubes, and its microkernel walks their planes and makes every
    /// access.
    fn vectorize(
        microkernel: &CubeRowReduceMicrokernel,
        _: &RmsNormPartitioning,
        vectorization: &mut Vectorization<RowReduceOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads its row once, a plane a run, straight from global memory, the weight once,
    /// and writes the row once. Then its microkernel, for the work.
    fn estimate(
        problem: &RmsNormRoutineProblem,
        blueprint: &CubeRmsNormRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(problem.cube_staging(RmsNormCubeRows {
            rows: 1,
            run: blueprint.microkernel.run_element_count(),
        }));
        let item = problem.work_item_at_width(blueprint.microkernel.program(), blueprint.width);
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// The planes are launched as wide as the device commits to, along `y`, one run of the row
    /// each, its lanes walking their shares of it, however long.
    fn prepare(
        hw: &Hardware,
        problem: &RmsNormRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let scope_settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.microkernel.planes.get())
                .unwrap_or(u32::MAX),
            row_norm: CubeRowNormMode::Plane,
            ..CubeCompositionSettings::DEFAULT
        });
        problem.prepare_routine(
            hw,
            scope_settings,
            |node| match node {
                MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, .. }) => {
                    Some(*microkernel)
                }
                _ => None,
            },
            Self::vectorize,
        )
    }
}

impl RmsNormRoutine<CubeRowReduceMicrokernel> for CubeRmsNormRoutine {
    fn dispatch<O: DestinationLaunch, Out>(
        &self,
        tensors: &RmsNormTensors<Out>,
        binding: RmsNormBinding<O::Operand>,
        blueprint: CubeRmsNormRoutineBlueprint,
        grid: Grid,
        epsilon: f32,
    ) {
        let problem = tensors.problem();
        let composed = CompositionBlueprint::single(
            Scope::Cube,
            blueprint.partitioning.to_kernel(),
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
                microkernel: blueprint.microkernel,
                store: problem.store,
            }),
        );
        let operands = KernelOperandsLaunch::two_inputs_with_f32_scalar(
            binding.input.arg(),
            binding.weight.arg(),
            epsilon,
        );
        let accum = ElemType::Float(FloatKind::F32);
        // SAFETY: every operand is bound through the launcher, and the output through `O`, which
        // mask the reads and writes of a tile the problem's edge cuts short, and the kernel
        // indexes no buffer but through its tiles; its shared memory is a slot a plane, indexed
        // by plane, and a packed store's stage, each plane writing its own run, encoded only once
        // the cube has synced.
        unsafe {
            cube_composition_kernel::launch_unchecked::<O, cubecl::tile::launch::StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.width,
                operands,
                cubecl::prelude::ComptimeOptionArgs::None,
                O::arg(binding.out),
                cubecl::prelude::ComptimeOptionArgs::None,
                cubecl::prelude::ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [accum, problem.element, problem.element, problem.element],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A row of no elements prepares every setting rather than panicking: its microkernel plans
    /// it as one line.
    #[test]
    fn a_row_of_no_elements_prepares() {
        let hw = devices::strix_halo();
        let problem = RmsNormRoutineProblem::dense(1, 0, F16);
        for settings in CubeRmsNormRoutine::settings(&hw) {
            let prepared = CubeRmsNormRoutine::prepare(&hw, &problem, &settings);
            assert!(prepared.is_ok(), "{settings}: {prepared:?}");
        }
    }

    /// It declines where its plane microkernel does: a device committing to no width.
    #[test]
    fn it_runs_where_its_plane_does() {
        let problem = RmsNormRoutineProblem::dense(1, 2560, F16);
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            let prepared =
                CubeRmsNormRoutine::prepare(&hw, &problem, &CubeRmsNormRoutineSettings::DEFAULT);
            assert!(
                matches!(prepared, Err(Decline::Unserved { why: details }) if details == CubeRowReduceMicrokernel::DECLINE),
                "{hw:?}"
            );
        }
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::h100(),
        ] {
            assert!(
                CubeRmsNormRoutine::prepare(&hw, &problem, &CubeRmsNormRoutineSettings::DEFAULT)
                    .is_ok()
            );
        }
    }
}
