use crate::kernels::{
    RmsNormBinding, RmsNormBlueprint, RmsNormCubeRows, RmsNormPartitioning, RmsNormRoutine,
    RmsNormRoutineProblem, RmsNormTensors,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::DestinationLaunch;
use cubecl::tile::launch::Vectorization;
use cubek_compose::settings::{PlaneCompositionSettings, ScopeSettings};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode, ReduceMicrokernel,
    plane_composition_kernel,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::{R, RowReduceOperand};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;

/// What the plane routine declines a store that encodes its rows with: the cube is where a stage
/// of the rows is encoded, and its owners meet in no cube.
pub const ENCODED_STORE_NEEDS_A_CUBE: Decline = Decline::Unserved {
    why: "a store that encodes its rows encodes a cube's stage once its owners have written it, \
          and this routine walks the launch's planes, which no cube holds",
};

/// The norm with every row owned by a plane of the launch, which groups its planes in cubes of
/// several, consecutive rows a cube. Each plane reads its row once and sums its lanes' partials
/// in one instruction, so no unit waits on another outside its plane, and which cube holds a
/// plane matters to the launch alone.
///
/// It runs where the device commits to a plane width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneRmsNormRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRmsNormRoutineSettings {
    pub microkernel: PlaneRowReduceMicrokernelSettings,
    /// Planes a cube holds, a row each.
    pub planes: NonZeroUsize,
}

impl PlaneRmsNormRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: PlaneRowReduceMicrokernelSettings,
        planes: NonZeroUsize::new(4).unwrap(),
    };
}

impl core::fmt::Display for PlaneRmsNormRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-rms-norm {} planes={}",
            self.microkernel, self.planes
        )
    }
}

pub type PlaneRmsNormRoutineBlueprint = RmsNormBlueprint<PlaneRowReduceMicrokernel>;

impl Routine for PlaneRmsNormRoutine {
    type Problem = RmsNormRoutineProblem;
    type Microkernel = PlaneRowReduceMicrokernel;
    type Settings = PlaneRmsNormRoutineSettings;
    type Blueprint = PlaneRmsNormRoutineBlueprint;
    type Partitioning = RmsNormPartitioning;

    /// Planes a cube, the one dimension this routine has: one, which spreads a few rows over the
    /// most cubes, to eight, which spawns the fewest for a prompt's many.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        [4, 1, 2, 8]
            .into_iter()
            .map(|planes| Self::Settings {
                planes: NonZeroUsize::new(planes).unwrap(),
                ..Self::Settings::DEFAULT
            })
            .collect()
    }

    /// Nothing of its own: it walks the launch's planes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &PlaneRowReduceMicrokernel,
        _: &RmsNormPartitioning,
        vectorization: &mut Vectorization<RowReduceOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads its planes' rows once, straight from global memory, the weight once, and
    /// writes the rows once. Then its microkernel, for the work.
    fn estimate(
        problem: &RmsNormRoutineProblem,
        blueprint: &PlaneRmsNormRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let rows = blueprint.partitioning.cube_box().extent(R);
        estimate.staging = Some(problem.cube_staging(RmsNormCubeRows {
            rows,
            run: problem.dim,
        }));
        let item = problem.work_item_at_width(blueprint.microkernel.program(), blueprint.width);
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// The plane is launched as wide as the device commits to, its lanes summing across exactly
    /// that many, each walking its share of the row, however long.
    fn prepare(
        hw: &Hardware,
        problem: &RmsNormRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if problem.store != RowStore::Plain {
            return Err(ENCODED_STORE_NEEDS_A_CUBE);
        }
        let scope_settings = ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.planes.get()).unwrap_or(u32::MAX),
            ..PlaneCompositionSettings::DEFAULT
        });
        problem.prepare_routine(
            hw,
            scope_settings,
            |node| match node {
                MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(mk)) => Some(*mk),
                _ => None,
            },
            Self::vectorize,
        )
    }
}

impl RmsNormRoutine<PlaneRowReduceMicrokernel> for PlaneRmsNormRoutine {
    fn dispatch<O: DestinationLaunch, Out>(
        &self,
        tensors: &RmsNormTensors<Out>,
        binding: RmsNormBinding<O::Operand>,
        blueprint: PlaneRmsNormRoutineBlueprint,
        grid: Grid,
        epsilon: f32,
    ) {
        let problem = tensors.problem();
        let composed = CompositionBlueprint::single(
            Scope::Plane,
            blueprint.partitioning.to_kernel(),
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(blueprint.microkernel)),
        );
        let operands = KernelOperandsLaunch::two_inputs_with_f32_scalar(
            binding.input.arg(),
            binding.weight.arg(),
            epsilon,
        );
        let accum = ElemType::Float(FloatKind::F32);
        // SAFETY: every operand is bound through the launcher, and the output through `O`, which
        // mask the reads and writes of a tile the problem's edge cuts short, and the kernel
        // indexes no buffer but through its tiles; it holds no shared memory.
        unsafe {
            plane_composition_kernel::launch_unchecked::<O, cubecl::tile::launch::StoredTileOperand>(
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

    /// It runs where the device commits to a plane width and declines with its microkernel's
    /// reason where it does not.
    #[test]
    fn it_runs_where_the_device_commits_to_a_width() {
        let problem = RmsNormRoutineProblem::dense(512 * 24, 128, F16);
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::h100(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
        ] {
            for settings in PlaneRmsNormRoutine::settings(&hw) {
                match (
                    PlaneRmsNormRoutine::prepare(&hw, &problem, &settings),
                    hw.plane_dim().is_ok(),
                ) {
                    (Ok(_), true) => {}
                    (Err(Decline::Unserved { why: details }), false) => {
                        assert_eq!(details, PlaneRowReduceMicrokernel::DECLINE, "{settings}")
                    }
                    (prepared, _) => panic!("{settings} on {hw:?}: {prepared:?}"),
                }
            }
        }
    }

    /// A row longer than a plane's lanes hold within their unrolled walk still prepares: each
    /// lane walks its longer share in a loop.
    #[test]
    fn a_long_row_prepares_on_the_plane() {
        let hw = devices::strix_halo();
        let long = RmsNormRoutineProblem::dense(1, 8192, F16);
        let prepared =
            PlaneRmsNormRoutine::prepare(&hw, &long, &PlaneRmsNormRoutineSettings::DEFAULT);
        assert!(prepared.is_ok(), "{prepared:?}");
    }

    /// A store that encodes its rows needs a cube to encode its stage, so the plane declines it,
    /// even on a device its plane runs on.
    #[test]
    fn an_encoding_store_needs_a_cube() {
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let problem = RmsNormRoutineProblem::dense(1, 2560, F16).stored(store);
        let declined = PlaneRmsNormRoutine::prepare(
            &devices::strix_halo(),
            &problem,
            &PlaneRmsNormRoutineSettings::DEFAULT,
        )
        .err();
        assert_eq!(declined, Some(ENCODED_STORE_NEEDS_A_CUBE));
    }
}
