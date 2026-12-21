use crate::kernels::SwigluPartitioning;
use crate::kernels::{
    SwigluBinding, SwigluBlueprint, SwigluRoutine, SwigluRoutineProblem, SwigluTensors,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::DestinationLaunch;
use cubecl::tile::launch::Vectorization;
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MapMicrokernel, MicrokernelNode,
    cube_composition_kernel,
};
use cubek_microkernel::map::MapTileOperand;
use cubek_microkernel::map::cube::{CubeMapMicrokernel, CubeMapMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;

const UNEXPECTED_MICROKERNEL: &str = "SwiGLU prepared an unexpected microkernel node";

/// The gate with every run of a row taken by a group of units, a cube holding several groups side
/// by side, each on a row of its own. Into a plain output it asks nothing of the hardware, so it
/// runs everywhere: this kind's floor. Into a packed one it needs plane instructions, and its runs
/// are whole words of block scales.
///
/// Each group reads its run of either half where it lies, its units in turns along it, and writes
/// the run's lines; no unit waits on another.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeSwigluRoutine;

/// What a [`CubeSwigluRoutine`] launch is measured at: its microkernel's group and lines, and how
/// many of its groups a cube holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeSwigluRoutineSettings {
    pub microkernel: CubeMapMicrokernelSettings,
    /// Groups a cube holds, a row each: a target, fewer where the cube's units run out, more where
    /// the rows would take more cubes than the device spawns along the grid's `x`.
    pub groups: NonZeroUsize,
}

impl CubeSwigluRoutineSettings {
    /// One group of up to 256 units a cube, four lines each: a decode step's row read by a few
    /// cubes, every unit with several loads in flight.
    pub const DEFAULT: Self = Self {
        microkernel: CubeMapMicrokernelSettings::DEFAULT,
        groups: NonZeroUsize::MIN,
    };
}

impl core::fmt::Display for CubeSwigluRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-swiglu {} groups={}", self.microkernel, self.groups)
    }
}

pub type CubeSwigluRoutineBlueprint = SwigluBlueprint<CubeMapMicrokernel>;

impl Routine for CubeSwigluRoutine {
    type Problem = SwigluRoutineProblem;
    type Microkernel = CubeMapMicrokernel;
    type Settings = CubeSwigluRoutineSettings;
    type Blueprint = CubeSwigluRoutineBlueprint;
    type Partitioning = SwigluPartitioning;

    /// Each of its microkernel's settings ([`CubeMapMicrokernel::settings`]) a group a cube,
    /// then the smaller groups several a cube: a prompt's many rows, more of them a cube.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let on = |microkernel, groups| Self::Settings {
            microkernel,
            groups: NonZeroUsize::new(groups).unwrap(),
        };
        CubeMapMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| on(microkernel, 1))
            .chain([
                on(CubeMapMicrokernelSettings::SHORT_RUNS, 4),
                on(CubeMapMicrokernelSettings::LONG_RUNS, 4),
            ])
            .collect()
    }

    /// Nothing of its own: it walks cubes and groups, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeMapMicrokernel,
        _: &SwigluPartitioning,
        vectorization: &mut Vectorization<MapTileOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads its groups' runs of either half once, straight from global memory, and
    /// writes them once. Then its microkernel, for the work.
    fn estimate(
        problem: &SwigluRoutineProblem,
        blueprint: &CubeSwigluRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(problem.cube_staging(&blueprint.partitioning.cube_box()));
        let item = problem.map_work_item_at_width(blueprint.microkernel.program(), blueprint.width);
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// A group is launched as the cube's `x`, its units the group's, and the groups along `y`: the
    /// units share nothing, so the width a plane runs at is not read.
    fn prepare(
        hw: &Hardware,
        problem: &SwigluRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let scope_settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.groups.get()).unwrap_or(u32::MAX),
            units_per_group_count: Some(settings.microkernel.units),
            lines_per_unit_count: Some(settings.microkernel.lines),
            ..CubeCompositionSettings::DEFAULT
        });
        let prepared = problem.prepare_composed(hw, scope_settings)?;
        let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, .. })) =
            prepared.blueprint().node_at(0)
        else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_MICROKERNEL,
                cause: None,
            });
        };
        let microkernel = **microkernel;
        let partitioning = SwigluPartitioning::from_prepared(
            problem.space(),
            prepared.blueprint().partitioning(),
            problem.store,
        );
        let stage = problem.store.cube_stage(&partitioning.cube_box());
        let blueprint = SwigluBlueprint {
            microkernel,
            partitioning,
            width: prepared.output_shape().width_count,
            stage,
            composed: Some(prepared.blueprint().clone()),
        };
        Ok((blueprint, prepared.grid().clone()))
    }
}

impl SwigluRoutine<CubeMapMicrokernel> for CubeSwigluRoutine {
    fn dispatch<O: DestinationLaunch, Out>(
        &self,
        tensors: &SwigluTensors<Out>,
        binding: SwigluBinding<O::Operand>,
        blueprint: CubeSwigluRoutineBlueprint,
        grid: Grid,
    ) {
        let problem = tensors.problem();
        let composed = blueprint.composed.unwrap_or_else(|| {
            CompositionBlueprint::single(
                Scope::Cube,
                blueprint.partitioning.to_kernel(),
                MicrokernelNode::Map(MapMicrokernel::Cube {
                    microkernel: Box::new(blueprint.microkernel),
                    store: problem.store,
                }),
            )
        });
        let operands = KernelOperandsLaunch::one_input(binding.input.arg());
        let accum = ElemType::Float(FloatKind::F32);
        // SAFETY: every operand is bound through the launcher, and the output through `O`, which
        // mask the reads and writes of a tile the problem's edge cuts short, and the kernel
        // indexes no buffer but through its tiles; its shared memory is a packed store's stage,
        // each group writing its own run, encoded only once the cube has synced.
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

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// The floor prepares every setting of every problem on every device, plane instructions or
    /// none, a committed width or a range.
    #[test]
    fn the_floor_prepares_everywhere() {
        for hw in [
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::strix_halo(),
            devices::h100(),
            devices::cpu_12(),
        ] {
            for settings in CubeSwigluRoutine::settings(&hw) {
                for problem in problems() {
                    let prepared = CubeSwigluRoutine::prepare(&hw, &problem, &settings);
                    assert!(prepared.is_ok(), "{settings} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    /// A half binds at the widest width that divides it: a prime half one element wide, and a
    /// half of a prime number of pairs two wide.
    #[test]
    fn a_half_binds_at_the_widest_width_dividing_it() {
        let hw = devices::strix_halo();
        let width = |dim: usize| {
            let problem = SwigluRoutineProblem::dense(1, dim, F32);
            let (blueprint, _) =
                CubeSwigluRoutine::prepare(&hw, &problem, &CubeSwigluRoutineSettings::DEFAULT)
                    .expect("the floor prepares");
            blueprint.width
        };
        assert_eq!(width(111), 1);
        assert_eq!(width(1031 * 2), 2);
    }

    /// A half of no elements is split into no runs, so every setting declines it as a grid of no
    /// cubes rather than panicking: its microkernel plans it as one line.
    #[test]
    fn a_row_of_no_elements_launches_no_cubes() {
        for hw in [devices::strix_halo(), devices::cpu_12()] {
            let problem = SwigluRoutineProblem::dense(1, 0, F16);
            for settings in CubeSwigluRoutine::settings(&hw) {
                let declined = CubeSwigluRoutine::prepare(&hw, &problem, &settings).err();
                assert_eq!(declined, Some(Decline::NoCubes), "{settings}");
            }
        }
    }

    /// Rows past the cubes a grid's `x` spawns ride more groups a cube, whatever the setting
    /// targets: wgpu's `x` holds 65535 cubes, CUDA's `2³¹ - 1`.
    #[test]
    fn rows_past_the_grid_take_more_groups_a_cube() {
        let problem = SwigluRoutineProblem::dense(70_000, 128, F16);
        let groups = |hw: &Hardware| {
            let (_, grid) =
                CubeSwigluRoutine::prepare(hw, &problem, &CubeSwigluRoutineSettings::DEFAULT)
                    .expect("the floor prepares");
            grid.planes().count
        };
        assert_eq!(groups(&devices::wgpu_no_subgroups()), 2);
        assert_eq!(groups(&devices::h100()), 1);
    }

    /// A prompt's rows past the cubes a grid's `x` spawns, on a row wide enough to fill a cube's
    /// units with one group: the floor narrows its groups until enough of them fit a cube, so it
    /// still prepares, within the grid.
    #[test]
    fn rows_past_the_grid_of_a_wide_row_narrow_the_floors_groups() {
        let hw = devices::wgpu_no_subgroups();
        let problem = SwigluRoutineProblem::dense(70_000, 8192, F16);
        let (_, grid) =
            CubeSwigluRoutine::prepare(&hw, &problem, &CubeSwigluRoutineSettings::DEFAULT)
                .expect("the floor prepares past the grid's x");
        let cubes = grid.launch.cube_count;
        let most = hw.properties.hardware.max_cube_count;
        assert!(
            matches!(cubes, cubecl::CubeCount::Static(x, _, _) if x <= most.0),
            "{cubes:?} within {most:?}"
        );
    }

    /// Two settings that derive one launch prepare one blueprint, so a round keeps only the first:
    /// on a CPU's few units every 64- and 256-unit group is a group of its units.
    #[test]
    fn settings_deriving_one_launch_prepare_one_blueprint() {
        let hw = devices::cpu_12();
        let problem = SwigluRoutineProblem::dense(1, 8192, F32);
        let blueprint = |microkernel| {
            let settings = CubeSwigluRoutineSettings {
                microkernel,
                groups: NonZeroUsize::MIN,
            };
            CubeSwigluRoutine::prepare(&hw, &problem, &settings)
                .expect("the floor prepares")
                .0
        };
        assert_eq!(
            blueprint(CubeMapMicrokernelSettings::DEFAULT),
            blueprint(CubeMapMicrokernelSettings::SHORT_RUNS)
        );
    }

    /// The up half lies a half into its row, so a half whose width the widest read does not
    /// divide binds narrower, at the width that divides it, for both operands alike.
    #[test]
    fn the_up_half_binds_at_the_width_its_start_allows() {
        let hw = devices::strix_halo();
        let problem = SwigluRoutineProblem::dense(4, 1028, F16);
        let (blueprint, _) =
            CubeSwigluRoutine::prepare(&hw, &problem, &CubeSwigluRoutineSettings::DEFAULT)
                .expect("the floor prepares");
        assert_eq!(blueprint.width, 4);
    }

    /// Under a packed store a cube holds no more groups than its stage fits in the device's
    /// budget: a decode step's row stages in runs, and a prompt's rows take fewer groups a cube
    /// than the setting targets.
    #[test]
    fn a_packed_store_takes_the_groups_its_stage_fits() {
        use cubek_microkernel::row_store::RowStore;
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let hw = devices::rdna_range();
        for settings in CubeSwigluRoutine::settings(&hw) {
            for problem in [
                SwigluRoutineProblem::dense(1, 8192, F32).stored(store),
                SwigluRoutineProblem::dense(512, 2816, F16).stored(store),
            ] {
                let (blueprint, grid) = CubeSwigluRoutine::prepare(&hw, &problem, &settings)
                    .unwrap_or_else(|why| panic!("{settings}: {why:?}"));
                let stage = grid.planes().count
                    * blueprint.microkernel.run_element_count()
                    * problem.element.size();
                assert!(
                    stage <= hw.shared_memory_budget(),
                    "{settings}: {stage} bytes staged"
                );
            }
        }
    }

    /// A packed store's encoding meets through plane instructions, so on a device without them the
    /// gate declines it, though it runs a plain store there.
    #[test]
    fn an_encoding_store_needs_plane_instructions() {
        use cubek_microkernel::row_store::RowStore;
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let problem = SwigluRoutineProblem::dense(1, 8192, F32).stored(store);
        let declined = CubeSwigluRoutine::prepare(
            &devices::wgpu_no_subgroups(),
            &problem,
            &CubeSwigluRoutineSettings::DEFAULT,
        )
        .err();
        assert_eq!(declined, Some(Decline::PlanesUnavailable));
    }

    /// A decode step's `d_ff`, a prompt's rows, a prime half that binds one element at a time, a
    /// half one line past a power of two, a prime half longer than a group unrolls, and more rows
    /// than a grid's `x` holds cubes on wgpu and CUDA.
    fn problems() -> [SwigluRoutineProblem; 6] {
        [
            SwigluRoutineProblem::dense(1, 8192, F16),
            SwigluRoutineProblem::dense(512 * 4, 2816, F16),
            SwigluRoutineProblem::dense(3, 111, F32),
            SwigluRoutineProblem::dense(2, 1028, F32),
            SwigluRoutineProblem::dense(1, 5003, F32),
            SwigluRoutineProblem::dense(70_000, 128, F16),
        ]
    }
}
