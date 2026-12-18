use crate::kernels::space;
use crate::kernels::{PoolBinding, PoolRoutine, PoolRoutineProblem, PoolTensors};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::Partitioning;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Buffered, Decline, DestinationLaunch, StoredTileOperand, Vectorization,
};
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode, ReduceMicrokernel,
    cube_composition_kernel,
};
use cubek_microkernel::window_reduce::cube::{
    CubeWindowReduceMicrokernel, CubeWindowReduceMicrokernelSettings,
};
use cubek_microkernel::window_reduce::{WindowReduceCubeSpace, WindowReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;

const UNEXPECTED_MICROKERNEL: &str = "max pool prepared an unexpected microkernel node";

/// Every cube a box of output rows and columns, walking its channels a block at a time, each
/// block's windows read from the input where it lies and reduced to their largest tap.
///
/// Every device runs it: it holds no shared memory.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubeMaxPoolRoutine;

/// How a cube covers its box: its planes, each walking rows, each unit taking columns and a run
/// of channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMaxPoolRoutineSettings {
    pub microkernel: CubeWindowReduceMicrokernelSettings,
    pub planes: usize,
    pub rows_per_plane: usize,
    pub cols_per_unit: usize,
}

impl CubeMaxPoolRoutineSettings {
    /// `planes` a cube, each walking `rows_per_plane` rows, each unit `cols_per_unit` columns.
    pub const fn new(planes: usize, rows_per_plane: usize, cols_per_unit: usize) -> Self {
        Self {
            microkernel: CubeWindowReduceMicrokernelSettings,
            planes,
            rows_per_plane,
            cols_per_unit,
        }
    }
}

impl core::fmt::Display for CubeMaxPoolRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} planes={} rows={} cols={}",
            self.microkernel, self.planes, self.rows_per_plane, self.cols_per_unit
        )
    }
}

/// What a launch of [`CubeMaxPoolRoutine`] compiles.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeMaxPoolRoutineBlueprint {
    pub microkernel: CubeWindowReduceMicrokernel,
    pub partitioning: Partitioning,
    /// The width both operands bind at.
    pub width: usize,
    /// Whether some tap reads past the input, so the gather masks its reads.
    pub checked: bool,
}

impl Routine for CubeMaxPoolRoutine {
    type Problem = PoolRoutineProblem;
    type Microkernel = CubeWindowReduceMicrokernel;
    type Settings = CubeMaxPoolRoutineSettings;
    type Blueprint = CubeMaxPoolRoutineBlueprint;
    type Partitioning = Partitioning;

    /// Four planes of two rows a cube by default, then eight and sixteen planes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeWindowReduceMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|microkernel| {
                [4, 8, 16].map(|planes| CubeMaxPoolRoutineSettings {
                    microkernel,
                    ..CubeMaxPoolRoutineSettings::new(planes, 2, 1)
                })
            })
            .collect()
    }

    /// Its own code reads nothing: every access is its microkernel's, over a unit's channel run.
    fn vectorize(
        microkernel: &CubeWindowReduceMicrokernel,
        partitioning: &Partitioning,
        vectorization: &mut Vectorization<WindowReduceOperand>,
    ) {
        let cube_space = WindowReduceCubeSpace {
            channel_count: partitioning.leaf().extent(space::CHANNEL),
        };
        microkernel.vectorize(&cube_space, vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &PoolRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let scope_settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.planes).unwrap_or(u32::MAX),
            rows_per_plane_count: Some(settings.rows_per_plane),
            cols_per_unit_count: Some(settings.cols_per_unit),
            ..CubeCompositionSettings::DEFAULT
        });
        let prepared = problem.prepare_composed(hw, scope_settings)?;
        let Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeWindow(microkernel))) =
            prepared.blueprint().node_at(0)
        else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_MICROKERNEL,
                cause: None,
            });
        };
        let blueprint = CubeMaxPoolRoutineBlueprint {
            microkernel: *microkernel,
            partitioning: prepared.blueprint().partitioning.clone(),
            width: prepared.output_shape().width_count,
            checked: !problem.taps_in_bounds(),
        };
        Ok((blueprint, prepared.grid().clone()))
    }

    fn estimate(
        _problem: &PoolRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let cube_space = WindowReduceCubeSpace {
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

impl PoolRoutine for CubeMaxPoolRoutine {
    fn bind(
        &self,
        tensors: &PoolTensors,
        blueprint: &CubeMaxPoolRoutineBlueprint,
        grid: &Grid,
    ) -> Result<PoolBinding, Decline> {
        tensors.bind(
            &blueprint.partitioning,
            blueprint.width,
            blueprint.checked,
            grid,
        )
    }

    fn dispatch(
        &self,
        tensors: &PoolTensors,
        binding: PoolBinding,
        blueprint: CubeMaxPoolRoutineBlueprint,
        grid: Grid,
    ) {
        let element = tensors.problem().element;
        let composed = CompositionBlueprint::single(
            Scope::Cube,
            blueprint.partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeWindow(blueprint.microkernel)),
        );
        let operands = KernelOperandsLaunch::one_input(binding.input.arg());
        // SAFETY: both tensors are bound through `binding.launcher`, masking out-of-bounds reads
        // when `blueprint.checked` and overhanging writes on the output; the kernel indexes no
        // buffer outside its tiles and holds no shared memory.
        unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.width,
                operands,
                ComptimeOptionArgs::None,
                Buffered::arg((binding.output, Write::Replace)),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [element, element, element, element],
            );
        }
    }
}
