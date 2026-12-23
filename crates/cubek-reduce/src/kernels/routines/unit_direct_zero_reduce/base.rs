use crate::kernels::{
    ReduceBinder, ReduceBlueprint, ReducePlanner, ReduceRoutineProblem, ReduceStagingShape,
    ReduceTensors, TILED_OPERAND_UNSUPPORTED,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Buffered, Decline, DestinationLaunch, StoredTileOperand, Vectorization,
};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MapMicrokernel, unit_composition_kernel,
};
use cubek_microkernel::zero::ZeroOperand;
use cubek_microkernel::zero::unit::{UnitDirectZeroMicrokernel, UnitDirectZeroMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;

/// A reduction's output zeroed, a unit per box of rows' cells: what a reduction that adds its
/// parts into the output starts from ([`HypercubeAtomicReduceRoutine`](crate::kernels::HypercubeAtomicReduceRoutine)).
#[derive(Debug, Clone, Copy, Default)]
pub struct UnitDirectZeroReduceRoutine;

/// The zero microkernel's setting, and how many planes each cube runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDirectZeroReduceSettings {
    pub microkernel: UnitDirectZeroMicrokernelSettings,
    pub plane_count: usize,
}

impl UnitDirectZeroReduceSettings {
    /// Planes per cube: four by default, falling back to one on narrow devices.
    pub const PLANE_COUNTS: [usize; 2] = [4, 1];
}

impl core::fmt::Display for UnitDirectZeroReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes={}", self.microkernel, self.plane_count)
    }
}

pub type UnitDirectZeroReduceBlueprint = ReduceBlueprint<UnitDirectZeroMicrokernel>;

impl Routine for UnitDirectZeroReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = UnitDirectZeroMicrokernel;
    type Settings = UnitDirectZeroReduceSettings;
    type Blueprint = UnitDirectZeroReduceBlueprint;
    type Partitioning = ();

    /// Four planes per cube by default, then one as fallback for narrow devices.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        ReducePlanner::each_microkernel_with(
            UnitDirectZeroMicrokernel::settings(hw),
            UnitDirectZeroReduceSettings::PLANE_COUNTS,
            |microkernel, plane_count| UnitDirectZeroReduceSettings {
                microkernel,
                plane_count,
            },
        )
    }

    fn vectorize(
        microkernel: &UnitDirectZeroMicrokernel,
        _partitioning: &(),
        vectorization: &mut Vectorization<ZeroOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Placed as the unit reduce places its owners, its lines laid as a reduction lays them, as
    /// wide as the output alone takes: each unit zeroes the cells of its rows.
    fn prepare(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        check_zero_admission(hw, problem)?;
        let microkernel = UnitDirectZeroMicrokernel::best(hw, &(), &settings.microkernel)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &(), &mut vectorization);
        let lane_count = ReducePlanner::plan_zero_lane_count(hw, problem, vectorization);
        let (partitioning, grid) =
            ReducePlanner::plan_unit_launch(hw, problem, lane_count, settings.plane_count)?;
        let composed =
            CompositionBlueprint::for_map(Scope::Unit, MapMicrokernel::UnitZero(microkernel));
        Ok((
            ReduceBlueprint {
                microkernel,
                partitioning,
                lane_count,
                composed,
            },
            grid,
        ))
    }

    fn estimate(
        problem: &ReduceRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint
            .microkernel
            .estimate(&(), &(), grid.planes(), estimate);
        let cube_boxes = (grid.launch.units_per_cube() as usize)
            .min(problem.row_box_count_at_lane_count(blueprint.lane_count))
            .max(1);
        let cube_rows = (cube_boxes * problem.box_row_count_at_lane_count(blueprint.lane_count))
            .min(problem.row_count())
            .max(1);
        let out_cells = cube_rows * problem.operation.written_per_row();
        let elem_size = problem.elements.out.size();
        estimate.staging = Some(CubeStaging::from(ReduceStagingShape {
            operation_count: 0.0,
            reads: Vec::new(),
            writes: vec![GlobalStream::new(
                (out_cells * elem_size) as u64,
                blueprint.lane_count.max(1) * elem_size,
            )],
            shared_read_bytes: 0,
            shared_write_bytes: 0,
            drain_atomic_count: 0,
        }));
    }
}

fn check_zero_admission(hw: &Hardware, problem: &ReduceRoutineProblem) -> Result<(), Decline> {
    if problem.out_layout.is_tiled {
        return Err(TILED_OPERAND_UNSUPPORTED);
    }
    ReducePlanner::check_numeric_buffer(hw, problem.elements.out)
}

impl UnitDirectZeroReduceRoutine {
    /// The output of `tensors` zeroed on `grid`, as `blueprint` states it: their input is never
    /// read.
    ///
    /// # Errors
    ///
    /// As [`ReduceBinder::bind_out`].
    pub fn launch<In>(
        tensors: &ReduceTensors<In>,
        blueprint: UnitDirectZeroReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let (launcher, out) = ReduceBinder::bind_out(tensors, &blueprint, &grid)?;
        let problem = tensors.problem();
        let out_elem = problem.elements.out;
        let composed = blueprint.composed;
        // SAFETY: the output is bound through the launcher, which masks the writes of a tile the
        // problem's edge cuts short, and the kernel indexes no buffer but through its tile; it
        // holds no shared memory.
        unsafe {
            unit_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                1,
                KernelOperandsLaunch::empty(),
                ComptimeOptionArgs::None,
                Buffered::arg((out, Write::Replace)),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                composed,
                [out_elem, out_elem, out_elem, out_elem],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{Reduction, unwritten_output, written_output, zeros};
    use cubecl::client::Client;
    use cubecl::zspace::Shape;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::{HostData, HostDataVec, ScopeChecker, Written};

    prepares_lacking_every_feature!(UnitDirectZeroReduceRoutine);
    names_its_setting!(UnitDirectZeroReduceRoutine, "default planes=4");
    estimates_its_microkernel!(UnitDirectZeroReduceRoutine, |_: &ReduceRoutineProblem| ());

    #[test]
    fn prepares_on_wgpu_no_subgroups() {
        let hw = devices::wgpu_no_subgroups();
        let problem = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        assert!(UnitDirectZeroReduceRoutine::prepare_first_served(&hw, &problem).is_ok());
    }

    #[test]
    fn offset_output_narrows_zero_lane_count() {
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[300, 16], 0, ReduceOperation::Sum);
        problem.out_layout.start_bytes = 4;
        let (blueprint, _) = UnitDirectZeroReduceRoutine::prepare_first_served(&hw, &problem)
            .expect("zero routine prepares offset output");
        assert_eq!(blueprint.lane_count, 1);
    }

    #[test]
    fn declines_tiled_output() {
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        problem.out_layout.is_tiled = true;
        let declined = UnitDirectZeroReduceRoutine::prepare_first_served(&hw, &problem)
            .expect_err("tiled output is declined");
        assert_eq!(declined, TILED_OPERAND_UNSUPPORTED);
    }

    #[test]
    fn declines_unsupported_output_element() {
        let mut hw = devices::m2_pro();
        let f16 = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16);
        devices::features(&mut hw).types.elem.remove(&f16);
        let mut problem = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        problem.elements.out = f16;
        assert!(matches!(
            UnitDirectZeroReduceRoutine::prepare_first_served(&hw, &problem),
            Err(Decline::Unserved { .. }
                | Decline::DeviceLacks { .. }
                | Decline::FormatUnserved { .. }
                | Decline::ShapeUnserved { .. }
                | Decline::InputUnserved { .. })
        ));
    }

    struct ZeroScopeChecker;

    impl ScopeChecker for ZeroScopeChecker {
        type Case = Reduction;

        fn launch(&self, client: &Client, reduction: &Reduction) -> Result<Vec<Written>, Decline> {
            let out = unwritten_output(client, reduction);
            let tensors = ReduceTensors::new(
                client,
                zeros(client, &reduction.shape),
                out.clone().binding(),
                reduction.axis,
                reduction.operation,
                reduction.elements(),
            )
            .expect("valid test tensors");
            let hw = Hardware::from_client(client);
            let (blueprint, grid) =
                UnitDirectZeroReduceRoutine::prepare_first_served(&hw, tensors.problem())?;
            UnitDirectZeroReduceRoutine::launch(&tensors, blueprint, grid)?;
            Ok(vec![written_output(out, reduction)])
        }

        fn reference(&self, reduction: &Reduction) -> Vec<HostData> {
            let out_shape = reduction.out_shape();
            vec![HostData::row_major(
                HostDataVec::F32(vec![0.0; out_shape.iter().product()]),
                Shape::from(out_shape),
            )]
        }

        fn tolerance(&self, _reduction: &Reduction) -> f32 {
            0.0
        }
    }

    #[test]
    fn zeroes_every_cell_of_the_output() {
        ZeroScopeChecker.check([Reduction {
            shape: vec![5, 300, 7],
            axis: 1,
            operation: ReduceOperation::Sum,
        }]);
    }
}
