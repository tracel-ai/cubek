//! Unit-scope co-partitioned row-pipeline routine and settings: [`UnitRowPipelineSettings`].

use crate::kernels::BATCH;
use crate::kernels::pipeline::helpers::{
    check_register_capacity, finalize_operation, map_for_operation, row_space, smem_bytes,
    smem_row_capacity,
};
use crate::kernels::pipeline::{RowPipelineProblem, RowResidency, RowStageProgram};
use crate::kernels::placed;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::launch::{
    Decline, Destination, DestinationLaunch, ServedDestination, ServedDestinationExpand,
    TileOperand,
};
use cubecl::tile::space::{ComputeScope, UnitCube};
use cubecl::tile::{Launcher, Levels, Monoid, Partitioning};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};

/// Settings for the unit-scope co-partitioned row-pipeline routine (one unit per row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRowPipelineSettings {
    /// Where each unit keeps its row's input values between stages.
    pub residency: RowResidency,
    /// Per-unit register cache capacity when `residency` is [`RowResidency::Registers`].
    pub vectors_per_unit_count: usize,
}

impl UnitRowPipelineSettings {
    /// Unconditional non-declining floor settings: one unit per row re-reading its inputs.
    pub const FLOOR: Self = Self {
        residency: RowResidency::ReRead,
        vectors_per_unit_count: 1,
    };
}

/// Prepared blueprint for [`UnitRowPipelineRoutine`].
#[derive(Debug, Clone)]
pub(crate) struct UnitRowPipelineBlueprint {
    pub partitioning: Partitioning,
    pub residency: RowResidency,
    pub register_capacity: usize,
    pub smem_row_capacity: usize,
    pub smem_total_slots: usize,
}

/// Unit-scope co-partitioned row-pipeline routine (one unit owns one full row).
pub(crate) struct UnitRowPipelineRoutine;

impl UnitRowPipelineRoutine {
    pub(crate) const OWNER_SCOPE: ComputeScope = ComputeScope::Unit;

    /// Prepare a unit-scope launch for `problem` on `hw` at `settings`.
    ///
    /// With [`RowResidency::ReRead`] and valid `problem`, this routine serves every hardware
    /// target without requiring plane operations or shared memory.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &RowPipelineProblem,
        settings: &UnitRowPipelineSettings,
    ) -> Result<(UnitRowPipelineBlueprint, Grid), Decline> {
        problem.validate()?;
        let row_len = problem.row_len();
        let plane_width = hw.dispatch_plane_size();
        let plane_count = if hw.plane_dim().is_ok() {
            4usize
        } else {
            1usize
        };
        let cube_units = (plane_width as usize).saturating_mul(plane_count);

        let (register_capacity, smem_row_cap, smem_total_slots, shared_memory) = match settings
            .residency
        {
            RowResidency::Registers => {
                let cap = check_register_capacity(row_len, settings.vectors_per_unit_count)?;
                (cap, 1, 1, 0)
            }
            RowResidency::SharedMemory => {
                let row_cap = smem_row_capacity(row_len);
                let total_slots = cube_units.saturating_mul(row_cap);
                let bytes = smem_bytes(total_slots, problem.elements.accumulator);
                let budget = hw.shared_memory_budget();
                if budget == 0 || bytes > budget {
                    return Err(Decline::Unserved {
                        why: "unit row pipeline shared-memory cache exceeds device shared memory budget",
                    });
                }
                (1, row_cap, total_slots, bytes)
            }
            RowResidency::ReRead => (1, 1, 1, 0),
        };

        let unit_cube = UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count,
        };
        let levels = Levels::leaf(&[(BATCH, 1)])
            .launch_units(&[BATCH], unit_cube)
            .build();
        let cube = CubeResources {
            plane_width,
            shared_memory,
        };
        let (partitioning, grid) = placed(hw, row_space(problem), levels, cube)?;
        Ok((
            UnitRowPipelineBlueprint {
                partitioning,
                residency: settings.residency,
                register_capacity,
                smem_row_capacity: smem_row_cap,
                smem_total_slots,
            },
            grid,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch<
        P: crate::kernels::pipeline::RowStageProgramLaunch,
        I: TileOperand,
        O: DestinationLaunch,
    >(
        client: &Client,
        launcher: &Launcher,
        grid: &Grid,
        problem: &RowPipelineProblem,
        blueprint: &UnitRowPipelineBlueprint,
        input: <I::Arg as LaunchArg>::RuntimeArg,
        out: O::Operand,
        program: P::Operand,
    ) {
        let elements = [
            problem.elements.input,
            problem.elements.accumulator,
            problem.elements.out,
        ];
        unsafe {
            unit_row_pipeline_kernel::launch_unchecked::<P, I, O>(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                input,
                O::arg(out),
                P::into_arg(program),
                launcher.partitioning_arg(),
                problem.row_len(),
                problem.operations.clone(),
                blueprint.residency,
                blueprint.register_capacity,
                blueprint.smem_row_capacity,
                blueprint.smem_total_slots,
                elements,
            );
        }
    }
}

#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "elements are defined dynamically at launch and comptime stage loops index Vec metadata"
)]
#[cube(launch_unchecked)]
fn unit_row_pipeline_kernel<
    In: Numeric,
    Acc: Float,
    Out: Float,
    P: RowStageProgram,
    I: TileOperand,
    O: Destination,
>(
    input: &I::Arg,
    out: &mut O::Arg<Out>,
    program_arg: &mut P::Arg<Acc>,
    partitioning: Partitioning,
    row_len: usize,
    #[comptime] operations: Vec<ReduceOperation>,
    #[comptime] residency: RowResidency,
    #[comptime] reg_capacity: usize,
    #[comptime] smem_row_cap: usize,
    #[comptime] smem_total_slots: usize,
    #[define(In, Acc, Out)] _elements: [ElemType; 3],
) {
    let input = I::tile::<In>(input, &partitioning);
    let dest = O::serve::<Out, Const<1>>(out, &partitioning);
    let out_tile = dest.tile();
    let program = P::serve::<Acc>(program_arg);
    let stage_count = comptime!(operations.len());

    match comptime!(residency) {
        RowResidency::Registers => {
            for unit in &partitioning {
                let outer = unit.origin(comptime!(BATCH));
                let in_row = input.at(&unit);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut cache = Array::<Acc>::new(comptime!(reg_capacity));
                for col in 0..row_len {
                    cache[col] = Acc::cast_from(in_view.read(col).extract(0usize));
                }
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    for col in 0..row_len {
                        let prepared = P::prepare_stage::<Acc>(
                            &program, stage, outer, col, cache[col], &reduced,
                        );
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                    }
                    reduced[stage] = finalize_operation::<Acc>(acc, row_len, op);
                }
                let mut out_row = out_tile.at(&unit);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                for col in 0..row_len {
                    let val = P::finish_cell::<Acc>(&program, outer, col, cache[col], &reduced);
                    out_view.write(col, Vector::new(Out::cast_from(val)));
                }
            }
        }
        RowResidency::SharedMemory => {
            let mut smem = Shared::<[Acc]>::new_slice(comptime!(smem_total_slots));
            let base = (UNIT_POS as usize) * comptime!(smem_row_cap);
            for unit in &partitioning {
                let outer = unit.origin(comptime!(BATCH));
                let in_row = input.at(&unit);
                let in_view = in_row.flat::<In, Const<1>>();
                for col in 0..row_len {
                    smem[base + col] = Acc::cast_from(in_view.read(col).extract(0usize));
                }
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    for col in 0..row_len {
                        let prepared = P::prepare_stage::<Acc>(
                            &program,
                            stage,
                            outer,
                            col,
                            smem[base + col],
                            &reduced,
                        );
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                    }
                    reduced[stage] = finalize_operation::<Acc>(acc, row_len, op);
                }
                let mut out_row = out_tile.at(&unit);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                for col in 0..row_len {
                    let val =
                        P::finish_cell::<Acc>(&program, outer, col, smem[base + col], &reduced);
                    out_view.write(col, Vector::new(Out::cast_from(val)));
                }
            }
        }
        RowResidency::ReRead => {
            for unit in &partitioning {
                let outer = unit.origin(comptime!(BATCH));
                let in_row = input.at(&unit);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    for col in 0..row_len {
                        let x = Acc::cast_from(in_view.read(col).extract(0usize));
                        let prepared =
                            P::prepare_stage::<Acc>(&program, stage, outer, col, x, &reduced);
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                    }
                    reduced[stage] = finalize_operation::<Acc>(acc, row_len, op);
                }
                let mut out_row = out_tile.at(&unit);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                for col in 0..row_len {
                    let x = Acc::cast_from(in_view.read(col).extract(0usize));
                    let val = P::finish_cell::<Acc>(&program, outer, col, x, &reduced);
                    out_view.write(col, Vector::new(Out::cast_from(val)));
                }
            }
        }
    }

    dest.finish();
}
