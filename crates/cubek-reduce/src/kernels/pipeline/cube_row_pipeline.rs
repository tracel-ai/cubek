//! Cube-scope co-partitioned row-pipeline routine and settings: [`CubeRowPipelineSettings`].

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
use cubecl::tile::space::{ComputeScope, UnitShare};
use cubecl::tile::{Carrier, Launcher, Levels, Monoid, Partitioning};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};

/// Settings for the cube-scope co-partitioned row-pipeline routine (one cube per row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRowPipelineSettings {
    /// Where each cube keeps its row's input values between stages.
    pub residency: RowResidency,
    /// Per-unit register cache capacity when `residency` is [`RowResidency::Registers`].
    pub vectors_per_unit_count: usize,
    /// Number of planes cooperating inside each cube.
    pub planes_per_cube_count: usize,
}

/// Prepared blueprint for [`CubeRowPipelineRoutine`].
#[derive(Debug, Clone)]
pub(crate) struct CubeRowPipelineBlueprint {
    pub partitioning: Partitioning,
    pub residency: RowResidency,
    pub register_capacity: usize,
    pub planes_per_cube: usize,
    pub smem_row_capacity: usize,
}

/// Cube-scope co-partitioned row-pipeline routine (one cube cooperatively owns one full row).
pub(crate) struct CubeRowPipelineRoutine;

impl CubeRowPipelineRoutine {
    pub(crate) const OWNER_SCOPE: ComputeScope = ComputeScope::Cube;

    /// Prepare a cube-scope launch for `problem` on `hw` at `settings`.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &RowPipelineProblem,
        settings: &CubeRowPipelineSettings,
    ) -> Result<(CubeRowPipelineBlueprint, Grid), Decline> {
        problem.validate()?;
        let plane_width = hw.plane_dim()?;
        let plane_lanes = plane_width as usize;
        if plane_lanes <= 1 {
            return Err(Decline::Unserved {
                why: "cube row pipeline requires a device with multi-lane planes",
            });
        }
        let planes = settings.planes_per_cube_count;
        if planes == 0 || planes > plane_lanes {
            return Err(Decline::Unserved {
                why: "cube row pipeline plane count must be between 1 and the device plane width",
            });
        }
        let cube_units = plane_lanes.saturating_mul(planes);
        let row_len = problem.row_len();
        let scratch_bytes = smem_bytes(planes, problem.elements.accumulator);
        let budget = hw.shared_memory_budget();
        if budget == 0 || scratch_bytes > budget {
            return Err(Decline::Unserved {
                why: "cube row pipeline inter-plane scratch exceeds device shared memory budget",
            });
        }

        let (register_capacity, smem_row_cap, shared_memory) = match settings.residency {
            RowResidency::Registers => {
                let per_unit = row_len.div_ceil(cube_units);
                let cap = check_register_capacity(per_unit, settings.vectors_per_unit_count)?;
                (cap, 1, scratch_bytes)
            }
            RowResidency::SharedMemory => {
                let row_cap = smem_row_capacity(row_len);
                let total_bytes =
                    scratch_bytes.saturating_add(smem_bytes(row_cap, problem.elements.accumulator));
                if total_bytes > budget {
                    return Err(Decline::Unserved {
                        why: "cube row pipeline shared-memory cache exceeds device shared memory budget",
                    });
                }
                (1, row_cap, total_bytes)
            }
            RowResidency::ReRead => (1, 1, scratch_bytes),
        };

        let levels = Levels::leaf(&[(BATCH, 1)]).cubes(&[BATCH]).build();
        let cube = CubeResources {
            plane_width: cube_units as u32,
            shared_memory,
        };
        let (partitioning, grid) = placed(hw, row_space(problem), levels, cube)?;
        Ok((
            CubeRowPipelineBlueprint {
                partitioning,
                residency: settings.residency,
                register_capacity,
                planes_per_cube: planes,
                smem_row_capacity: smem_row_cap,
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
        blueprint: &CubeRowPipelineBlueprint,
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
            cube_row_pipeline_kernel::launch_unchecked::<P, I, O>(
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
                blueprint.planes_per_cube,
                blueprint.smem_row_capacity,
                elements,
            );
        }
    }
}

/// Reduce `local_acc` across every unit of the cube into one finalized broadcast scalar.
#[cube]
fn cube_reduce_scalar<Acc: Float>(
    local_acc: Acc,
    scratch: &mut Shared<[Acc]>,
    row_len: usize,
    #[comptime] planes_per_cube: usize,
    #[comptime] op: ReduceOperation,
) -> Acc {
    let plane_val = Acc::across(
        local_acc,
        comptime!(UnitShare::Plane),
        comptime!(op.monoid()),
    );
    if comptime!(planes_per_cube == 1) {
        finalize_operation::<Acc>(plane_val, row_len, op)
    } else {
        let lane = UNIT_POS_PLANE as usize;
        let plane_idx = (UNIT_POS as usize) / (PLANE_DIM as usize);
        if lane == 0usize {
            scratch[plane_idx] = plane_val;
        }
        sync_cube();
        if plane_idx == 0usize {
            let mut v = Monoid::identity::<Acc>(comptime!(op.monoid()));
            if lane < comptime!(planes_per_cube) {
                v = scratch[lane];
            }
            let joined = Acc::across(v, comptime!(UnitShare::Plane), comptime!(op.monoid()));
            if lane == 0usize {
                scratch[0usize] = joined;
            }
        }
        sync_cube();
        let out = finalize_operation::<Acc>(scratch[0usize], row_len, op);
        sync_cube();
        out
    }
}

#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "elements are defined dynamically at launch and comptime stage loops index Vec metadata"
)]
#[cube(launch_unchecked)]
fn cube_row_pipeline_kernel<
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
    #[comptime] planes_per_cube: usize,
    #[comptime] smem_row_cap: usize,
    #[define(In, Acc, Out)] _elements: [ElemType; 3],
) {
    let input = I::tile::<In>(input, &partitioning);
    let dest = O::serve::<Out, Const<1>>(out, &partitioning);
    let out_tile = dest.tile();
    let program = P::serve::<Acc>(program_arg);
    let stage_count = comptime!(operations.len());
    let unit = UNIT_POS as usize;
    let cube_dim = CUBE_DIM as usize;
    let mut scratch = Shared::<[Acc]>::new_slice(comptime!(planes_per_cube));

    match comptime!(residency) {
        RowResidency::Registers => {
            for cube in &partitioning {
                let outer = cube.origin(comptime!(BATCH));
                let in_row = input.at(&cube);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut cache = Array::<Acc>::new(comptime!(reg_capacity));
                let mut step = 0usize;
                let mut col = unit;
                while col < row_len {
                    cache[step] = Acc::cast_from(in_view.read(col).extract(0usize));
                    col += cube_dim;
                    step += 1usize;
                }
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut s = 0usize;
                    let mut c = unit;
                    while c < row_len {
                        let prepared =
                            P::prepare_stage::<Acc>(&program, stage, outer, c, cache[s], &reduced);
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += cube_dim;
                        s += 1usize;
                    }
                    reduced[stage] =
                        cube_reduce_scalar::<Acc>(acc, &mut scratch, row_len, planes_per_cube, op);
                }
                let mut out_row = out_tile.at(&cube);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut s = 0usize;
                let mut c = unit;
                while c < row_len {
                    let val = P::finish_cell::<Acc>(&program, outer, c, cache[s], &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += cube_dim;
                    s += 1usize;
                }
            }
        }
        RowResidency::SharedMemory => {
            let mut row_smem = Shared::<[Acc]>::new_slice(comptime!(smem_row_cap));
            for cube in &partitioning {
                let outer = cube.origin(comptime!(BATCH));
                let in_row = input.at(&cube);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut col = unit;
                while col < row_len {
                    row_smem[col] = Acc::cast_from(in_view.read(col).extract(0usize));
                    col += cube_dim;
                }
                sync_cube();
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut c = unit;
                    while c < row_len {
                        let prepared = P::prepare_stage::<Acc>(
                            &program,
                            stage,
                            outer,
                            c,
                            row_smem[c],
                            &reduced,
                        );
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += cube_dim;
                    }
                    reduced[stage] =
                        cube_reduce_scalar::<Acc>(acc, &mut scratch, row_len, planes_per_cube, op);
                }
                let mut out_row = out_tile.at(&cube);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut c = unit;
                while c < row_len {
                    let val = P::finish_cell::<Acc>(&program, outer, c, row_smem[c], &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += cube_dim;
                }
                sync_cube();
            }
        }
        RowResidency::ReRead => {
            for cube in &partitioning {
                let outer = cube.origin(comptime!(BATCH));
                let in_row = input.at(&cube);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut c = unit;
                    while c < row_len {
                        let x = Acc::cast_from(in_view.read(c).extract(0usize));
                        let prepared =
                            P::prepare_stage::<Acc>(&program, stage, outer, c, x, &reduced);
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += cube_dim;
                    }
                    reduced[stage] =
                        cube_reduce_scalar::<Acc>(acc, &mut scratch, row_len, planes_per_cube, op);
                }
                let mut out_row = out_tile.at(&cube);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut c = unit;
                while c < row_len {
                    let x = Acc::cast_from(in_view.read(c).extract(0usize));
                    let val = P::finish_cell::<Acc>(&program, outer, c, x, &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += cube_dim;
                }
            }
        }
    }

    dest.finish();
}
