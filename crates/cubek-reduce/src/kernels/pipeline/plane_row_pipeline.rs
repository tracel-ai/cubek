//! Plane-scope co-partitioned row-pipeline routine and settings: [`PlaneRowPipelineSettings`].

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
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder, UnitShare};
use cubecl::tile::{Carrier, Launcher, Levels, Monoid, Partitioning};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};

/// Settings for the plane-scope co-partitioned row-pipeline routine (one plane per row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRowPipelineSettings {
    /// Where each plane keeps its row's input values between stages.
    pub residency: RowResidency,
    /// Per-lane register cache capacity when `residency` is [`RowResidency::Registers`].
    pub vectors_per_unit_count: usize,
    /// Number of planes grouped into each cube along the outer dimension.
    pub planes_per_cube_count: usize,
}

/// Prepared blueprint for [`PlaneRowPipelineRoutine`].
#[derive(Debug, Clone)]
pub(crate) struct PlaneRowPipelineBlueprint {
    pub partitioning: Partitioning,
    pub residency: RowResidency,
    pub register_capacity: usize,
    pub smem_row_capacity: usize,
    pub smem_total_slots: usize,
}

/// Plane-scope co-partitioned row-pipeline routine (one plane cooperatively owns one full row).
pub(crate) struct PlaneRowPipelineRoutine;

impl PlaneRowPipelineRoutine {
    pub(crate) const OWNER_SCOPE: ComputeScope = ComputeScope::Plane;

    /// Prepare a plane-scope launch for `problem` on `hw` at `settings`.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &RowPipelineProblem,
        settings: &PlaneRowPipelineSettings,
    ) -> Result<(PlaneRowPipelineBlueprint, Grid), Decline> {
        problem.validate()?;
        let plane_width = hw.plane_dim()?;
        if plane_width <= 1 {
            return Err(Decline::Unserved {
                why: "plane row pipeline requires a device with multi-lane planes",
            });
        }
        if settings.planes_per_cube_count == 0 {
            return Err(Decline::Unserved {
                why: "plane row pipeline requires at least one plane per cube",
            });
        }
        let plane_lanes = plane_width as usize;
        let row_len = problem.row_len();

        let (register_capacity, smem_row_cap, smem_total_slots, shared_memory) = match settings
            .residency
        {
            RowResidency::Registers => {
                let per_lane = row_len.div_ceil(plane_lanes);
                let cap = check_register_capacity(per_lane, settings.vectors_per_unit_count)?;
                (cap, 1, 1, 0)
            }
            RowResidency::SharedMemory => {
                let row_cap = smem_row_capacity(row_len);
                let total_slots = settings.planes_per_cube_count.saturating_mul(row_cap);
                let bytes = smem_bytes(total_slots, problem.elements.accumulator);
                let budget = hw.shared_memory_budget();
                if budget == 0 || bytes > budget {
                    return Err(Decline::Unserved {
                        why: "plane row pipeline shared-memory cache exceeds device shared memory budget",
                    });
                }
                (1, row_cap, total_slots, bytes)
            }
            RowResidency::ReRead => (1, 1, 1, 0),
        };

        let levels = Levels::leaf(&[(BATCH, 1)])
            .launch_planes(
                &[BATCH],
                PlaneOrder::new(
                    &[(BATCH, settings.planes_per_cube_count)],
                    CubeOrder::RowMajor,
                ),
            )
            .build();
        let cube = CubeResources {
            plane_width,
            shared_memory,
        };
        let (partitioning, grid) = placed(hw, row_space(problem), levels, cube)?;
        Ok((
            PlaneRowPipelineBlueprint {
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
        blueprint: &PlaneRowPipelineBlueprint,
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
            plane_row_pipeline_kernel::launch_unchecked::<P, I, O>(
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
fn plane_row_pipeline_kernel<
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
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;

    match comptime!(residency) {
        RowResidency::Registers => {
            for plane in &partitioning {
                let outer = plane.origin(comptime!(BATCH));
                let in_row = input.at(&plane);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut cache = Array::<Acc>::new(comptime!(reg_capacity));
                let mut step = 0usize;
                let mut col = lane;
                while col < row_len {
                    cache[step] = Acc::cast_from(in_view.read(col).extract(0usize));
                    col += plane_dim;
                    step += 1usize;
                }
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut s = 0usize;
                    let mut c = lane;
                    while c < row_len {
                        let prepared =
                            P::prepare_stage::<Acc>(&program, stage, outer, c, cache[s], &reduced);
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += plane_dim;
                        s += 1usize;
                    }
                    let joined =
                        Acc::across(acc, comptime!(UnitShare::Plane), comptime!(op.monoid()));
                    reduced[stage] = finalize_operation::<Acc>(joined, row_len, op);
                }
                let mut out_row = out_tile.at(&plane);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut s = 0usize;
                let mut c = lane;
                while c < row_len {
                    let val = P::finish_cell::<Acc>(&program, outer, c, cache[s], &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += plane_dim;
                    s += 1usize;
                }
            }
        }
        RowResidency::SharedMemory => {
            let mut smem = Shared::<[Acc]>::new_slice(comptime!(smem_total_slots));
            let base = (PLANE_POS as usize) * comptime!(smem_row_cap);
            for plane in &partitioning {
                let outer = plane.origin(comptime!(BATCH));
                let in_row = input.at(&plane);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut col = lane;
                while col < row_len {
                    smem[base + col] = Acc::cast_from(in_view.read(col).extract(0usize));
                    col += plane_dim;
                }
                sync_plane();
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut c = lane;
                    while c < row_len {
                        let prepared = P::prepare_stage::<Acc>(
                            &program,
                            stage,
                            outer,
                            c,
                            smem[base + c],
                            &reduced,
                        );
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += plane_dim;
                    }
                    let joined =
                        Acc::across(acc, comptime!(UnitShare::Plane), comptime!(op.monoid()));
                    reduced[stage] = finalize_operation::<Acc>(joined, row_len, op);
                }
                let mut out_row = out_tile.at(&plane);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut c = lane;
                while c < row_len {
                    let val = P::finish_cell::<Acc>(&program, outer, c, smem[base + c], &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += plane_dim;
                }
                sync_plane();
            }
        }
        RowResidency::ReRead => {
            for plane in &partitioning {
                let outer = plane.origin(comptime!(BATCH));
                let in_row = input.at(&plane);
                let in_view = in_row.flat::<In, Const<1>>();
                let mut reduced = Array::<Acc>::new(comptime!(stage_count));
                #[unroll]
                for stage in 0..comptime!(stage_count) {
                    let op = comptime!(operations[stage]);
                    let mut acc = Monoid::identity::<Acc>(comptime!(op.monoid()));
                    let mut c = lane;
                    while c < row_len {
                        let x = Acc::cast_from(in_view.read(c).extract(0usize));
                        let prepared =
                            P::prepare_stage::<Acc>(&program, stage, outer, c, x, &reduced);
                        let mapped = map_for_operation::<Acc>(prepared, op);
                        acc = comptime!(op.monoid()).combine::<Acc>(acc, mapped);
                        c += plane_dim;
                    }
                    let joined =
                        Acc::across(acc, comptime!(UnitShare::Plane), comptime!(op.monoid()));
                    reduced[stage] = finalize_operation::<Acc>(joined, row_len, op);
                }
                let mut out_row = out_tile.at(&plane);
                let mut out_view = out_row.flat_mut::<Out, Const<1>>();
                let mut c = lane;
                while c < row_len {
                    let x = Acc::cast_from(in_view.read(c).extract(0usize));
                    let val = P::finish_cell::<Acc>(&program, outer, c, x, &reduced);
                    out_view.write(c, Vector::new(Out::cast_from(val)));
                    c += plane_dim;
                }
            }
        }
    }

    dest.finish();
}
