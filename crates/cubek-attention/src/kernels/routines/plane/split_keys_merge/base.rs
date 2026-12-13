use super::kernel::plane_split_keys_merge_kernel;
use crate::kernels::{
    AttentionBinder, AttentionRoutineProblem, AttentionTensors, AttentionWorkspaceArgs,
};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill};
use cubecl::tile::stage::Pipelining;
use cubecl::tune::Work;
use cubecl::{self as cubecl, prelude::*};
use cubek_microkernel::split_keys_merge::hypercube::HypercubeMergeShape;
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubeFootprint, CubeStaging, GlobalStream, KernelEstimate, UnitWork,
};
use cubek_std::routine::LaunchSettings;

/// The split-keys merge: a cube of one plane for every query, at `(q, kv · group + g, b)`, merging
/// the slots a partial attention routine left for the query
/// ([`PartialAttentionRoutine`](crate::kernels::PartialAttentionRoutine)) into the output, and
/// into its logsumexp where the tensors ask for it.
///
/// Every query is merged at once, and no cube waits on another. What a prepared attention launches
/// after the partial routine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneSplitKeysMergeRoutine;

/// What the merge compiles and launches: how the slots lie, the width their outputs' lines are
/// stored at, and its grid.
#[derive(Debug, Clone)]
pub struct PlaneSplitKeysMergeBlueprint {
    pub merge: HypercubeMergeShape,
    pub slot_width: usize,
    pub launch: LaunchSettings,
}

impl PlaneSplitKeysMergeRoutine {
    /// The merge of `problem`'s slots, laid out as `merge` says, their outputs' lines
    /// `slot_width` elements wide.
    ///
    /// # Errors
    ///
    /// A cube or a grid the device cannot spawn.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        merge: HypercubeMergeShape,
        slot_width: usize,
    ) -> Result<PlaneSplitKeysMergeBlueprint, Decline> {
        let launch = LaunchSettings {
            cube_dim: CubeDim::new_1d(merge.slots.units as u32),
            cube_count: CubeCount::new_3d(
                problem.query_count as u32,
                (problem.kv_head_count * problem.group_count) as u32,
                problem.batch_count as u32,
            ),
            vectors: (),
        }
        .validate(hw)?;
        Ok(PlaneSplitKeysMergeBlueprint {
            merge,
            slot_width,
            launch,
        })
    }

    /// The estimate of the merge launch `blueprint` prepares for `problem`: one plane per query
    /// reading every split's partial (`value_dim_count` elements plus max and sum) and writing the
    /// normalized output row.
    pub fn estimate(
        &self,
        problem: &AttentionRoutineProblem,
        blueprint: &PlaneSplitKeysMergeBlueprint,
    ) -> KernelEstimate {
        let item = problem.work_item();
        let splits = blueprint.merge.slots.splits as u64;
        let val_dim = blueprint.merge.slots.val_dim as u64;
        let sum_size = item.sum.size() as u64;
        let out_size = item.elements.out.size() as u64;
        let cubes = (problem.query_count
            * problem.kv_head_count
            * problem.group_count
            * problem.batch_count) as u64;
        let read_bytes = splits * (val_dim + 2) * sum_size;
        let write_bytes = val_dim * out_size;
        let ops = (splits * (2 * val_dim + 4)) as f64;
        KernelEstimate {
            cubes: Some(cubes),
            cube: CubeFootprint {
                units: blueprint.merge.slots.units as u32,
                shared_memory: 0,
            },
            staging: Some(CubeStaging {
                shared_reads: 0,
                shared_writes: 0,
                operations: ops,
                reads: vec![GlobalStream {
                    bytes: read_bytes,
                    run_bytes: (val_dim * sum_size) as usize,
                }],
                writes: vec![GlobalStream {
                    bytes: write_bytes,
                    run_bytes: write_bytes as usize,
                }],
                stages: splits.max(1),
                slot_count: 1,
                pipelining: Pipelining::SINGLE,
                engine: CopyEngine::Units,
                fill: MoveFill::AsStored,
                drain_atomics: 0,
            }),
            work: Some(UnitWork {
                instruction: ArithmeticInstruction::Vector,
                registers: ((val_dim / blueprint.merge.slots.units.max(1) as u64) * 2 + 8) as u32,
            }),
            demand: Some(Work {
                bytes: (cubes * (read_bytes + write_bytes)) as usize,
                compute_ops: (cubes as f64 * ops) as usize,
            }),
        }
    }

    /// Every query's partials in `args` merged into `tensors`' output, and into its logsumexp
    /// where the tensors ask for it.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where `args` hold no partial.
    pub fn dispatch(
        &self,
        tensors: &AttentionTensors,
        args: &AttentionWorkspaceArgs,
        blueprint: PlaneSplitKeysMergeBlueprint,
    ) -> Result<(), Decline> {
        let [slot_out, slot_max, slot_sum] = args.partial_args()?;
        // SAFETY: a plane for every query, `(q, kv · group + g, b)`, reads that query's slots, all
        // written by the launch before, and writes that query of the output at its own strides.
        unsafe {
            plane_split_keys_merge_kernel::launch_unchecked(
                tensors.client(),
                blueprint.launch.cube_count,
                blueprint.launch.cube_dim,
                blueprint.slot_width,
                AttentionBinder::new(tensors).out_arg(),
                AttentionBinder::new(tensors).logsumexp_arg().into(),
                slot_out,
                slot_max,
                slot_sum,
                blueprint.merge,
                tensors.problem().work_item().written_elements(),
            );
        }
        Ok(())
    }
}
