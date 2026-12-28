//! Pure structural extraction and plane-scope launch preparation ([`OnlineSoftmaxMergePreparer`])
//! for standalone `Reduce(OnlineSoftmax)` partial-state merge stages.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::dual_contract::{B, G, KV, Q};
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{ArithmeticInstruction, CubeStaging, GlobalStream, UnitWork};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::launch::bind_meta::{OnlineSoftmaxMergeBindMeta, StageBindMeta};
use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::dual_contract::DUAL_CONTRACT_EXTENT_EMPTY;
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::ElementaryProblem;
use crate::settings::{OnlineSoftmaxMergeSettings, PlaneCompositionSettings, PlaneStageSettings};

const DEFAULT_SLOT_WIDTH_SCALARS: usize = 4;
const UNSUPPORTED_ONLINE_SOFTMAX_MERGE: &str =
    "stage does not match a standalone Reduce(OnlineSoftmax) split-state merge";
const UNSUPPORTED_ONLINE_SOFTMAX_MERGE_DECLINE: Decline = Decline::Unserved {
    why: UNSUPPORTED_ONLINE_SOFTMAX_MERGE,
};

/// Extracted geometry, element types, and destination alignment of a standalone online-softmax
/// partial-state merge stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnlineSoftmaxMergeSpecs {
    /// Batch extent (`B`).
    pub batch_count: usize,
    /// Key/value head extent (`KV`).
    pub kv_head_count: usize,
    /// Group head extent (`G`).
    pub group_count: usize,
    /// Row extent (`Q`).
    pub query_count: usize,
    /// Number of split slots merged per row.
    pub split_count: usize,
    /// Output feature extent (`DV`).
    pub value_dim_count: usize,
    /// Accumulator / partial-slot element type (typically `f32`).
    pub sum_elem: ElemType,
    /// Destination output element type.
    pub out_elem: ElemType,
    /// Destination output element alignment.
    pub out_alignment: ElemAlignment,
    /// Destination output buffer start byte offset.
    pub out_start_bytes: u64,
}

impl OnlineSoftmaxMergeSpecs {
    /// Structurally extracts a standalone `Reduce(OnlineSoftmax)` stage reducing along a split
    /// dimension positioned immediately before the trailing feature dimension.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `Reduce(OnlineSoftmax)` node
    /// dropping one non-trailing split dimension.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_ONLINE_SOFTMAX_MERGE)?;
        let ElementaryProblem::Reduce {
            algebra: Algebra::OnlineSoftmax,
            dims,
            runtime_k_input: None,
        } = &node.problem
        else {
            return Err(UNSUPPORTED_ONLINE_SOFTMAX_MERGE_DECLINE);
        };
        let ([split_dim], [in_id], [out_id, ..]) = (
            dims.as_slice(),
            node.inputs.as_slice(),
            node.outputs.as_slice(),
        ) else {
            return Err(UNSUPPORTED_ONLINE_SOFTMAX_MERGE_DECLINE);
        };
        let in_op = extractor.extract_operand(*in_id, UNSUPPORTED_ONLINE_SOFTMAX_MERGE)?;
        let out_op = extractor.extract_operand(*out_id, UNSUPPORTED_ONLINE_SOFTMAX_MERGE)?;
        let in_b = in_op.binding_or(UNSUPPORTED_ONLINE_SOFTMAX_MERGE)?;
        let out_b = out_op.binding_or(UNSUPPORTED_ONLINE_SOFTMAX_MERGE)?;

        let ([outer @ .., split, val_dim], [out_outer @ .., out_val_dim]) =
            (in_op.spec.dims.as_slice(), out_op.spec.dims.as_slice())
        else {
            return Err(UNSUPPORTED_ONLINE_SOFTMAX_MERGE_DECLINE);
        };
        if split != split_dim || out_val_dim != val_dim || outer != out_outer {
            return Err(UNSUPPORTED_ONLINE_SOFTMAX_MERGE_DECLINE);
        }

        let space = stage.problem.space();
        let (batch_count, kv_head_count, group_count, query_count) = match outer {
            [] => (1, 1, 1, 1),
            [q] => (1, 1, 1, space.extent(*q)),
            [g, q] => (1, 1, space.extent(*g), space.extent(*q)),
            [kv, g, q] => (1, space.extent(*kv), space.extent(*g), space.extent(*q)),
            [rest @ .., kv, g, q] => (
                rest.iter()
                    .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d))),
                space.extent(*kv),
                space.extent(*g),
                space.extent(*q),
            ),
        };
        Ok(Self {
            batch_count,
            kv_head_count,
            group_count,
            query_count,
            split_count: space.extent(*split_dim),
            value_dim_count: space.extent(*val_dim),
            sum_elem: in_b.storage_elem,
            out_elem: out_b.storage_elem,
            out_alignment: out_b.placement.elem_alignment,
            out_start_bytes: out_b.placement.start_bytes,
        })
    }

    /// Total rows merged across all batches, key/value heads, and group heads.
    pub const fn row_total_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.kv_head_count)
            .saturating_mul(self.group_count)
            .saturating_mul(self.query_count)
    }
}

/// Pure launch preparer for plane-scope standalone online-softmax partial-state merge stages.
pub struct OnlineSoftmaxMergePreparer;

impl OnlineSoftmaxMergePreparer {
    /// Lists plane-scope settings for a standalone online-softmax merge stage on `hw`.
    pub fn plane_settings(hw: &Hardware) -> Vec<PlaneCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        vec![PlaneCompositionSettings {
            planes_per_cube_count: 1,
            stage: Some(PlaneStageSettings::OnlineSoftmaxMerge(
                OnlineSoftmaxMergeSettings::DEFAULT,
            )),
            ..PlaneCompositionSettings::DEFAULT
        }]
    }

    /// Prepares a plane-scope online-softmax partial-state merge stage on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when any extent is zero, `hw` lacks a committed plane width, or the
    /// launch grid or `contract` declines on `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &OnlineSoftmaxMergeSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.row_total_count() == 0 || specs.split_count == 0 || specs.value_dim_count == 0 {
            return Err(DUAL_CONTRACT_EXTENT_EMPTY);
        }
        let units = hw.plane_dim()?;
        let merge = PlaneOnlineSoftmaxMergeMicrokernel::counted(
            units as usize,
            specs.value_dim_count,
            specs.split_count,
            1,
        );
        let space = Space::new(&[
            (B, specs.batch_count),
            (KV, specs.kv_head_count),
            (G, specs.group_count),
            (Q, specs.query_count),
        ]);
        let levels = Levels::leaf(&[(Q, 1), (G, 1), (KV, 1), (B, 1)])
            .cubes(&[Q, G])
            .batches(&[B, KV])
            .build();
        let partitioning = Partitioning::new(space, levels);
        let resources = CubeResources {
            plane_width: units,
            shared_memory: 0,
        };
        let grid = StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
        let preferred_slot = settings
            .online_softmax_merge()
            .and_then(|s| s.slot_width_count)
            .map_or(DEFAULT_SLOT_WIDTH_SCALARS, core::num::NonZeroUsize::get);
        let slot_ceiling = preferred_slot.min(hw.vector_ceiling(specs.sum_elem));
        let slot_width_scalars =
            widest_power_of_two(slot_ceiling, |w| specs.value_dim_count.is_multiple_of(w));
        let out_start = ElemAlignment::at_start(specs.out_start_bytes, specs.out_elem.size());
        let out_ceiling = slot_width_scalars.min(hw.vector_ceiling(specs.out_elem));
        let out_width_scalars = widest_power_of_two(out_ceiling, |w| {
            specs.out_alignment.admits(w) && out_start.admits(w)
        });

        let kernel_elements = [
            specs.sum_elem,
            specs.out_elem,
            specs.out_elem,
            specs.out_elem,
        ];
        let meta = OnlineSoftmaxMergeBindMeta {
            slot_width_scalars,
            out_width_scalars,
            split_count: specs.split_count,
            kernel_elements,
        };
        let compiled = partitioning.clone().all_dynamic();
        let specs_copy = *specs;
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources,
                lane_count: slot_width_scalars,
                output_element_count: specs_copy
                    .row_total_count()
                    .saturating_mul(specs_copy.value_dim_count),
                out_elem_size_bytes: specs_copy.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[],
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneOnlineSoftmaxMerge(Box::new(merge))),
            StageBlueprintMeta {
                compiled_partitioning: Some(compiled),
                bind_meta: Some(Box::new(StageBindMeta::OnlineSoftmaxMerge(meta))),
                ..StageBlueprintMeta::default()
            },
            |_grid, estimate| {
                let splits = specs_copy.split_count as u64;
                let value = specs_copy.value_dim_count as u64;
                let read_bytes = splits * (value + 2) * specs_copy.sum_elem.size() as u64;
                let write_bytes = value * specs_copy.out_elem.size() as u64;
                let unit_count = merge.units().max(1) as u64;
                estimate.staging = Some(CubeStaging {
                    shared_reads: 0,
                    shared_writes: 0,
                    operations: (splits * (2 * value + 4)) as f64,
                    reads: vec![GlobalStream::new(
                        read_bytes,
                        (value * specs_copy.sum_elem.size() as u64) as usize,
                    )],
                    writes: vec![GlobalStream::new(write_bytes, write_bytes as usize)],
                    stages: splits.max(1),
                    slot_count: 1,
                    pipelining: Pipelining::SINGLE,
                    engine: CopyEngine::Units,
                    fill: MoveFill::AsStored,
                    drain_atomics: 0,
                });
                estimate.work = Some(UnitWork {
                    instruction: ArithmeticInstruction::Vector,
                    registers: ((value / unit_count) * 2 + 8) as u32,
                });
                let rows = specs_copy.row_total_count();
                let one_bytes = (read_bytes + write_bytes) as usize;
                let one_ops = (splits * (2 * value + 4)) as usize;
                estimate.demand = Some(Work {
                    bytes: one_bytes.saturating_mul(rows),
                    compute_ops: one_ops.saturating_mul(rows),
                });
            },
        )
    }
}

fn widest_power_of_two(ceiling: usize, admits: impl Fn(usize) -> bool) -> usize {
    let highest = match ceiling {
        0 | 1 => 1,
        n => 1usize << n.ilog2(),
    };
    core::iter::successors(Some(highest), |&width| (width > 1).then_some(width / 2))
        .find(|&width| admits(width))
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Space};
    use cubek_microkernel::dual_contract::{B, DV, G, KV, Q};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::problem::ProblemComposition;
    use crate::routines::PlaneRoutine;
    use crate::settings::PlaneCompositionSettings;

    const SPLIT: Dimension = Dimension(9);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn standalone_online_softmax_merge_prepares_on_plane_and_declines_without_plane_dim() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 2),
            (KV, 4),
            (G, 2),
            (Q, 1),
            (SPLIT, 8),
            (DV, 64),
        ]));
        let partials = pc.input(&[B, KV, G, Q, SPLIT, DV]);
        let out = pc.reduce_into(
            partials,
            Algebra::OnlineSoftmax,
            &[SPLIT],
            &[B, KV, G, Q, DV],
            None,
        );
        pc.output(out);
        let bindings = [
            OperandBindingSpec::plain(partials, F32),
            OperandBindingSpec::plain(out, F16),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("plan compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];

        let prepared =
            PlaneRoutine::prepare(&h100, stage, &PlaneCompositionSettings::DEFAULT, None, true)
                .expect("online softmax merge prepares on h100");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(
                ReduceMicrokernel::PlaneOnlineSoftmaxMerge(_)
            ))
        ));

        let launch = PreparedLaunch::from_stage(prepared);
        let meta = launch
            .online_softmax_merge_meta()
            .expect("online_softmax_merge_meta present");
        assert_eq!(meta.slot_width_scalars, 4);
        assert!(meta.out_width_scalars >= 1);

        let no_sub = devices::wgpu_no_subgroups();
        let err = PlaneRoutine::prepare(
            &no_sub,
            stage,
            &PlaneCompositionSettings::DEFAULT,
            None,
            false,
        )
        .expect_err("declines without committed plane width");
        assert!(!err.is_broken());
    }

    #[test]
    fn extract_preserves_batch_head_group_query_dims_without_dynamic_marking() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 2),
            (KV, 4),
            (G, 2),
            (Q, 1),
            (SPLIT, 8),
            (DV, 64),
        ]));
        let partials = pc.input(&[B, KV, G, Q, SPLIT, DV]);
        let out = pc.reduce_into(
            partials,
            Algebra::OnlineSoftmax,
            &[SPLIT],
            &[B, KV, G, Q, DV],
            None,
        );
        pc.output(out);
        let bindings = [
            OperandBindingSpec::plain(partials, F32),
            OperandBindingSpec::plain(out, F16),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("plan compiles");
        let specs = super::OnlineSoftmaxMergeSpecs::extract(&plan.stages()[0])
            .expect("online softmax merge specs extract");
        assert_eq!(
            (
                specs.batch_count,
                specs.kv_head_count,
                specs.group_count,
                specs.query_count
            ),
            (2, 4, 2, 1)
        );
    }
}
