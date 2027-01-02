//! Bytecode compilation of fused single- and two-pass row-reduction stages into
//! [`RowReduceProgram`].

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Monoid};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_SCALAR_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand,
    MapProgram, MapStep, MapStepOp,
};
use cubek_microkernel::row_reduce::{
    MAX_ROW_REDUCE_AUX_COUNT, RowReduceProgram, RowReduceSecondPass,
};
use cubek_std::operand::{OperandSpec, TensorId};

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::StageExtractor;
use crate::prepare::row_store::RowStorePreparer;
use crate::problem::MapOp;

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const TOO_MANY_STEPS: &str = "row-reduce stage exceeds MapProgram step capacity";

const SCALAR_POST_INPUT_COUNT: usize = 2;
const SECOND_SCALAR_POST_INPUT_COUNT: usize = 3;
const MID_MAP_INPUT_COUNT: usize = 2;
const EPILOGUE_BASE_INPUT_COUNT: usize = 2;

/// Extracted metadata for a trailing-dimension monoid reduction node.
pub struct ReduceNodeInfo {
    /// Index of the reduction node in `stage.problem.nodes()`.
    pub index: usize,
    /// Associative monoid combining inputs along [`dim`](Self::dim).
    pub monoid: Monoid,
    /// Reduced trailing dimension.
    pub dim: Dimension,
    /// Input tensor id consumed by the reduction.
    pub in_id: TensorId,
    /// Output tensor id produced by the reduction.
    pub out_id: TensorId,
}

/// Extracted metadata for an optional trailing full-space `MaxAbs` reduction node.
#[derive(Clone, Copy)]
pub struct AmaxNodeInfo {
    /// Index of the `MaxAbs` node in `stage.problem.nodes()`.
    pub index: usize,
    /// Input tensor id consumed by the `MaxAbs` reduction.
    pub in_id: TensorId,
    /// Output tensor id produced by the `MaxAbs` reduction.
    pub out_id: TensorId,
}

/// Classified stage output tensor ids for a fused row-reduction stage.
pub struct StageOutputs {
    /// Primary post-reduce output tensor id.
    pub out_id: TensorId,
    /// Optional live pre-reduce held side output tensor id.
    pub side_out_id: Option<TensorId>,
    /// Optional trailing `MaxAbs` scalar output tensor id.
    pub amax_out_id: Option<TensorId>,
}

/// Classified external input operands for a fused row-reduction stage.
pub struct ExternalInputs<'a> {
    /// Primary row input read by the prologue.
    pub primary: &'a OperandSpec,
    /// Optional secondary row input read by the prologue.
    pub second: Option<&'a OperandSpec>,
    /// Auxiliary row or broadcast inputs read by the epilogue (`0..=MAX_ROW_REDUCE_AUX_COUNT`).
    /// Arrival Usage.
    pub aux: Vec<&'a OperandSpec>,
    /// Runtime scalar inputs read across phases (`0..=MAX_MAP_SCALAR_COUNT`).
    /// Arrival Usage.
    pub scalars: Vec<TensorId>,
}

/// Data-dependency-partitioned node indices for a single- or two-pass row-reduction stage,
/// independent of where topological sorting places independent epilogue branches.
pub struct PhaseNodeIndices {
    /// Non-`ConstF32` map node indices feeding Pass 1 or the live side output.
    pub prologue: Vec<usize>,
    /// Non-`ConstF32` map node indices between Pass 1 and Pass 2 (empty for single-pass).
    pub mid: Vec<usize>,
    /// Non-`ConstF32` map node indices feeding the post-reduction epilogue.
    pub epilogue: Vec<usize>,
}

impl PhaseNodeIndices {
    /// Partitions `nodes` into prologue, optional mid-pass, and epilogue map node indices by
    /// backward data dependency from `first.in_id`, `side_out_id`, and optional `second.in_id`.
    pub fn partition(
        nodes: &[ProblemNode],
        first: &ReduceNodeInfo,
        second: Option<&ReduceNodeInfo>,
        amax: Option<AmaxNodeInfo>,
        side_out_id: Option<TensorId>,
    ) -> Self {
        let mut in_prologue = vec![false; nodes.len()];
        mark_backward_cone(
            nodes,
            first.index,
            &[Some(first.in_id), side_out_id],
            &|_| false,
            &mut in_prologue,
        );

        let mut in_mid = vec![false; nodes.len()];
        if let Some(second_info) = second {
            mark_backward_cone(
                nodes,
                second_info.index,
                &[Some(second_info.in_id)],
                &|idx| idx == first.index || in_prologue[idx],
                &mut in_mid,
            );
        }

        let mut prologue = Vec::new();
        let mut mid = Vec::new();
        let mut epilogue = Vec::new();
        for (idx, node) in nodes.iter().enumerate() {
            if idx == first.index
                || second.is_some_and(|info| idx == info.index)
                || amax.is_some_and(|info| idx == info.index)
                || matches!(node.problem.as_map(), Some(MapOp::ConstF32(_)))
            {
                continue;
            }
            if in_prologue[idx] {
                prologue.push(idx);
            } else if in_mid[idx] {
                mid.push(idx);
            } else {
                epilogue.push(idx);
            }
        }
        Self {
            prologue,
            mid,
            epilogue,
        }
    }
}

fn mark_backward_cone(
    nodes: &[ProblemNode],
    limit: usize,
    seeds: &[Option<TensorId>],
    blocked: &impl Fn(usize) -> bool,
    marked: &mut [bool],
) {
    let mut stack: Vec<TensorId> = seeds.iter().copied().flatten().collect();
    while let Some(tid) = stack.pop() {
        let Some(idx) = nodes[..limit]
            .iter()
            .position(|node| node.outputs.contains(&tid))
        else {
            continue;
        };
        if blocked(idx)
            || marked[idx]
            || matches!(nodes[idx].problem.as_map(), Some(MapOp::ConstF32(_)))
        {
            continue;
        }
        marked[idx] = true;
        stack.extend(nodes[idx].inputs.iter().copied());
    }
}

/// Compiles classified prologue, scalar-post, optional second pass, and epilogue nodes of a
/// row-reduction stage into a [`RowReduceProgram`].
pub struct RowReduceCompiler;

impl RowReduceCompiler {
    /// Compiles `stage`'s phases into [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if any phase uses unsupported ops, exceeds step capacity,
    /// reads an incompatible pre-reduce value, or leaves any declared auxiliary tile or runtime
    /// scalar unused.
    #[allow(clippy::too_many_arguments, reason = "internal program compiler")]
    pub fn compile(
        stage: &StagePlan,
        extractor: &StageExtractor<'_>,
        first: &ReduceNodeInfo,
        second: Option<&ReduceNodeInfo>,
        phases: &PhaseNodeIndices,
        inputs: &ExternalInputs<'_>,
        outputs: &StageOutputs,
        row_dims: &[Dimension],
        reduced_dims: &[Dimension],
    ) -> Result<RowReduceProgram, Decline> {
        let nodes = stage.problem.nodes();
        let const_f32s = hoist_const_f32_nodes(nodes)?;
        let mut usage = UsageTracker::new(inputs.aux.len(), inputs.scalars.len());

        let (prologue, prologue_values) = compile_prologue(
            nodes,
            &phases.prologue,
            extractor,
            inputs.primary.id,
            inputs.second.map(|spec| spec.id),
            row_dims,
            first.in_id,
            &inputs.scalars,
            &const_f32s,
            &mut usage,
        )?;

        let aux_ids: Vec<TensorId> = inputs.aux.iter().map(|spec| spec.id).collect();
        let (scalar_post, second_pass, epilogue, held_step_index) = match second {
            None => compile_single_pass_tail(
                nodes,
                &phases.epilogue,
                extractor,
                first,
                &prologue_values,
                inputs.primary.id,
                &aux_ids,
                &inputs.scalars,
                &const_f32s,
                outputs,
                row_dims,
                reduced_dims,
                &mut usage,
            )?,
            Some(second_info) => compile_dual_pass_tail(
                nodes,
                &phases.mid,
                &phases.epilogue,
                extractor,
                first,
                second_info,
                &prologue_values,
                inputs.primary.id,
                &aux_ids,
                &inputs.scalars,
                &const_f32s,
                outputs,
                row_dims,
                reduced_dims,
                &mut usage,
            )?,
        };

        if !usage.all_consumed() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }

        let program = RowReduceProgram {
            monoid: first.monoid,
            prologue,
            scalar_post,
            second_pass,
            epilogue,
            held_step_index,
            has_second_input: inputs.second.is_some(),
            aux_input_count: inputs.aux.len(),
            scalar_count: inputs.scalars.len(),
            has_side_output: outputs.side_out_id.is_some(),
            has_amax_output: outputs.amax_out_id.is_some(),
        };
        if !program.has_valid_bounds() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        Ok(program)
    }
}

struct UsageTracker {
    aux_count: usize,
    aux_used: [bool; MAX_ROW_REDUCE_AUX_COUNT],
    scalar_count: usize,
    scalar_used: [bool; MAX_MAP_SCALAR_COUNT],
}

impl UsageTracker {
    const fn new(aux_count: usize, scalar_count: usize) -> Self {
        Self {
            aux_count,
            aux_used: [false; MAX_ROW_REDUCE_AUX_COUNT],
            scalar_count,
            scalar_used: [false; MAX_MAP_SCALAR_COUNT],
        }
    }

    fn mark_aux(&mut self, index: usize) {
        self.aux_used[index] = true;
    }

    fn mark_scalar(&mut self, index: usize) {
        self.scalar_used[index] = true;
    }

    fn all_consumed(&self) -> bool {
        self.aux_used[..self.aux_count].iter().all(|&used| used)
            && self.scalar_used[..self.scalar_count]
                .iter()
                .all(|&used| used)
    }
}

struct PhaseBuilder<'a> {
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    values: Vec<(TensorId, MapOperand)>,
    scalars: &'a [TensorId],
    const_f32s: &'a [(TensorId, u32)],
    phase_scalar_count: usize,
}

impl<'a> PhaseBuilder<'a> {
    fn new(
        initial_values: Vec<(TensorId, MapOperand)>,
        scalars: &'a [TensorId],
        const_f32s: &'a [(TensorId, u32)],
    ) -> Self {
        Self {
            steps: [MapStep::UNUSED; MAX_MAP_STEP_COUNT],
            step_count: 0,
            values: initial_values,
            scalars,
            const_f32s,
            phase_scalar_count: 0,
        }
    }

    fn try_resolve_common(
        &mut self,
        id: TensorId,
        usage: &mut UsageTracker,
    ) -> Result<Option<MapOperand>, Decline> {
        if let Ok(operand) =
            RowStorePreparer::lookup_map_operand(&self.values, id, UNSUPPORTED_ROW_REDUCE)
        {
            return Ok(Some(operand));
        }
        if let Some(&(_, bits)) = self.const_f32s.iter().find(|&&(tid, _)| tid == id) {
            let idx = RowStorePreparer::push_map_step(
                &mut self.steps,
                &mut self.step_count,
                MapStep {
                    op: MapStepOp::ConstF32(bits),
                    lhs: MapOperand::Unused,
                    rhs: MapOperand::Unused,
                },
                TOO_MANY_STEPS,
            )?;
            let operand = MapOperand::Step(idx);
            self.values.push((id, operand));
            return Ok(Some(operand));
        }
        if let Some(s_idx) = self.scalars.iter().position(|&tid| tid == id) {
            usage.mark_scalar(s_idx);
            self.phase_scalar_count = self.phase_scalar_count.max(s_idx + 1);
            return Ok(Some(MapOperand::Scalar(s_idx as u8)));
        }
        Ok(None)
    }

    fn push_node_step(&mut self, dst_id: TensorId, step: MapStep) -> Result<(), Decline> {
        let idx = RowStorePreparer::push_map_step(
            &mut self.steps,
            &mut self.step_count,
            step,
            TOO_MANY_STEPS,
        )?;
        self.values.push((dst_id, MapOperand::Step(idx)));
        Ok(())
    }

    fn finish(self, input_count: usize, target: MapOperand) -> Result<MapProgram, Decline> {
        RowStorePreparer::finish_map_program(
            input_count,
            [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            self.steps,
            self.step_count,
            target,
            self.phase_scalar_count,
            TOO_MANY_STEPS,
            UNSUPPORTED_ROW_REDUCE,
        )
    }
}

fn hoist_const_f32_nodes(nodes: &[ProblemNode]) -> Result<Vec<(TensorId, u32)>, Decline> {
    let mut consts = Vec::new();
    for node in nodes {
        let Some(MapOp::ConstF32(bits)) = node.problem.as_map() else {
            continue;
        };
        if !node.inputs.is_empty() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        let dst_id = node.sole_output().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
        consts.push((dst_id, bits));
    }
    Ok(consts)
}

#[allow(clippy::too_many_arguments, reason = "internal single-pass compiler")]
fn compile_single_pass_tail(
    nodes: &[ProblemNode],
    epilogue_indices: &[usize],
    extractor: &StageExtractor<'_>,
    first: &ReduceNodeInfo,
    prologue_values: &[(TensorId, MapOperand)],
    primary_id: TensorId,
    aux_ids: &[TensorId],
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    outputs: &StageOutputs,
    row_dims: &[Dimension],
    reduced_dims: &[Dimension],
    usage: &mut UsageTracker,
) -> Result<
    (
        MapProgram,
        Option<RowReduceSecondPass>,
        MapProgram,
        Option<u8>,
    ),
    Decline,
> {
    let mut scalar_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let mut scalar_ids: Vec<TensorId> = vec![first.out_id];
    let mut epilogue_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    partition_post_reduce_nodes(
        nodes,
        epilogue_indices,
        extractor,
        reduced_dims,
        row_dims,
        &mut scalar_ids,
        &mut scalar_nodes,
        &mut epilogue_nodes,
    )?;

    let (held_id, held_step_index) = resolve_held_value(
        prologue_values,
        &[&epilogue_nodes],
        primary_id,
        outputs.side_out_id,
    )?;
    let (epilogue, selected_post_scalar) = compile_epilogue(
        &epilogue_nodes,
        held_id,
        aux_ids,
        &scalar_ids,
        scalars,
        const_f32s,
        outputs.out_id,
        usage,
    )?;
    let scalar_post = compile_scalar_post(
        &scalar_nodes,
        first.out_id,
        None,
        first.dim,
        selected_post_scalar,
        scalars,
        const_f32s,
        usage,
    )?;
    Ok((scalar_post, None, epilogue, held_step_index))
}

#[allow(clippy::too_many_arguments, reason = "internal two-pass compiler")]
fn compile_dual_pass_tail(
    nodes: &[ProblemNode],
    mid_indices: &[usize],
    epilogue_indices: &[usize],
    extractor: &StageExtractor<'_>,
    first: &ReduceNodeInfo,
    second: &ReduceNodeInfo,
    prologue_values: &[(TensorId, MapOperand)],
    primary_id: TensorId,
    aux_ids: &[TensorId],
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    outputs: &StageOutputs,
    row_dims: &[Dimension],
    reduced_dims: &[Dimension],
    usage: &mut UsageTracker,
) -> Result<
    (
        MapProgram,
        Option<RowReduceSecondPass>,
        MapProgram,
        Option<u8>,
    ),
    Decline,
> {
    let mut scalar1_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let mut scalar1_ids: Vec<TensorId> = vec![first.out_id];
    let mut mid_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    partition_post_reduce_nodes(
        nodes,
        mid_indices,
        extractor,
        reduced_dims,
        row_dims,
        &mut scalar1_ids,
        &mut scalar1_nodes,
        &mut mid_nodes,
    )?;

    let mut scalar2_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let mut scalar2_ids: Vec<TensorId> = vec![second.out_id];
    let mut epilogue_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    partition_post_reduce_nodes(
        nodes,
        epilogue_indices,
        extractor,
        reduced_dims,
        row_dims,
        &mut scalar2_ids,
        &mut scalar2_nodes,
        &mut epilogue_nodes,
    )?;

    let (held1_id, held_step_index) = resolve_held_value(
        prologue_values,
        &[&mid_nodes, &epilogue_nodes],
        primary_id,
        outputs.side_out_id,
    )?;
    let mut selected_scalar1: Option<TensorId> = None;
    let (mid_map, mid_values) = compile_mid_map(
        &mid_nodes,
        held1_id,
        &scalar1_ids,
        &mut selected_scalar1,
        scalars,
        const_f32s,
        second.in_id,
        usage,
    )?;
    let (held2_id, second_held_step_index) =
        resolve_held_value(&mid_values, &[&epilogue_nodes], held1_id, None)?;
    let (epilogue, selected_scalar2) = compile_epilogue(
        &epilogue_nodes,
        held2_id,
        aux_ids,
        &scalar2_ids,
        scalars,
        const_f32s,
        outputs.out_id,
        usage,
    )?;
    let second_scalar_post = compile_scalar_post(
        &scalar2_nodes,
        second.out_id,
        Some((&scalar1_ids, &mut selected_scalar1)),
        second.dim,
        selected_scalar2,
        scalars,
        const_f32s,
        usage,
    )?;
    let first_scalar_post = compile_scalar_post(
        &scalar1_nodes,
        first.out_id,
        None,
        first.dim,
        selected_scalar1,
        scalars,
        const_f32s,
        usage,
    )?;
    let second_pass = RowReduceSecondPass {
        monoid: second.monoid,
        mid_map,
        held_step_index: second_held_step_index,
        scalar_post: second_scalar_post,
    };
    Ok((
        first_scalar_post,
        Some(second_pass),
        epilogue,
        held_step_index,
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal post-reduce node splitter"
)]
fn partition_post_reduce_nodes<'a>(
    nodes: &'a [ProblemNode],
    indices: &[usize],
    extractor: &StageExtractor<'a>,
    reduced_dims: &[Dimension],
    row_dims: &[Dimension],
    scalar_ids: &mut Vec<TensorId>,
    scalar_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
    row_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
) -> Result<(), Decline> {
    for &idx in indices {
        let node = &nodes[idx];
        let (op, dst) = single_map_output(node, extractor)?;
        classify_post_reduce_node(
            op,
            node,
            dst,
            reduced_dims,
            row_dims,
            scalar_ids,
            scalar_nodes,
            row_nodes,
        )?;
    }
    Ok(())
}

fn resolve_held_value(
    produced_values: &[(TensorId, MapOperand)],
    consumer_phases: &[&[(MapOp, &ProblemNode, TensorId)]],
    fallback_id: TensorId,
    side_out_id: Option<TensorId>,
) -> Result<(TensorId, Option<u8>), Decline> {
    let mut pre_reads: Vec<TensorId> = Vec::new();
    for phase in consumer_phases {
        for &(_, node, _) in *phase {
            for &id in &node.inputs {
                if produced_values.iter().any(|&(tid, _)| tid == id) && !pre_reads.contains(&id) {
                    pre_reads.push(id);
                }
            }
        }
    }
    let held_id = match (side_out_id, pre_reads.as_slice()) {
        (Some(sid), []) => sid,
        (Some(sid), [eid]) if *eid == sid => sid,
        (None, [eid]) => *eid,
        (None, []) => fallback_id,
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    match RowStorePreparer::lookup_map_operand(produced_values, held_id, UNSUPPORTED_ROW_REDUCE)? {
        MapOperand::Input(0) => Ok((held_id, None)),
        MapOperand::Step(idx) => Ok((held_id, Some(idx))),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal post-reduce node classifier"
)]
fn classify_post_reduce_node<'a>(
    op: MapOp,
    node: &'a ProblemNode,
    dst: &'a OperandSpec,
    reduced_dims: &[Dimension],
    row_dims: &[Dimension],
    scalar_ids: &mut Vec<TensorId>,
    scalar_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
    row_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
) -> Result<(), Decline> {
    if dst.dims == reduced_dims {
        scalar_ids.push(dst.id);
        scalar_nodes.push((op, node, dst.id));
        return Ok(());
    }
    if dst.dims == row_dims {
        row_nodes.push((op, node, dst.id));
        return Ok(());
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn single_map_output<'a>(
    node: &ProblemNode,
    extractor: &StageExtractor<'a>,
) -> Result<(MapOp, &'a OperandSpec), Decline> {
    let op = node.problem.as_map().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    let dst_id = node.sole_output().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    Ok((
        op,
        extractor
            .extract_operand(dst_id, UNSUPPORTED_ROW_REDUCE)?
            .spec,
    ))
}

#[allow(clippy::too_many_arguments, reason = "internal prologue compiler")]
fn compile_prologue(
    nodes: &[ProblemNode],
    prologue_indices: &[usize],
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    second_id: Option<TensorId>,
    row_dims: &[Dimension],
    reduce_in_id: TensorId,
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    usage: &mut UsageTracker,
) -> Result<(MapProgram, Vec<(TensorId, MapOperand)>), Decline> {
    let mut initial = vec![(primary_id, MapOperand::Input(0))];
    if let Some(second) = second_id {
        initial.push((second, MapOperand::Input(1)));
    }
    let input_count = 1 + usize::from(second_id.is_some());
    let mut builder = PhaseBuilder::new(initial, scalars, const_f32s);

    for &idx in prologue_indices {
        let node = &nodes[idx];
        let (op, dst) = single_map_output(node, extractor)?;
        extractor.operand_with_dims(dst.id, row_dims, UNSUPPORTED_ROW_REDUCE)?;
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                builder
                    .try_resolve_common(id, usage)?
                    .ok_or(Decline::Unserved {
                        why: UNSUPPORTED_ROW_REDUCE,
                    })
            })?;
        builder.push_node_step(dst.id, step)?;
    }

    let target = builder
        .try_resolve_common(reduce_in_id, usage)?
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
    let values = builder.values.clone();
    let program = builder.finish(input_count, target)?;
    Ok((program, values))
}

#[allow(clippy::too_many_arguments, reason = "internal mid-map compiler")]
fn compile_mid_map(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    held1_id: TensorId,
    scalar1_ids: &[TensorId],
    selected_scalar1: &mut Option<TensorId>,
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    second_in_id: TensorId,
    usage: &mut UsageTracker,
) -> Result<(MapProgram, Vec<(TensorId, MapOperand)>), Decline> {
    let mut builder =
        PhaseBuilder::new(vec![(held1_id, MapOperand::Input(0))], scalars, const_f32s);
    for &(op, node, dst_id) in nodes {
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                if let Some(operand) = builder.try_resolve_common(id, usage)? {
                    return Ok(operand);
                }
                if scalar1_ids.contains(&id) {
                    return select_unique_scalar(id, selected_scalar1, MapOperand::Input(1));
                }
                Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCE,
                })
            })?;
        builder.push_node_step(dst_id, step)?;
    }

    let target = builder
        .try_resolve_common(second_in_id, usage)?
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
    let values = builder.values.clone();
    let program = builder.finish(MID_MAP_INPUT_COUNT, target)?;
    Ok((program, values))
}

#[allow(clippy::too_many_arguments, reason = "internal scalar-post compiler")]
fn compile_scalar_post(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    reduce_out_id: TensorId,
    mut prev_scalar_pool: Option<(&[TensorId], &mut Option<TensorId>)>,
    reduce_dim: Dimension,
    target_id: Option<TensorId>,
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    usage: &mut UsageTracker,
) -> Result<MapProgram, Decline> {
    let input_count = match prev_scalar_pool.is_some() {
        true => SECOND_SCALAR_POST_INPUT_COUNT,
        false => SCALAR_POST_INPUT_COUNT,
    };
    let mut builder = PhaseBuilder::new(
        vec![(reduce_out_id, MapOperand::Input(0))],
        scalars,
        const_f32s,
    );

    for &(op, node, dst_id) in nodes {
        let step = match op {
            MapOp::DivExtent { dim } => compile_div_extent_step(dim, reduce_dim, node, |id| {
                resolve_scalar_post_operand(id, &mut builder, &mut prev_scalar_pool, usage)
            })?,
            _ => RowStorePreparer::compile_map_step(
                op,
                &node.inputs,
                UNSUPPORTED_ROW_REDUCE,
                |id| resolve_scalar_post_operand(id, &mut builder, &mut prev_scalar_pool, usage),
            )?,
        };
        builder.push_node_step(dst_id, step)?;
    }

    let target = resolve_scalar_post_operand(
        target_id.unwrap_or(reduce_out_id),
        &mut builder,
        &mut prev_scalar_pool,
        usage,
    )?;
    builder.finish(input_count, target)
}

fn resolve_scalar_post_operand(
    id: TensorId,
    builder: &mut PhaseBuilder<'_>,
    prev_scalar_pool: &mut Option<(&[TensorId], &mut Option<TensorId>)>,
    usage: &mut UsageTracker,
) -> Result<MapOperand, Decline> {
    if let Some(operand) = builder.try_resolve_common(id, usage)? {
        return Ok(operand);
    }
    if let Some((prev_ids, selected_prev)) = prev_scalar_pool.as_mut()
        && prev_ids.contains(&id)
    {
        return select_unique_scalar(id, selected_prev, MapOperand::Input(2));
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn compile_div_extent_step(
    dim: Dimension,
    reduce_dim: Dimension,
    node: &ProblemNode,
    mut resolve: impl FnMut(TensorId) -> Result<MapOperand, Decline>,
) -> Result<MapStep, Decline> {
    if dim != reduce_dim {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let [lhs_id] = *node.inputs.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    Ok(MapStep {
        op: MapStepOp::Div,
        lhs: resolve(lhs_id)?,
        rhs: MapOperand::Input(1),
    })
}

#[allow(clippy::too_many_arguments, reason = "internal epilogue compiler")]
fn compile_epilogue(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    held_id: TensorId,
    aux_ids: &[TensorId],
    scalar_ids: &[TensorId],
    scalars: &[TensorId],
    const_f32s: &[(TensorId, u32)],
    out_id: TensorId,
    usage: &mut UsageTracker,
) -> Result<(MapProgram, Option<TensorId>), Decline> {
    if nodes.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let mut builder = PhaseBuilder::new(vec![(held_id, MapOperand::Input(0))], scalars, const_f32s);
    let mut selected_scalar: Option<TensorId> = None;

    for &(op, node, dst_id) in nodes {
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                resolve_epilogue_operand(
                    id,
                    &mut builder,
                    aux_ids,
                    scalar_ids,
                    &mut selected_scalar,
                    usage,
                )
            })?;
        builder.push_node_step(dst_id, step)?;
    }

    let target = builder
        .try_resolve_common(out_id, usage)?
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
    let input_count = EPILOGUE_BASE_INPUT_COUNT + aux_ids.len();
    let program = builder.finish(input_count, target)?;
    Ok((program, selected_scalar))
}

fn resolve_epilogue_operand(
    id: TensorId,
    builder: &mut PhaseBuilder<'_>,
    aux_ids: &[TensorId],
    scalar_ids: &[TensorId],
    selected_scalar: &mut Option<TensorId>,
    usage: &mut UsageTracker,
) -> Result<MapOperand, Decline> {
    if let Some(operand) = builder.try_resolve_common(id, usage)? {
        return Ok(operand);
    }
    if let Some(aux_idx) = aux_ids.iter().position(|&tid| tid == id) {
        usage.mark_aux(aux_idx);
        return Ok(MapOperand::Input(
            (EPILOGUE_BASE_INPUT_COUNT + aux_idx) as u8,
        ));
    }
    if scalar_ids.contains(&id) {
        return select_unique_scalar(id, selected_scalar, MapOperand::Input(1));
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn select_unique_scalar(
    id: TensorId,
    selected: &mut Option<TensorId>,
    operand: MapOperand,
) -> Result<MapOperand, Decline> {
    if let Some(prev) = *selected
        && prev != id
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    *selected = Some(id);
    Ok(operand)
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Monoid, Space};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::prepare::row_reduce::RowReduceSpecs;
    use crate::problem::{MapOp, ProblemComposition};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn assert_unserved(pc: ProblemComposition, bindings: &[OperandBindingSpec]) {
        let stage = ExecutionPlan::plan(&devices::h100(), pc, bindings)
            .expect("plans")
            .stages()[0]
            .clone();
        let err = RowReduceSpecs::extract(&stage).expect_err("expected Unserved decline");
        assert!(!err.is_broken());
    }

    #[test]
    fn declines_epilogue_reading_second_input() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let added = pc.map(MapOp::Add, &[x, r]);
        let row_max = pc.reduce(added, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[r, row_max]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    #[test]
    fn declines_two_distinct_pre_reduce_reads() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let added = pc.map(MapOp::Add, &[x, r]);
        let row_max = pc.reduce(added, Monoid::Max, &[K]);
        let t0 = pc.map(MapOp::Sub, &[added, row_max]);
        let out = pc.map(MapOp::Add, &[t0, x]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    #[test]
    fn declines_epilogue_read_mismatching_side_out() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let added = pc.map(MapOp::Add, &[x, r]);
        let row_max = pc.reduce(added, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, row_max]);
        pc.output(added).output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(added, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }
}
