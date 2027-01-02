//! Bytecode compilation of fused `Map*(1..=2 in) -> Reduce(Monoid) -> Map*` row-reduction stages
//! into [`RowReduceProgram`].

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Monoid};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_reduce::RowReduceProgram;
use cubek_std::operand::{OperandSpec, TensorId};

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::StageExtractor;
use crate::prepare::row_store::RowStorePreparer;
use crate::problem::MapOp;

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const TOO_MANY_STEPS: &str = "row-reduce stage exceeds MapProgram step capacity";

const SCALAR_POST_INPUT_COUNT: usize = 3;
const EPILOGUE_BASE_INPUT_COUNT: usize = 2;
const EPILOGUE_AUX_INPUT_COUNT: usize = 3;

/// Extracted metadata for the primary trailing-dimension monoid reduction node.
pub struct ReduceNodeInfo {
    /// Index of the reduction node in `stage.problem.nodes()`.
    pub index: usize,
    /// Associative monoid combining prologue outputs along [`dim`](Self::dim).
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
    /// Optional auxiliary row or broadcast input read by the epilogue.
    pub aux: Option<&'a OperandSpec>,
    /// Optional runtime scalar input read by `scalar_post`.
    pub scalar: Option<TensorId>,
}

/// Compiles classified prologue, scalar-post, and epilogue nodes of a row-reduction stage into a
/// [`RowReduceProgram`].
pub struct RowReduceCompiler;

impl RowReduceCompiler {
    /// Compiles `stage`'s prologue, `scalar_post`, and epilogue phases into [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if any phase uses unsupported ops, exceeds step capacity,
    /// reads an incompatible pre-reduce value, or leaves an auxiliary or scalar input unused.
    #[allow(clippy::too_many_arguments, reason = "internal program compiler")]
    pub fn compile(
        stage: &StagePlan,
        extractor: &StageExtractor<'_>,
        reduce: &ReduceNodeInfo,
        amax: Option<AmaxNodeInfo>,
        inputs: &ExternalInputs<'_>,
        outputs: &StageOutputs,
        row_dims: &[Dimension],
        reduced_dims: &[Dimension],
    ) -> Result<RowReduceProgram, Decline> {
        let nodes = stage.problem.nodes();
        let (prologue, prologue_values) = compile_prologue(
            &nodes[..reduce.index],
            extractor,
            inputs.primary.id,
            inputs.second.map(|spec| spec.id),
            row_dims,
            reduce.in_id,
        )?;

        let mut scalar_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
        let mut scalar_ids: Vec<TensorId> = vec![reduce.out_id];
        let mut epilogue_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
        let amax_offset = amax.map(|info| info.index);
        for (idx, node) in nodes.iter().enumerate().skip(reduce.index + 1) {
            if amax_offset == Some(idx) {
                continue;
            }
            let (op, dst) = single_map_output(node, extractor)?;
            classify_post_reduce_node(
                op,
                node,
                dst,
                reduced_dims,
                row_dims,
                &mut scalar_ids,
                &mut scalar_nodes,
                &mut epilogue_nodes,
            )?;
        }

        let (held_id, held_step_index) = resolve_held_value(
            &prologue_values,
            &epilogue_nodes,
            inputs.primary.id,
            outputs.side_out_id,
        )?;
        let aux_id = inputs.aux.map(|spec| spec.id);
        let (epilogue, selected_post_scalar, has_aux_input) = compile_epilogue(
            &epilogue_nodes,
            held_id,
            aux_id,
            &scalar_ids,
            outputs.out_id,
        )?;
        if aux_id.is_some() && !has_aux_input {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        let (scalar_post, has_scalar_input) = compile_scalar_post(
            &scalar_nodes,
            reduce.out_id,
            inputs.scalar,
            reduce.dim,
            selected_post_scalar,
        )?;
        if inputs.scalar.is_some() && !has_scalar_input {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }

        Ok(RowReduceProgram {
            monoid: reduce.monoid,
            prologue,
            scalar_post,
            epilogue,
            held_step_index,
            has_second_input: inputs.second.is_some(),
            has_aux_input,
            has_scalar_input,
            has_side_output: outputs.side_out_id.is_some(),
            has_amax_output: outputs.amax_out_id.is_some(),
        })
    }
}

fn resolve_held_value(
    prologue_values: &[(TensorId, MapOperand)],
    epilogue_nodes: &[(MapOp, &ProblemNode, TensorId)],
    primary_id: TensorId,
    side_out_id: Option<TensorId>,
) -> Result<(TensorId, Option<u8>), Decline> {
    let mut epilogue_pre_reads: Vec<TensorId> = Vec::new();
    for &(_, node, _) in epilogue_nodes {
        for &id in &node.inputs {
            if prologue_values.iter().any(|&(tid, _)| tid == id)
                && !epilogue_pre_reads.contains(&id)
            {
                epilogue_pre_reads.push(id);
            }
        }
    }
    let held_id = match (side_out_id, epilogue_pre_reads.as_slice()) {
        (Some(sid), []) => sid,
        (Some(sid), [eid]) if *eid == sid => sid,
        (None, [eid]) => *eid,
        (None, []) => primary_id,
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    match RowStorePreparer::lookup_map_operand(prologue_values, held_id, UNSUPPORTED_ROW_REDUCE)? {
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
    epilogue_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
) -> Result<(), Decline> {
    if dst.dims == reduced_dims {
        scalar_ids.push(dst.id);
        scalar_nodes.push((op, node, dst.id));
        return Ok(());
    }
    if dst.dims == row_dims {
        epilogue_nodes.push((op, node, dst.id));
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

fn compile_prologue(
    nodes: &[ProblemNode],
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    second_id: Option<TensorId>,
    row_dims: &[Dimension],
    reduce_in_id: TensorId,
) -> Result<(MapProgram, Vec<(TensorId, MapOperand)>), Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(primary_id, MapOperand::Input(0))];
    if let Some(second) = second_id {
        values.push((second, MapOperand::Input(1)));
    }
    let input_count = 1 + usize::from(second_id.is_some());

    for node in nodes {
        let (op, dst) = single_map_output(node, extractor)?;
        extractor.operand_with_dims(dst.id, row_dims, UNSUPPORTED_ROW_REDUCE)?;
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                RowStorePreparer::lookup_map_operand(&values, id, UNSUPPORTED_ROW_REDUCE)
            })?;
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst.id, MapOperand::Step(idx)));
    }

    let target =
        RowStorePreparer::lookup_map_operand(&values, reduce_in_id, UNSUPPORTED_ROW_REDUCE)?;
    let program = RowStorePreparer::finish_map_program(
        input_count,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, values))
}

fn compile_scalar_post(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    reduce_out_id: TensorId,
    scalar_id: Option<TensorId>,
    reduce_dim: Dimension,
    target_id: Option<TensorId>,
) -> Result<(MapProgram, bool), Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(reduce_out_id, MapOperand::Input(0))];
    let mut used_scalar = false;

    for &(op, node, dst_id) in nodes {
        let resolve = |id: TensorId| -> Result<MapOperand, Decline> {
            if let Ok(operand) =
                RowStorePreparer::lookup_map_operand(&values, id, UNSUPPORTED_ROW_REDUCE)
            {
                return Ok(operand);
            }
            if scalar_id == Some(id) {
                used_scalar = true;
                return Ok(MapOperand::Input(1));
            }
            Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            })
        };
        let step = match op {
            MapOp::DivExtent { dim } => compile_div_extent_step(dim, reduce_dim, node, resolve)?,
            _ => RowStorePreparer::compile_map_step(
                op,
                &node.inputs,
                UNSUPPORTED_ROW_REDUCE,
                resolve,
            )?,
        };
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst_id, MapOperand::Step(idx)));
    }

    let target = RowStorePreparer::lookup_map_operand(
        &values,
        target_id.unwrap_or(reduce_out_id),
        UNSUPPORTED_ROW_REDUCE,
    )?;
    let program = RowStorePreparer::finish_map_program(
        SCALAR_POST_INPUT_COUNT,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        used_scalar,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, used_scalar))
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
        rhs: MapOperand::Input(2),
    })
}

fn compile_epilogue(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    held_id: TensorId,
    aux_id: Option<TensorId>,
    scalar_ids: &[TensorId],
    out_id: TensorId,
) -> Result<(MapProgram, Option<TensorId>, bool), Decline> {
    if nodes.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(held_id, MapOperand::Input(0))];
    let mut selected_scalar: Option<TensorId> = None;
    let mut used_aux = false;

    for &(op, node, dst_id) in nodes {
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                resolve_epilogue_operand(
                    id,
                    &values,
                    aux_id,
                    scalar_ids,
                    &mut selected_scalar,
                    &mut used_aux,
                )
            })?;
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst_id, MapOperand::Step(idx)));
    }

    let target = RowStorePreparer::lookup_map_operand(&values, out_id, UNSUPPORTED_ROW_REDUCE)?;
    let input_count = match used_aux {
        true => EPILOGUE_AUX_INPUT_COUNT,
        false => EPILOGUE_BASE_INPUT_COUNT,
    };
    let program = RowStorePreparer::finish_map_program(
        input_count,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, selected_scalar, used_aux))
}

fn resolve_epilogue_operand(
    id: TensorId,
    values: &[(TensorId, MapOperand)],
    aux_id: Option<TensorId>,
    scalar_ids: &[TensorId],
    selected_scalar: &mut Option<TensorId>,
    used_aux: &mut bool,
) -> Result<MapOperand, Decline> {
    if let Ok(operand) = RowStorePreparer::lookup_map_operand(values, id, UNSUPPORTED_ROW_REDUCE) {
        return Ok(operand);
    }
    if aux_id == Some(id) {
        *used_aux = true;
        return Ok(MapOperand::Input(2));
    }
    if scalar_ids.contains(&id) {
        if let Some(prev) = *selected_scalar
            && prev != id
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        *selected_scalar = Some(id);
        return Ok(MapOperand::Input(1));
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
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
