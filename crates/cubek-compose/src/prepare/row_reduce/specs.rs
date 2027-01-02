//! Structural extraction, operand validation, width settlement, and staging traffic for fused
//! row-reduction stages ([`RowReduceSpecs`]).

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
use cubek_microkernel::row_reduce::{B, RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::{ExtractedOperand, StageExtractor};
use crate::prepare::row_reduce::compiler::{
    AmaxNodeInfo, ExternalInputs, ReduceNodeInfo, RowReduceCompiler, StageOutputs,
};
use crate::prepare::row_store::RowStorePreparer;

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const NON_FLOAT_ELEMENT: &str = "row-reduce microkernels require floating-point input elements";
const AUX_ELEMENT_MISMATCH: &str =
    "row-reduce auxiliary input element must match the primary input element";
const OUTPUT_ELEMENT_MISMATCH: &str =
    "plain row-reduce output element must match the input floating-point element";
const EMPTY_ROW_DIM: &str = "row-reduce requires a non-empty reduced dimension";

/// Extracted geometry, compiled `Map -> Reduce -> Map` program, element type, and output storage
/// layout of a fused row-reduction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowReduceSpecs {
    /// Compiled `Map -> Reduce -> Map` bytecode executed on each row.
    pub program: RowReduceProgram,
    /// Number of independent batch entries.
    pub batch_count: usize,
    /// Number of rows per batch entry.
    pub row_count: usize,
    /// Number of elements along the reduced row dimension.
    pub dim_count: usize,
    /// Floating-point element type shared by primary and optional auxiliary inputs.
    pub element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

impl RowReduceSpecs {
    /// Structurally extracts and compiles a fused
    /// `Map*(1..=2 in) -> Reduce(Monoid) -> Map* [+ Reduce(MaxAbs)]` `stage` into a
    /// [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a single trailing-dimension monoid
    /// reduction with plain unquantized native float inputs/side output, optional second prologue
    /// input, optional live side output, optional auxiliary and scalar inputs, optional plain
    /// native 4-byte full-space `MaxAbs` output, and a supported [`RowStore`] output scheme.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let (reduce, amax) = find_reduce_nodes(stage)?;
        let outputs = classify_stage_outputs(stage, &extractor, &reduce, amax)?;
        let out_operand = extractor.extract_operand(outputs.out_id, UNSUPPORTED_ROW_REDUCE)?;
        let row_dims = out_operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE)?;
        let Some((&last_dim, reduced_dims)) = row_dims.split_last() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        if last_dim != reduce.dim {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        extractor.operand_with_dims(reduce.out_id, reduced_dims, UNSUPPORTED_ROW_REDUCE)?;

        let inputs = classify_external_inputs(stage, &extractor, &reduce, amax, row_dims)?;
        let element = validate_elements(&extractor, &inputs, outputs.side_out_id, row_dims)?;
        let out_binding = out_operand.binding_or(UNSUPPORTED_ROW_REDUCE)?;
        let space = stage.problem.space();
        let dim_count = space.extent(reduce.dim);
        if dim_count == 0 {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        }
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;
        if store == RowStore::Plain {
            out_operand.native_elem_matching(element, OUTPUT_ELEMENT_MISMATCH)?;
        }

        let program = RowReduceCompiler::compile(
            stage,
            &extractor,
            &reduce,
            amax,
            &inputs,
            &outputs,
            row_dims,
            reduced_dims,
        )?;
        let (batch_count, row_count) = split_batch_and_rows(space, reduced_dims);

        Ok(Self {
            program,
            batch_count,
            row_count,
            dim_count,
            element,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Builds the canonical row-reduce space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            vec![(B, self.batch_count)],
            self.store.rows_dimensions(self.row_count),
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for this row reduction.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> RowReduceWorkItem {
        let lane_count = RowStorePreparer::widest_row_lane_count(
            hw,
            stage,
            self.element,
            RowReduceOperand::Input,
            RowReduceOperand::along_run(self.dim_count, self.program),
        );
        RowReduceWorkItem {
            program: self.program,
            element: self.element,
            dim_count: self.dim_count,
            store: self.store,
            lane_count,
        }
    }

    /// Settles the vector width against `vectorize`, stage binding alignments, and overhang masks.
    pub fn settled_width(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        partitioning: &Partitioning,
        vectorize: impl FnOnce(&mut Vectorization<RowReduceOperand>),
    ) -> usize {
        RowStorePreparer::settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            RowReduceOperand::active_for(self.program),
            vectorize,
        )
    }

    /// Returns total logical output elements across batch, row, and reduced dimensions.
    pub fn element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.row_count)
            .saturating_mul(self.dim_count)
    }

    /// Returns whether this row reduction can write directly into a caller-supplied sink without
    /// side-band outputs (`side_out` or `amax`).
    pub const fn supports_sink(&self) -> bool {
        !self.program.has_side_output && !self.program.has_amax_output
    }

    /// Computes single-stage global memory traffic for one cube covering `rows` rows with
    /// contiguous per-owner run length `run`.
    pub fn cube_staging(&self, rows: usize, run: usize) -> CubeStaging {
        let size = self.element.size();
        let ops = self.program.per_element_operation_count();
        let row_stream = GlobalStream::new((rows * self.dim_count * size) as u64, run * size);
        let aux_stream = GlobalStream::new((self.dim_count * size) as u64, run * size);
        let reads: Vec<GlobalStream> = core::iter::once(row_stream)
            .chain(self.program.has_second_input.then_some(row_stream))
            .chain(self.program.has_aux_input.then_some(aux_stream))
            .collect();
        let writes: Vec<GlobalStream> = core::iter::once(row_stream)
            .chain(self.program.has_side_output.then_some(row_stream))
            .collect();
        let drain_atomics = u64::from(self.program.has_amax_output) * rows as u64;
        RowStorePreparer::cube_staging(
            (ops * rows * self.dim_count) as f64,
            reads,
            writes,
            0,
            drain_atomics,
        )
    }
}

fn is_plain_native(scheme: &QuantScheme) -> bool {
    scheme.store == QuantStore::Native && scheme.levels().next().is_none()
}

fn require_plain_native<'a>(
    operand: ExtractedOperand<'a>,
    why: &'static str,
) -> Result<&'a OperandBindingSpec, Decline> {
    let binding = operand.binding_or(why)?;
    is_plain_native(&binding.scheme)
        .then_some(binding)
        .ok_or(Decline::Unserved { why })
}

fn find_reduce_nodes(stage: &StagePlan) -> Result<(ReduceNodeInfo, Option<AmaxNodeInfo>), Decline> {
    let mut found: Option<ReduceNodeInfo> = None;
    let mut amax: Option<AmaxNodeInfo> = None;
    for (index, node) in stage.problem.nodes().iter().enumerate() {
        record_stage_node(index, node, &mut found, &mut amax)?;
    }
    let reduce = found.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    Ok((reduce, amax))
}

fn record_stage_node(
    index: usize,
    node: &ProblemNode,
    found: &mut Option<ReduceNodeInfo>,
    amax: &mut Option<AmaxNodeInfo>,
) -> Result<(), Decline> {
    let Some(reduce) = node.problem.as_reduce() else {
        if amax.is_some() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        return node.problem.as_map().map(|_| ()).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    if reduce.runtime_k_input.is_some() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let (in_id, out_id) = node.unary_io().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    match (reduce.algebra, reduce.dims) {
        (Algebra::Monoid(monoid), [dim]) if found.is_none() && amax.is_none() => {
            set_reduce_node(found, index, monoid, *dim, in_id, out_id)
        }
        (Algebra::MaxAbs, dims) if !dims.is_empty() && found.is_some() && amax.is_none() => {
            set_amax_node(amax, index, in_id, out_id)
        }
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn set_reduce_node(
    found: &mut Option<ReduceNodeInfo>,
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
) -> Result<(), Decline> {
    *found = Some(ReduceNodeInfo {
        index,
        monoid,
        dim,
        in_id,
        out_id,
    });
    Ok(())
}

fn set_amax_node(
    amax: &mut Option<AmaxNodeInfo>,
    index: usize,
    in_id: TensorId,
    out_id: TensorId,
) -> Result<(), Decline> {
    *amax = Some(AmaxNodeInfo {
        index,
        in_id,
        out_id,
    });
    Ok(())
}

fn classify_stage_outputs(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    reduce: &ReduceNodeInfo,
    amax: Option<AmaxNodeInfo>,
) -> Result<StageOutputs, Decline> {
    let nodes = stage.problem.nodes();
    let mut out_id: Option<TensorId> = None;
    let mut side_out_id: Option<TensorId> = None;
    let mut amax_out_id: Option<TensorId> = None;

    for &id in stage.problem.outputs() {
        let producer = nodes
            .iter()
            .position(|node| node.outputs.contains(&id))
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            })?;
        record_stage_output(
            id,
            producer,
            reduce.index,
            amax,
            &mut out_id,
            &mut side_out_id,
            &mut amax_out_id,
        )?;
    }

    let out_id = out_id.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    validate_amax_output(extractor, amax, amax_out_id, out_id)?;
    Ok(StageOutputs {
        out_id,
        side_out_id,
        amax_out_id,
    })
}

fn validate_amax_output(
    extractor: &StageExtractor<'_>,
    amax: Option<AmaxNodeInfo>,
    amax_out_id: Option<TensorId>,
    out_id: TensorId,
) -> Result<(), Decline> {
    let Some(info) = amax else {
        return Ok(());
    };
    let amax_spec = extractor.extract_operand(info.out_id, UNSUPPORTED_ROW_REDUCE)?;
    let binding = require_plain_native(amax_spec, UNSUPPORTED_ROW_REDUCE)?;
    let is_plain_four_byte = matches!(
        binding.storage_elem,
        ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
    );
    if amax_out_id != Some(info.out_id)
        || info.in_id != out_id
        || !amax_spec.spec.dims.is_empty()
        || !is_plain_four_byte
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok(())
}

fn record_stage_output(
    id: TensorId,
    producer: usize,
    reduce_index: usize,
    amax: Option<AmaxNodeInfo>,
    out_id: &mut Option<TensorId>,
    side_out_id: &mut Option<TensorId>,
    amax_out_id: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if amax.is_some_and(|info| info.out_id == id) {
        return set_unique_slot(amax_out_id, id);
    }
    match producer.cmp(&reduce_index) {
        core::cmp::Ordering::Less => set_unique_slot(side_out_id, id),
        core::cmp::Ordering::Greater => set_unique_slot(out_id, id),
        core::cmp::Ordering::Equal => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn set_unique_slot(slot: &mut Option<TensorId>, id: TensorId) -> Result<(), Decline> {
    match slot.replace(id) {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
        None => Ok(()),
    }
}

fn classify_external_inputs<'a>(
    stage: &'a StagePlan,
    extractor: &StageExtractor<'a>,
    reduce: &ReduceNodeInfo,
    amax: Option<AmaxNodeInfo>,
    row_dims: &[Dimension],
) -> Result<ExternalInputs<'a>, Decline> {
    let nodes = stage.problem.nodes();
    let prologue_reads = collect_phase_reads(&nodes[..reduce.index], Some(reduce.in_id), None);
    let epilogue_reads = collect_phase_reads(
        &nodes[reduce.index + 1..],
        None,
        amax.map(|info| info.index - (reduce.index + 1)),
    );

    let mut prologue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut epilogue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut scalar: Option<TensorId> = None;

    for &id in stage.problem.inputs() {
        let operand = extractor.extract_operand(id, UNSUPPORTED_ROW_REDUCE)?;
        push_external_input(
            operand,
            &prologue_reads,
            &epilogue_reads,
            &mut prologue_tensors,
            &mut epilogue_tensors,
            &mut scalar,
        )?;
    }

    let (primary, second) = match prologue_tensors.as_slice() {
        [primary] => (*primary, None),
        [primary, second] => (*primary, Some(*second)),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    let aux = match epilogue_tensors.as_slice() {
        [] => None,
        [aux] => Some(*aux),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };

    primary.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    second.map_or(Ok(()), |op| {
        op.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)
    })?;
    if let Some(aux_op) = aux
        && (aux_op.spec.dims.last().copied() != Some(reduce.dim)
            || !aux_op.spec.dims.iter().all(|dim| row_dims.contains(dim)))
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }

    Ok(ExternalInputs {
        primary: primary.spec,
        second: second.map(|op| op.spec),
        aux: aux.map(|op| op.spec),
        scalar,
    })
}

fn collect_phase_reads(
    nodes: &[ProblemNode],
    extra: Option<TensorId>,
    skip_index: Option<usize>,
) -> Vec<TensorId> {
    let mut reads: Vec<TensorId> = extra.into_iter().collect();
    for (idx, node) in nodes.iter().enumerate() {
        if skip_index == Some(idx) {
            continue;
        }
        reads.extend(node.inputs.iter().copied());
    }
    reads
}

fn push_external_input<'a>(
    operand: ExtractedOperand<'a>,
    prologue_reads: &[TensorId],
    epilogue_reads: &[TensorId],
    prologue_tensors: &mut Vec<ExtractedOperand<'a>>,
    epilogue_tensors: &mut Vec<ExtractedOperand<'a>>,
    scalar: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE).is_err() {
        return set_unique_slot(scalar, operand.spec.id);
    }
    let id = operand.spec.id;
    if prologue_reads.contains(&id) {
        if !epilogue_tensors.is_empty() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        prologue_tensors.push(operand);
        return Ok(());
    }
    if epilogue_reads.contains(&id) {
        epilogue_tensors.push(operand);
        return Ok(());
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn validate_elements(
    extractor: &StageExtractor<'_>,
    inputs: &ExternalInputs<'_>,
    side_out_id: Option<TensorId>,
    row_dims: &[Dimension],
) -> Result<ElemType, Decline> {
    let primary_op = extractor.extract_operand(inputs.primary.id, UNSUPPORTED_ROW_REDUCE)?;
    let primary_binding = require_plain_native(primary_op, UNSUPPORTED_ROW_REDUCE)?;
    let elem = RowStorePreparer::require_float(primary_binding.storage_elem, NON_FLOAT_ELEMENT)?;
    validate_optional_input_elem(extractor, inputs.second, elem)?;
    validate_optional_input_elem(extractor, inputs.aux, elem)?;
    validate_optional_side_out(extractor, side_out_id, elem, row_dims)?;
    Ok(elem)
}

fn validate_optional_input_elem(
    extractor: &StageExtractor<'_>,
    spec: Option<&OperandSpec>,
    elem: ElemType,
) -> Result<(), Decline> {
    let Some(spec) = spec else {
        return Ok(());
    };
    let op = extractor.extract_operand(spec.id, UNSUPPORTED_ROW_REDUCE)?;
    require_plain_native(op, UNSUPPORTED_ROW_REDUCE)?;
    op.elem_matching(elem, AUX_ELEMENT_MISMATCH)?;
    Ok(())
}

fn validate_optional_side_out(
    extractor: &StageExtractor<'_>,
    side_out_id: Option<TensorId>,
    elem: ElemType,
    row_dims: &[Dimension],
) -> Result<(), Decline> {
    let Some(side_id) = side_out_id else {
        return Ok(());
    };
    let side_op = extractor.extract_operand(side_id, UNSUPPORTED_ROW_REDUCE)?;
    side_op.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    require_plain_native(side_op, UNSUPPORTED_ROW_REDUCE)?;
    side_op.elem_matching(elem, OUTPUT_ELEMENT_MISMATCH)?;
    Ok(())
}

fn split_batch_and_rows(space: &Space, leading: &[Dimension]) -> (usize, usize) {
    match leading.split_last() {
        None => (1, 1),
        Some((&row_dim, batch_dims)) => (
            batch_dims
                .iter()
                .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d))),
            space.extent(row_dim),
        ),
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::quant::scheme::{
        BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubecl::tile::{Monoid, Space};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::{OperandBindingSpec, TensorId};

    use super::RowReduceSpecs;
    use crate::plan::ExecutionPlan;
    use crate::planning::StagePlan;
    use crate::problem::{MapOp, ProblemComposition};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F64: ElemType = ElemType::Float(FloatKind::F64);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn scaled_f16() -> QuantScheme {
        QuantScheme::new(QuantValue::F16, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)])
    }

    fn plan_stage(pc: ProblemComposition, bindings: &[OperandBindingSpec]) -> StagePlan {
        ExecutionPlan::plan(&devices::h100(), pc, bindings)
            .expect("plans")
            .stages()[0]
            .clone()
    }

    fn assert_unserved(pc: ProblemComposition, bindings: &[OperandBindingSpec]) {
        let stage = plan_stage(pc, bindings);
        let err = RowReduceSpecs::extract(&stage).expect_err("expected Unserved decline");
        assert!(!err.is_broken());
    }

    fn add_rms_norm_plain_stage(
        with_weight: bool,
        with_side_out: bool,
        amax_elem: Option<ElemType>,
        reverse_outputs: bool,
    ) -> StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 5), (K, 256)]));
        let (x, r) = (pc.input(&[M, K]), pc.input(&[M, K]));
        let weight = with_weight.then(|| pc.input(&[K]));
        let eps = pc.scalar();
        let added = pc.map(MapOp::Add, &[x, r]);
        let sq = pc.map(MapOp::Mul, &[added, added]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[added, rsqrt]);
        let out = weight.map_or(norm, |w| pc.map(MapOp::Mul, &[norm, w]));
        let amax = amax_elem.map(|elem| (pc.reduce(out, Algebra::MaxAbs, &[M, K]), elem));
        let mut outs: Vec<_> = with_side_out
            .then_some(added)
            .into_iter()
            .chain(core::iter::once(out))
            .chain(amax.map(|(id, _)| id))
            .collect();
        if reverse_outputs {
            outs.reverse();
        }
        for id in outs {
            pc.output(id);
        }
        pc.dynamic(&[M]);
        let bindings: Vec<_> = [
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(r, F16),
            OperandBindingSpec::plain(out, F16),
        ]
        .into_iter()
        .chain(weight.map(|w| OperandBindingSpec::plain(w, F16)))
        .chain(with_side_out.then(|| OperandBindingSpec::plain(added, F16)))
        .chain(amax.map(|(id, elem)| OperandBindingSpec::plain(id, elem)))
        .collect();
        plan_stage(pc, &bindings)
    }

    fn max_center_amax_pc() -> (ProblemComposition, TensorId, TensorId, TensorId) {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = pc.input(&[M, K]);
        let row_max = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, row_max]);
        let amax = pc.reduce(out, Algebra::MaxAbs, &[M, K]);
        pc.output(out).output(amax);
        (pc, x, out, amax)
    }

    #[test]
    fn extracts_add_rms_norm_with_side_out_and_amax() {
        let stage = add_rms_norm_plain_stage(true, true, Some(U32), true);
        let specs = RowReduceSpecs::extract(&stage).expect("extracts");
        assert!(specs.program.has_second_input && specs.program.has_aux_input);
        assert!(specs.program.has_scalar_input && specs.program.has_side_output);
        assert!(specs.program.has_amax_output);
        assert_eq!(specs.program.held_step_index, Some(0));
    }

    #[test]
    fn extracts_add_rms_norm_with_f32_amax() {
        let stage = add_rms_norm_plain_stage(false, false, Some(F32), false);
        let specs = RowReduceSpecs::extract(&stage).expect("extracts");
        assert!(specs.program.has_amax_output && !specs.supports_sink());
    }

    #[test]
    fn cube_staging_counts_extra_streams_and_drain_atomics() {
        let stage = add_rms_norm_plain_stage(true, true, Some(U32), false);
        let staging = RowReduceSpecs::extract(&stage)
            .expect("extracts")
            .cube_staging(4, 256);
        assert_eq!(
            (
                staging.reads.len(),
                staging.writes.len(),
                staging.drain_atomics
            ),
            (3, 2, 4)
        );
    }

    #[test]
    fn extracts_unscaled_add_rms_norm_with_side_out() {
        let stage = add_rms_norm_plain_stage(false, true, None, false);
        let specs = RowReduceSpecs::extract(&stage).expect("extracts");
        assert!(specs.program.has_second_input && specs.program.has_side_output);
        assert!(!specs.program.has_aux_input && !specs.program.has_amax_output);
    }

    #[test]
    fn declines_plain_output_element_mismatch() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, m]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    #[test]
    fn declines_zero_reduced_dimension() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 0)]));
        let x = pc.input(&[M, K]);
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, m]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    #[test]
    fn declines_amax_on_non_primary_tensor() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, r) = (pc.input(&[M, K]), pc.input(&[M, K]));
        let added = pc.map(MapOp::Add, &[x, r]);
        let m = pc.reduce(added, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[added, m]);
        let amax = pc.reduce(added, Algebra::MaxAbs, &[M, K]);
        pc.output(added).output(out).output(amax);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(added, F32),
                OperandBindingSpec::plain(out, F32),
                OperandBindingSpec::plain(amax, F32),
            ],
        );
    }

    #[test]
    fn declines_amax_with_f16_element() {
        let (pc, x, out, amax) = max_center_amax_pc();
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
                OperandBindingSpec::plain(amax, F16),
            ],
        );
    }

    #[test]
    fn declines_amax_with_f64_element() {
        let (pc, x, out, amax) = max_center_amax_pc();
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
                OperandBindingSpec::plain(amax, F64),
            ],
        );
    }

    #[test]
    fn declines_amax_with_quantized_scheme() {
        let (pc, x, out, amax) = max_center_amax_pc();
        let quantized = QuantScheme::new(QuantValue::F32, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
                OperandBindingSpec::stored(amax, F32, quantized),
            ],
        );
    }

    #[test]
    fn declines_more_than_two_prologue_inputs() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, y, z) = (pc.input(&[M, K]), pc.input(&[M, K]), pc.input(&[M, K]));
        let xy = pc.map(MapOp::Add, &[x, y]);
        let xyz = pc.map(MapOp::Add, &[xy, z]);
        let m = pc.reduce(xyz, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[xyz, m]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(y, F32),
                OperandBindingSpec::plain(z, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    #[test]
    fn declines_more_than_one_epilogue_input() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, w0, w1) = (pc.input(&[M, K]), pc.input(&[K]), pc.input(&[K]));
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let c = pc.map(MapOp::Sub, &[x, m]);
        let s = pc.map(MapOp::Mul, &[c, w0]);
        let out = pc.map(MapOp::Add, &[s, w1]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(w0, F32),
                OperandBindingSpec::plain(w1, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }

    fn two_input_max_center_pc(
        with_side_out: bool,
    ) -> (ProblemComposition, TensorId, TensorId, TensorId, TensorId) {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, r) = (pc.input(&[M, K]), pc.input(&[M, K]));
        let added = pc.map(MapOp::Add, &[x, r]);
        let m = pc.reduce(added, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[added, m]);
        if with_side_out {
            pc.output(added);
        }
        pc.output(out);
        (pc, x, r, added, out)
    }

    #[test]
    fn declines_mismatched_second_input_element() {
        let (pc, x, r, _, out) = two_input_max_center_pc(false);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }

    #[test]
    fn declines_mismatched_side_out_element() {
        let (pc, x, r, added, out) = two_input_max_center_pc(true);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(r, F16),
                OperandBindingSpec::plain(added, F32),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }

    #[test]
    fn declines_quantized_primary_input() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = pc.input(&[M, K]);
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, m]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::stored(x, F16, scaled_f16()),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }

    #[test]
    fn declines_quantized_second_input() {
        let (pc, x, r, _, out) = two_input_max_center_pc(false);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::stored(r, F16, scaled_f16()),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }

    #[test]
    fn declines_quantized_aux_input() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, w) = (pc.input(&[M, K]), pc.input(&[K]));
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let c = pc.map(MapOp::Sub, &[x, m]);
        let out = pc.map(MapOp::Mul, &[c, w]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::stored(w, F16, scaled_f16()),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }

    #[test]
    fn declines_scaled_native_side_out() {
        let (pc, x, r, added, out) = two_input_max_center_pc(true);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(r, F16),
                OperandBindingSpec::stored(added, F16, scaled_f16()),
                OperandBindingSpec::plain(out, F16),
            ],
        );
    }
}
