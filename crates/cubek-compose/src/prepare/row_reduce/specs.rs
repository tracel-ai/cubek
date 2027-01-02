//! Structural extraction, operand validation, width settlement, and staging traffic for fused
//! single- and two-pass row-reduction stages ([`RowReduceSpecs`]).

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
use cubek_microkernel::map::MAX_MAP_SCALAR_COUNT;
use cubek_microkernel::row_reduce::{
    B, MAX_ROW_REDUCE_AUX_COUNT, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::{ExtractedOperand, StageExtractor};
use crate::prepare::row_reduce::compiler::{
    AmaxNodeInfo, ExternalInputs, PhaseNodeIndices, ReduceNodeInfo, RowReduceCompiler, StageOutputs,
};
use crate::prepare::row_store::RowStorePreparer;

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const NON_FLOAT_ELEMENT: &str = "row-reduce microkernels require floating-point input elements";
const AUX_ELEMENT_MISMATCH: &str =
    "row-reduce auxiliary input element must match the primary input element";
const SIDE_OUTPUT_ELEMENT_MISMATCH: &str =
    "row-reduce side output element must match the input floating-point element";
const NON_FLOAT_OUTPUT: &str = "plain row-reduce output must be a native floating-point element";
const EMPTY_ROW_DIM: &str = "row-reduce requires a non-empty reduced dimension";

/// Extracted geometry, compiled single- or two-pass row-reduction program, element types, and
/// output storage layout of a fused row-reduction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowReduceSpecs {
    /// Compiled single- or two-pass row-reduction bytecode executed on each row.
    pub program: RowReduceProgram,
    /// Number of independent batch entries.
    pub batch_count: usize,
    /// Number of rows per batch entry.
    pub row_count: usize,
    /// Number of elements along the reduced row dimension.
    pub dim_count: usize,
    /// Floating-point element type shared by primary, secondary, and auxiliary inputs.
    pub element: ElemType,
    /// Output storage element type (`ElemType` of the primary output binding).
    pub out_element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Per-aux flag indicating whether aux slot `i` broadcasts across rows (omits the row axis).
    pub aux_is_row_broadcast: [bool; MAX_ROW_REDUCE_AUX_COUNT],
    /// Output row storage layout.
    pub store: RowStore,
}

impl RowReduceSpecs {
    /// Structurally extracts and compiles a fused single- or two-pass float row-reduction `stage`
    /// into a [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a 1- or 2-pass trailing-dimension
    /// monoid reduction with plain unquantized native float inputs/side output, optional second
    /// prologue input, optional live side output, up to [`MAX_ROW_REDUCE_AUX_COUNT`] auxiliary
    /// inputs, up to [`MAX_MAP_SCALAR_COUNT`] runtime scalars, optional plain native 4-byte
    /// full-space `MaxAbs` output, and a supported [`RowStore`] output scheme.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let (first, second, amax) = find_reduce_nodes(stage)?;
        let outputs = classify_stage_outputs(stage, &extractor, &first, second.as_ref(), amax)?;
        let out_operand = extractor.extract_operand(outputs.out_id, UNSUPPORTED_ROW_REDUCE)?;
        let row_dims = out_operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE)?;
        let Some((&last_dim, reduced_dims)) = row_dims.split_last() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        if last_dim != first.dim {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        extractor.operand_with_dims(first.out_id, reduced_dims, UNSUPPORTED_ROW_REDUCE)?;
        if let Some(ref second_info) = second {
            if second_info.dim != first.dim {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCE,
                });
            }
            extractor.operand_with_dims(second_info.in_id, row_dims, UNSUPPORTED_ROW_REDUCE)?;
            extractor.operand_with_dims(
                second_info.out_id,
                reduced_dims,
                UNSUPPORTED_ROW_REDUCE,
            )?;
        }

        let phases = PhaseNodeIndices::partition(
            stage.problem.nodes(),
            &first,
            second.as_ref(),
            amax,
            outputs.side_out_id,
        );
        let inputs = classify_external_inputs(
            stage,
            &extractor,
            &first,
            second.as_ref(),
            &phases,
            row_dims,
        )?;
        let element = validate_elements(&extractor, &inputs, outputs.side_out_id, row_dims)?;
        let out_binding = out_operand.binding_or(UNSUPPORTED_ROW_REDUCE)?;
        let space = stage.problem.space();
        let dim_count = space.extent(first.dim);
        if dim_count == 0 {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        }
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;
        if store == RowStore::Plain {
            require_plain_native(out_operand, UNSUPPORTED_ROW_REDUCE)?;
            RowStorePreparer::require_float(out_binding.storage_elem, NON_FLOAT_OUTPUT)?;
        }

        let program = RowReduceCompiler::compile(
            stage,
            &extractor,
            &first,
            second.as_ref(),
            &phases,
            &inputs,
            &outputs,
            row_dims,
            reduced_dims,
        )?;
        let (batch_count, row_count) = split_batch_and_rows(space, reduced_dims);
        let row_dim = reduced_dims.last().copied();
        let mut aux_is_row_broadcast = [false; MAX_ROW_REDUCE_AUX_COUNT];
        for (idx, aux_spec) in inputs.aux.iter().enumerate() {
            aux_is_row_broadcast[idx] = row_dim.is_none_or(|r| !aux_spec.dims.contains(&r));
        }

        Ok(Self {
            program,
            batch_count,
            row_count,
            dim_count,
            element,
            out_element: out_binding.storage_elem,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            aux_is_row_broadcast,
            store,
        })
    }

    /// Floating-point element written by the epilogue: `self.out_element` under plain stores, or
    /// `self.element` when staging into shared memory for an encoded store.
    pub const fn write_element(&self) -> ElemType {
        match self.store {
            RowStore::Plain => self.out_element,
            RowStore::Scaled | RowStore::Packed { .. } => self.element,
        }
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
        let write_element = self.write_element();
        let lane_count = RowStorePreparer::widest_row_lane_count(
            hw,
            stage,
            self.element,
            write_element,
            RowReduceOperand::Input,
            RowReduceOperand::along_run(self.dim_count, self.program),
        );
        RowReduceWorkItem {
            program: self.program,
            element: self.element,
            out_element: write_element,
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
            self.write_element(),
            self.store,
            partitioning,
            RowReduceOperand::Input,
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
        let in_size = self.element.size();
        let out_size = self.out_elem_size_bytes;
        let ops = self.program.per_element_operation_count();
        let in_row_stream =
            GlobalStream::new((rows * self.dim_count * in_size) as u64, run * in_size);
        let broadcast_aux_stream =
            GlobalStream::new((self.dim_count * in_size) as u64, run * in_size);
        let out_row_stream =
            GlobalStream::new((rows * self.dim_count * out_size) as u64, run * out_size);
        let aux_streams =
            (0..self.program.aux_input_count).map(|idx| match self.aux_is_row_broadcast[idx] {
                true => broadcast_aux_stream,
                false => in_row_stream,
            });
        let reads: Vec<GlobalStream> = core::iter::once(in_row_stream)
            .chain(self.program.has_second_input.then_some(in_row_stream))
            .chain(aux_streams)
            .collect();
        let writes: Vec<GlobalStream> = core::iter::once(out_row_stream)
            .chain(self.program.has_side_output.then_some(in_row_stream))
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

fn find_reduce_nodes(
    stage: &StagePlan,
) -> Result<(ReduceNodeInfo, Option<ReduceNodeInfo>, Option<AmaxNodeInfo>), Decline> {
    let mut first: Option<ReduceNodeInfo> = None;
    let mut second: Option<ReduceNodeInfo> = None;
    let mut amax: Option<AmaxNodeInfo> = None;
    for (index, node) in stage.problem.nodes().iter().enumerate() {
        record_stage_node(index, node, &mut first, &mut second, &mut amax)?;
    }
    let first = first.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    Ok((first, second, amax))
}

fn record_stage_node(
    index: usize,
    node: &ProblemNode,
    first: &mut Option<ReduceNodeInfo>,
    second: &mut Option<ReduceNodeInfo>,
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
        (Algebra::Monoid(monoid), [dim]) if first.is_none() && amax.is_none() => {
            set_reduce_node(first, index, monoid, *dim, in_id, out_id)
        }
        (Algebra::Monoid(monoid), [dim])
            if first.is_some() && second.is_none() && amax.is_none() =>
        {
            set_reduce_node(second, index, monoid, *dim, in_id, out_id)
        }
        (Algebra::MaxAbs, dims) if !dims.is_empty() && first.is_some() && amax.is_none() => {
            set_amax_node(amax, index, in_id, out_id)
        }
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn set_reduce_node(
    slot: &mut Option<ReduceNodeInfo>,
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
) -> Result<(), Decline> {
    *slot = Some(ReduceNodeInfo {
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
    first: &ReduceNodeInfo,
    second: Option<&ReduceNodeInfo>,
    amax: Option<AmaxNodeInfo>,
) -> Result<StageOutputs, Decline> {
    let nodes = stage.problem.nodes();
    let last_reduce_index = second.map_or(first.index, |info| info.index);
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
            first.index,
            last_reduce_index,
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

#[allow(clippy::too_many_arguments, reason = "internal output classifier")]
fn record_stage_output(
    id: TensorId,
    producer: usize,
    first_reduce_index: usize,
    last_reduce_index: usize,
    amax: Option<AmaxNodeInfo>,
    out_id: &mut Option<TensorId>,
    side_out_id: &mut Option<TensorId>,
    amax_out_id: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if amax.is_some_and(|info| info.out_id == id) {
        return set_unique_slot(amax_out_id, id);
    }
    if producer < first_reduce_index {
        return set_unique_slot(side_out_id, id);
    }
    if producer > last_reduce_index {
        return set_unique_slot(out_id, id);
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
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
    first: &ReduceNodeInfo,
    second: Option<&ReduceNodeInfo>,
    phases: &PhaseNodeIndices,
    row_dims: &[Dimension],
) -> Result<ExternalInputs<'a>, Decline> {
    let nodes = stage.problem.nodes();
    let prologue_reads = collect_indexed_reads(nodes, &phases.prologue, Some(first.in_id));
    let mid_reads = collect_indexed_reads(nodes, &phases.mid, second.map(|info| info.in_id));
    let epilogue_reads = collect_indexed_reads(nodes, &phases.epilogue, None);

    let mut stage_inputs: Vec<TensorId> = stage.problem.inputs().to_vec();
    stage_inputs.sort_by_key(|id| id.index());

    let mut prologue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut epilogue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut scalars: Vec<TensorId> = Vec::new();

    for id in stage_inputs {
        let operand = extractor.extract_operand(id, UNSUPPORTED_ROW_REDUCE)?;
        push_external_input(
            operand,
            &prologue_reads,
            &mid_reads,
            &epilogue_reads,
            &mut prologue_tensors,
            &mut epilogue_tensors,
            &mut scalars,
        )?;
    }

    let (primary, second_input) = match prologue_tensors.as_slice() {
        [primary] => (*primary, None),
        [primary, second_input] => (*primary, Some(*second_input)),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    if epilogue_tensors.len() > MAX_ROW_REDUCE_AUX_COUNT || scalars.len() > MAX_MAP_SCALAR_COUNT {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }

    validate_row_input(primary, row_dims)?;
    if let Some(op) = second_input {
        validate_row_input(op, row_dims)?;
    }
    for &aux_op in &epilogue_tensors {
        if aux_op.spec.projection != ProjectionKind::Direct
            || aux_op.spec.dims.last().copied() != Some(first.dim)
            || !is_ordered_subsequence(&aux_op.spec.dims, row_dims)
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    }

    Ok(ExternalInputs {
        primary: primary.spec,
        second: second_input.map(|op| op.spec),
        aux: epilogue_tensors.into_iter().map(|op| op.spec).collect(),
        scalars,
    })
}

fn validate_row_input(op: ExtractedOperand<'_>, row_dims: &[Dimension]) -> Result<(), Decline> {
    if op.spec.projection != ProjectionKind::Direct {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    op.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)
}

fn is_ordered_subsequence(needle: &[Dimension], haystack: &[Dimension]) -> bool {
    let mut rest = haystack;
    for &dim in needle {
        let Some(pos) = rest.iter().position(|&candidate| candidate == dim) else {
            return false;
        };
        rest = &rest[pos + 1..];
    }
    true
}

fn collect_indexed_reads(
    nodes: &[ProblemNode],
    indices: &[usize],
    extra: Option<TensorId>,
) -> Vec<TensorId> {
    let mut reads: Vec<TensorId> = extra.into_iter().collect();
    for &idx in indices {
        reads.extend(nodes[idx].inputs.iter().copied());
    }
    reads
}

#[allow(clippy::too_many_arguments, reason = "internal input classifier")]
fn push_external_input<'a>(
    operand: ExtractedOperand<'a>,
    prologue_reads: &[TensorId],
    mid_reads: &[TensorId],
    epilogue_reads: &[TensorId],
    prologue_tensors: &mut Vec<ExtractedOperand<'a>>,
    epilogue_tensors: &mut Vec<ExtractedOperand<'a>>,
    scalars: &mut Vec<TensorId>,
) -> Result<(), Decline> {
    if operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE).is_err() {
        scalars.push(operand.spec.id);
        return Ok(());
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
    if mid_reads.contains(&id) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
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
    for &aux in &inputs.aux {
        validate_optional_input_elem(extractor, Some(aux), elem)?;
    }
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
    side_op.elem_matching(elem, SIDE_OUTPUT_ELEMENT_MISMATCH)?;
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
        assert!(specs.program.has_second_input && specs.program.aux_input_count == 1);
        assert!(specs.program.scalar_count == 1 && specs.program.has_side_output);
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
        assert!(specs.program.aux_input_count == 0 && !specs.program.has_amax_output);
    }

    #[test]
    fn accepts_mixed_float_plain_output_and_declines_non_float() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, m]);
        pc.output(out);
        let stage = plan_stage(
            pc.clone(),
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        );
        let specs = RowReduceSpecs::extract(&stage).expect("mixed F16 -> F32 extracts");
        assert_eq!(specs.element, F16);
        assert_eq!(specs.out_element, F32);

        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, U32),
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
    fn declines_more_than_four_epilogue_inputs() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let (x, w0, w1, w2, w3, w4) = (
            pc.input(&[M, K]),
            pc.input(&[K]),
            pc.input(&[K]),
            pc.input(&[K]),
            pc.input(&[K]),
            pc.input(&[K]),
        );
        let m = pc.reduce(x, Monoid::Max, &[K]);
        let c = pc.map(MapOp::Sub, &[x, m]);
        let s0 = pc.map(MapOp::Mul, &[c, w0]);
        let s1 = pc.map(MapOp::Add, &[s0, w1]);
        let s2 = pc.map(MapOp::Add, &[s1, w2]);
        let s3 = pc.map(MapOp::Add, &[s2, w3]);
        let out = pc.map(MapOp::Add, &[s3, w4]);
        pc.output(out);
        assert_unserved(
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(w0, F32),
                OperandBindingSpec::plain(w1, F32),
                OperandBindingSpec::plain(w2, F32),
                OperandBindingSpec::plain(w3, F32),
                OperandBindingSpec::plain(w4, F32),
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

    #[test]
    fn extracts_two_pass_softmax_div_and_recip_mul_with_zero_scalars() {
        for use_recip in [false, true] {
            let mut pc = ProblemComposition::new(Space::new(&[(M, 5), (K, 111)]));
            let x = pc.input(&[M, K]);
            let row_max = pc.reduce(x, Monoid::Max, &[K]);
            let shifted = pc.map(MapOp::Sub, &[x, row_max]);
            let exp = pc.map(MapOp::Exp, &[shifted]);
            let denom = pc.reduce(exp, Monoid::Sum, &[K]);
            let out = if use_recip {
                let inv = pc.map(MapOp::Recip, &[denom]);
                pc.map(MapOp::Mul, &[exp, inv])
            } else {
                pc.map(MapOp::Div, &[exp, denom])
            };
            pc.output(out);
            let stage = plan_stage(
                pc,
                &[
                    OperandBindingSpec::plain(x, F32),
                    OperandBindingSpec::plain(out, F32),
                ],
            );
            let specs = RowReduceSpecs::extract(&stage).expect("softmax extracts");
            assert_eq!(specs.program.monoid, Monoid::Max);
            assert_eq!(specs.program.scalar_count, 0);
            assert_eq!(specs.program.aux_input_count, 0);
            let second = specs.program.second_pass.expect("second pass present");
            assert_eq!(second.monoid, Monoid::Sum);
            assert!(second.held_step_index.is_some());
            assert!(specs.program.has_valid_bounds());
        }
    }

    #[test]
    fn extracts_two_pass_log_softmax_both_forms_and_layer_norm() {
        // Form A: shifted - log(sum(exp(shifted)))
        let mut lsm_a = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = lsm_a.input(&[M, K]);
        let m = lsm_a.reduce(x, Monoid::Max, &[K]);
        let d = lsm_a.map(MapOp::Sub, &[x, m]);
        let e = lsm_a.map(MapOp::Exp, &[d]);
        let s = lsm_a.reduce(e, Monoid::Sum, &[K]);
        let ls = lsm_a.map(MapOp::Log, &[s]);
        let out = lsm_a.map(MapOp::Sub, &[d, ls]);
        lsm_a.output(out);
        let specs_a = RowReduceSpecs::extract(&plan_stage(
            lsm_a,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        ))
        .expect("log_softmax form A extracts");
        assert!(specs_a.program.second_pass.is_some());
        assert_eq!(specs_a.program.scalar_count, 0);

        // Form B: x - (m + log(sum(exp(x - m)))) using prev_scalar
        let mut lsm_b = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = lsm_b.input(&[M, K]);
        let m = lsm_b.reduce(x, Monoid::Max, &[K]);
        let d = lsm_b.map(MapOp::Sub, &[x, m]);
        let e = lsm_b.map(MapOp::Exp, &[d]);
        let s = lsm_b.reduce(e, Monoid::Sum, &[K]);
        let ls = lsm_b.map(MapOp::Log, &[s]);
        let lse = lsm_b.map(MapOp::Add, &[m, ls]);
        let out = lsm_b.map(MapOp::Sub, &[x, lse]);
        lsm_b.output(out);
        let specs_b = RowReduceSpecs::extract(&plan_stage(
            lsm_b,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        ))
        .expect("log_softmax form B extracts");
        let second_b = specs_b.program.second_pass.expect("second pass present");
        assert_eq!(second_b.held_step_index, None);
        assert_eq!(second_b.scalar_post.input_count, 3);

        // LayerNorm: 2 aux tiles (weight, bias) + 1 scalar (eps)
        let mut ln = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = ln.input(&[M, K]);
        let w = ln.input(&[K]);
        let b = ln.input(&[K]);
        let eps = ln.scalar();
        let sum = ln.reduce(x, Monoid::Sum, &[K]);
        let mean = ln.map(MapOp::DivExtent { dim: K }, &[sum]);
        let centered = ln.map(MapOp::Sub, &[x, mean]);
        let sq = ln.map(MapOp::Mul, &[centered, centered]);
        let var_sum = ln.reduce(sq, Monoid::Sum, &[K]);
        let var = ln.map(MapOp::DivExtent { dim: K }, &[var_sum]);
        let inv_std = ln.map(MapOp::RsqrtEps, &[var, eps]);
        let norm = ln.map(MapOp::Mul, &[centered, inv_std]);
        let scaled = ln.map(MapOp::Mul, &[norm, w]);
        let out = ln.map(MapOp::Add, &[scaled, b]);
        ln.output(out);
        let ln_specs = RowReduceSpecs::extract(&plan_stage(
            ln,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(w, F16),
                OperandBindingSpec::plain(b, F16),
                OperandBindingSpec::plain(out, F16),
            ],
        ))
        .expect("layer norm extracts");
        assert_eq!(ln_specs.program.aux_input_count, 2);
        assert_eq!(ln_specs.program.scalar_count, 1);
        assert!(ln_specs.program.second_pass.is_some());
    }

    #[test]
    fn extracts_hoisted_const_f32_multi_aux_broadcast_and_eight_scalars() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 64)]));
        let x = pc.input(&[M, K]);
        let w = pc.input(&[K]);
        let gate = pc.input(&[M, K]);
        let residual = pc.input(&[M, K]);
        let bias = pc.input(&[K]);
        let c_half = pc.map(MapOp::ConstF32(0.5f32.to_bits()), &[]);
        let scalars: [TensorId; 8] = core::array::from_fn(|_| pc.scalar());

        // Use scalar[0] in prologue, scalar[1] in scalar_post, and scalars[2..8] in epilogue.
        let xp = pc.map(MapOp::Add, &[x, scalars[0]]);
        let m = pc.reduce(xp, Monoid::Max, &[K]);
        let m_scaled = pc.map(MapOp::Add, &[m, scalars[1]]);
        let c = pc.map(MapOp::Sub, &[xp, m_scaled]);
        let t0 = pc.map(MapOp::Mul, &[c, c_half]);
        let t1 = pc.map(MapOp::Mul, &[t0, w]);
        let g = pc.map(MapOp::Silu, &[gate]);
        let t2 = pc.map(MapOp::Mul, &[t1, g]);
        let t3 = pc.map(MapOp::Add, &[t2, residual]);
        let t4 = pc.map(MapOp::Add, &[t3, bias]);
        let mut acc = t4;
        for s in &scalars[2..] {
            acc = pc.map(MapOp::Add, &[acc, *s]);
        }
        let out = pc.map(MapOp::Tanh, &[acc]);
        pc.output(out);

        let stage = plan_stage(
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(w, F16),
                OperandBindingSpec::plain(gate, F16),
                OperandBindingSpec::plain(residual, F16),
                OperandBindingSpec::plain(bias, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        );
        let specs = RowReduceSpecs::extract(&stage).expect("multi-aux + 8 scalars extracts");
        assert_eq!(specs.program.aux_input_count, 4);
        assert_eq!(specs.program.scalar_count, 8);
        assert_eq!(specs.element, F16);
        assert_eq!(specs.out_element, F32);

        // Width ceiling respects min(ceiling(F16), ceiling(F32)) = ceiling(F32).
        let h100 = devices::h100();
        assert_eq!(
            specs.widest_width(&h100, &stage).lane_count,
            h100.vector_ceiling(F32)
        );

        // Staging counts 1 primary read + 4 aux reads (2 broadcast + 2 full-row).
        let staging = specs.cube_staging(8, 64);
        assert_eq!(staging.reads.len(), 5);
        assert_eq!(staging.writes.len(), 1);
    }

    #[test]
    fn declines_more_than_eight_scalars_and_unused_aux_or_scalar() {
        // 9 scalars -> decline
        let mut too_many_scalars = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = too_many_scalars.input(&[M, K]);
        let m = too_many_scalars.reduce(x, Monoid::Max, &[K]);
        let mut acc = too_many_scalars.map(MapOp::Sub, &[x, m]);
        for _ in 0..9 {
            let s = too_many_scalars.scalar();
            acc = too_many_scalars.map(MapOp::Add, &[acc, s]);
        }
        too_many_scalars.output(acc);
        assert_unserved(
            too_many_scalars,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(acc, F32),
            ],
        );

        // Two distinct pre-pass-2 values read in epilogue -> decline
        let mut two_reads = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = two_reads.input(&[M, K]);
        let m = two_reads.reduce(x, Monoid::Max, &[K]);
        let d = two_reads.map(MapOp::Sub, &[x, m]);
        let e = two_reads.map(MapOp::Exp, &[d]);
        let s = two_reads.reduce(e, Monoid::Sum, &[K]);
        let q = two_reads.map(MapOp::Div, &[e, s]);
        let out = two_reads.map(MapOp::Add, &[q, d]);
        two_reads.output(out);
        assert_unserved(
            two_reads,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        );
    }
}
