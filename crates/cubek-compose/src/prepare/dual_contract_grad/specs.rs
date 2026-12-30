//! Pure structural specification ([`DualContractGradSpecs`]) extracted from a recomputed-
//! probability adjoint dual-contraction [`StagePlan`].

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Space};
use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands, DualContractGradWorkItem,
};
use cubek_std::band::BandVisibility;
use cubek_std::microkernel::StagedOperand;
use cubek_std::operand::TensorId;

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::StageExtractor;
use crate::problem::MapOp;

/// Decline when an atomic-accumulating adjoint walk runs on a device without `f32` atomic adds.
pub const DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD: Decline = Decline::Unserved {
    why: "atomic gradient accumulation requires f32 atomic adds, which this device does not have",
};

/// Decline when a heads-apart adjoint walk is given a single-head group.
pub const DUAL_CONTRACT_GRAD_ONE_HEAD_GROUP: Decline = Decline::Unserved {
    why: "splitting group heads across cubes requires a group of more than one head",
};

const UNSUPPORTED_DUAL_CONTRACT_GRAD: &str =
    "stage does not match a recomputed-probability adjoint dual-contraction graph";
const UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE: Decline = Decline::Unserved {
    why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
};
const UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE: Decline = Decline::Unserved {
    why: "dual-contraction-grad settings variant does not match the stage role or scope",
};
const DIMS_LHS: [Dimension; 5] = [B, KV, G, Q, D];
const DIMS_RHS0: [Dimension; 4] = [B, KV, S, D];
const DIMS_RHS1: [Dimension; 4] = [B, KV, S, DV];
const DIMS_OUT_GRAD: [Dimension; 5] = [B, KV, G, Q, DV];
const DIMS_ROW_DOT: [Dimension; 4] = [B, KV, G, Q];

type GraphOperandIds = (
    Option<(TensorId, TensorId)>,
    Option<(TensorId, TensorId)>,
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
);
type OutputGradIds = (
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
);

/// Structural role of an adjoint dual-contraction stage resolved strictly from its contracted
/// gradient outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractGradRole {
    /// Produces `dLhs` (`[B, KV, G, Q, D]`), optionally paired with fused `row_dot` (`[B, KV, G, Q]`).
    Row,
    /// Produces 2 column gradients `(dRhs0, dRhs1)` (`[B, KV, S, D]` and `[B, KV, S, DV]`).
    Col,
    /// Produces all 3 gradients `(dRhs0, dRhs1, dLhs)`.
    Joint,
}

impl DualContractGradRole {
    /// Evaluates the closure corresponding to this role (`row`, `col`, or `joint`).
    pub fn select_with<T>(
        self,
        row: impl FnOnce() -> T,
        col: impl FnOnce() -> T,
        joint: impl FnOnce() -> T,
    ) -> T {
        match self {
            Self::Row => row(),
            Self::Col => col(),
            Self::Joint => joint(),
        }
    }

    /// Returns `Some(row)` for `Row`, `Some(col)` for `Col`, and `None` for `Joint`.
    pub fn select_split<T>(self, row: T, col: T) -> Option<T> {
        self.select_with(|| Some(row), || Some(col), || None)
    }

    /// Returns `true` when this role is `Joint`.
    pub fn is_joint(self) -> bool {
        self.select_with(|| false, || false, || true)
    }
}

/// Pure geometry, element, alignment, and visibility specification extracted from a
/// recomputed-probability adjoint dual-contraction [`StagePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractGradSpecs {
    /// Adjoint stage role resolved strictly from output graph topology.
    pub role: DualContractGradRole,
    /// Batch extent (`B`).
    pub batch_count: usize,
    /// Key/value head extent (`KV`).
    pub kv_head_count: usize,
    /// Query heads per key/value head (`G`).
    pub group_count: usize,
    /// Row extent (`Q`).
    pub query_count: usize,
    /// Step extent (`S`).
    pub key_count: usize,
    /// First-contraction feature extent (`D`).
    pub head_dim_count: usize,
    /// Second-contraction feature extent (`DV`).
    pub value_dim_count: usize,
    /// Band visibility extracted from any band-mask node.
    pub visibility: BandVisibility,
    /// Stored input/output floating-point element type.
    pub element: ElemType,
    /// Element-stride alignments across all ten adjoint operands.
    pub elem_alignments: DualContractGradOperands<ElemAlignment>,
    /// Start byte offsets across all ten adjoint operands.
    pub start_bytes: DualContractGradOperands<u64>,
}

impl DualContractGradSpecs {
    /// Accumulator element used across adjoint dual-contraction microkernels (`f32`).
    pub const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// Returns `true` when `operand` is a per-row summary tensor (`Logsumexp` or `RowDot`).
    pub const fn is_row_summary(operand: DualContractGradOperand) -> bool {
        matches!(
            operand,
            DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot
        )
    }

    /// Returns the expected storage element for `operand` given the stage's primary `element`.
    pub const fn operand_elem(operand: DualContractGradOperand, element: ElemType) -> ElemType {
        match Self::is_row_summary(operand) {
            true => Self::SUM,
            false => element,
        }
    }

    /// Structurally extracts a `RowGrad`, `ColGrad`, or `JointGrad` specification from `stage`.
    ///
    /// Resolves the stage role strictly from the contracted gradient outputs exported by `stage`:
    /// - `dLhs` (`[B, KV, G, Q, D]`) alone (or with `row_dot` `[B, KV, G, Q]`) -> `RowGrad`
    /// - `(dRhs0, dRhs1)` (`[B, KV, S, D]`, `[B, KV, S, DV]`) -> `ColGrad`
    /// - `(dRhs0, dRhs1, dLhs)` -> `JointGrad`
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a valid recomputed-probability
    /// adjoint dual-contraction DAG over `[B, KV, G, Q, S, D, DV]`.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let nodes = stage.problem.nodes();
        let exp2_input = nodes
            .iter()
            .rev()
            .find(|node| node.problem.as_map() == Some(MapOp::Exp2))
            .and_then(|node| node.inputs.first().copied())
            .ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;
        let visibility = nodes
            .iter()
            .rev()
            .find_map(|node| node.problem.band_visibility())
            .unwrap_or(BandVisibility::All);

        let (score_in, d_probs_in, lse_id, sub_row_dot_id, out_id) = nodes
            .iter()
            .try_fold((None, None, None, None, None), |acc, node| {
                classify_graph_node(&extractor, exp2_input, acc, node)
            })?;
        let (lhs_id, rhs0_id) = score_in.ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;
        let (out_grad_id, rhs1_id) = d_probs_in.ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;
        let (d_lhs_id, d_rhs0_id, d_rhs1_id, row_dot_id) = stage
            .problem
            .outputs()
            .iter()
            .try_fold((None, None, None, sub_row_dot_id), |state, &id| {
                classify_output_grad(&extractor, state, id)
            })?;
        let role = match (d_lhs_id.is_some(), d_rhs0_id.is_some(), d_rhs1_id.is_some()) {
            (true, false, false) => DualContractGradRole::Row,
            (false, true, true) => DualContractGradRole::Col,
            (true, true, true) => DualContractGradRole::Joint,
            _ => return Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE),
        };

        let lhs = extractor.extract_operand(lhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        lhs.require_dims(&DIMS_LHS, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(rhs0_id, &DIMS_RHS0, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(rhs1_id, &DIMS_RHS1, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(out_grad_id, &DIMS_OUT_GRAD, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let element = lhs.binding_or(UNSUPPORTED_DUAL_CONTRACT_GRAD)?.storage_elem;

        let ids = DualContractGradOperands {
            lhs: Some(lhs_id),
            rhs0: Some(rhs0_id),
            rhs1: Some(rhs1_id),
            out: out_id,
            out_grad: Some(out_grad_id),
            logsumexp: lse_id,
            row_dot: row_dot_id,
            lhs_grad: d_lhs_id,
            rhs0_grad: d_rhs0_id,
            rhs1_grad: d_rhs1_id,
        };
        let (elem_alignments, start_bytes) = extract_operand_placements(&extractor, &ids, element)?;
        let space = stage.problem.space();
        Ok(Self {
            role,
            batch_count: space.extent(B),
            kv_head_count: space.extent(KV),
            group_count: space.extent(G),
            query_count: space.extent(Q),
            key_count: space.extent(S),
            head_dim_count: space.extent(D),
            value_dim_count: space.extent(DV),
            visibility,
            element,
            elem_alignments,
            start_bytes,
        })
    }

    /// Validates that this stage's role matches `expected`, returning [`Decline::Unserved`]
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `self.role != expected`.
    pub fn require_role(&self, expected: DualContractGradRole) -> Result<(), Decline> {
        if self.role != expected {
            return Err(UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE);
        }
        Ok(())
    }

    /// Returns `Self::SUM` when `atomic` accumulation is active and `self.element` otherwise.
    pub const fn grad_elem_for_atomic(&self, atomic: bool) -> ElemType {
        match atomic {
            true => Self::SUM,
            false => self.element,
        }
    }

    /// Builds the [`DualContractGradWorkItem`] passed to backward microkernels.
    pub const fn work_item(&self) -> DualContractGradWorkItem {
        DualContractGradWorkItem {
            element: self.element,
            sum: Self::SUM,
            group: self.group_count,
            head_dim: self.head_dim_count,
            val_dim: self.value_dim_count,
        }
    }

    /// Returns the full coordinate [`Space`] over `[B, KV, G, Q, S, D, DV]`.
    pub fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch_count),
            (KV, self.kv_head_count),
            (G, self.group_count),
            (Q, self.query_count),
            (S, self.key_count),
            (D, self.head_dim_count),
            (DV, self.value_dim_count),
        ])
    }

    /// Returns the `[D, DV]` staged operands walked along `walked` of extent `extent`.
    pub fn stage_operands(&self, walked: Dimension, extent: usize) -> [StagedOperand; 2] {
        let operand = |row: Dimension, width: usize| {
            StagedOperand::new(
                self.element,
                Space::new(&[(walked, extent), (row, width)]),
                row,
            )
        };
        [
            operand(D, self.head_dim_count),
            operand(DV, self.value_dim_count),
        ]
    }

    /// Returns the storage element for each of the ten adjoint operands.
    pub fn elements(&self) -> DualContractGradOperands<ElemType> {
        DualContractGradOperands::from_fn(|operand| Self::operand_elem(operand, self.element))
    }

    /// Returns the total byte count of `operand` over the whole problem at `element`.
    pub fn bytes_of(&self, operand: DualContractGradOperand, element: ElemType) -> usize {
        let space = self.space();
        let elements: usize = operand
            .dimensions()
            .iter()
            .map(|&dimension| space.extent(dimension))
            .product();
        elements.saturating_mul(element.size())
    }

    /// Returns the logical element count of the primary output tensor of this stage.
    pub fn primary_output_element_count(&self) -> usize {
        let rows_or_steps = self.role.select_with(
            || self.group_count.saturating_mul(self.query_count),
            || self.key_count,
            || self.key_count,
        );
        self.batch_count
            .saturating_mul(self.kv_head_count)
            .saturating_mul(rows_or_steps)
            .saturating_mul(self.head_dim_count)
    }
}

fn classify_graph_node(
    extractor: &StageExtractor<'_>,
    exp2_input: TensorId,
    state: GraphOperandIds,
    node: &ProblemNode,
) -> Result<GraphOperandIds, Decline> {
    let Some((a_id, b_id, out_id)) = node.binary_io() else {
        return Ok(state);
    };
    let (score, d_probs, lse, row_dot, out) = state;
    if let Some(contract) = node.problem.as_contract() {
        return Ok(match contract.dims {
            [d] if *d == D => (score.or(Some((a_id, b_id))), d_probs, lse, row_dot, out),
            [dv] if *dv == DV => (score, d_probs.or(Some((a_id, b_id))), lse, row_dot, out),
            _ => state,
        });
    }
    match node.problem.as_map() {
        Some(MapOp::Sub) => classify_sub_operand(extractor, exp2_input, state, b_id, out_id),
        Some(MapOp::Mul) => classify_mul_operand(extractor, state, a_id, b_id),
        _ => Ok(state),
    }
}

fn classify_sub_operand(
    extractor: &StageExtractor<'_>,
    exp2_input: TensorId,
    state: GraphOperandIds,
    rhs_id: TensorId,
    out_id: TensorId,
) -> Result<GraphOperandIds, Decline> {
    let (score, d_probs, lse, row_dot, out) = state;
    let rhs = extractor.extract_operand(rhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
    if rhs.spec.dims.as_slice() != DIMS_ROW_DOT {
        return Ok(state);
    }
    Ok(match out_id == exp2_input {
        true => (score, d_probs, Some(rhs_id), row_dot, out),
        false => (score, d_probs, lse, row_dot.or(Some(rhs_id)), out),
    })
}

fn classify_mul_operand(
    extractor: &StageExtractor<'_>,
    state: GraphOperandIds,
    a_id: TensorId,
    b_id: TensorId,
) -> Result<GraphOperandIds, Decline> {
    let (score, d_probs, lse, row_dot, out) = state;
    let a = extractor.extract_operand(a_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
    let b = extractor.extract_operand(b_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
    let next_out = (a.spec.dims.as_slice() == DIMS_OUT_GRAD
        && b.spec.dims.as_slice() == DIMS_OUT_GRAD)
        .then_some(a_id);
    Ok((score, d_probs, lse, row_dot, out.or(next_out)))
}

fn classify_output_grad(
    extractor: &StageExtractor<'_>,
    (d_lhs, d_rhs0, d_rhs1, row_dot): OutputGradIds,
    id: TensorId,
) -> Result<OutputGradIds, Decline> {
    let op = extractor.extract_operand(id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
    match op.spec.dims.as_slice() {
        d if d == DIMS_LHS => Ok((Some(id), d_rhs0, d_rhs1, row_dot)),
        d if d == DIMS_RHS0 => Ok((d_lhs, Some(id), d_rhs1, row_dot)),
        d if d == DIMS_RHS1 => Ok((d_lhs, d_rhs0, Some(id), row_dot)),
        d if d == DIMS_ROW_DOT => Ok((d_lhs, d_rhs0, d_rhs1, Some(id))),
        _ => Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE),
    }
}

fn extract_operand_placements(
    extractor: &StageExtractor<'_>,
    ids: &DualContractGradOperands<Option<TensorId>>,
    element: ElemType,
) -> Result<
    (
        DualContractGradOperands<ElemAlignment>,
        DualContractGradOperands<u64>,
    ),
    Decline,
> {
    let binding_of = |op| ids.get(op).and_then(|id| extractor.binding(id));
    let elem_ok = DualContractGradOperand::ALL.into_iter().all(|op| {
        binding_of(op).is_none_or(|binding| {
            binding.storage_elem == DualContractGradSpecs::operand_elem(op, element)
        })
    });
    if !elem_ok {
        return Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE);
    }
    let elem_alignments = DualContractGradOperands::from_fn(|op| {
        binding_of(op).map_or(ElemAlignment::ONE, |b| b.placement.elem_alignment)
    });
    let start_bytes = DualContractGradOperands::from_fn(|op| {
        binding_of(op).map_or(0, |b| b.placement.start_bytes)
    });
    Ok((elem_alignments, start_bytes))
}

#[cfg(test)]
mod tests {
    use super::{DualContractGradSpecs, UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Semiring, Space};
    use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::problem::{MapOp, ProblemComposition};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn col_grad_stage(rhs0_elem: ElemType, lse_elem: ElemType) -> crate::planning::StagePlan {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 1),
            (KV, 2),
            (G, 2),
            (Q, 32),
            (S, 32),
            (D, 64),
            (DV, 64),
        ]));
        let q = pc.input(&[B, KV, G, Q, D]);
        let k = pc.input(&[B, KV, S, D]);
        let v = pc.input(&[B, KV, S, DV]);
        let d_o = pc.input(&[B, KV, G, Q, DV]);
        let lse = pc.input(&[B, KV, G, Q]);
        let delta = pc.input(&[B, KV, G, Q]);
        let scale = pc.scalar();
        let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = pc.map(MapOp::Mul, &[raw_scores, scale]);
        let shifted = pc.map(MapOp::Sub, &[scaled, lse]);
        let p = pc.map(MapOp::Exp2, &[shifted]);
        let d_p = pc.contract(d_o, v, Semiring::SumProd, &[DV]);
        let centered = pc.map(MapOp::Sub, &[d_p, delta]);
        let d_s_raw = pc.map(MapOp::Mul, &[p, centered]);
        let d_s = pc.map(MapOp::Mul, &[d_s_raw, scale]);
        let d_k = pc.contract(d_s, q, Semiring::SumProd, &[G, Q]);
        let d_v = pc.contract(p, d_o, Semiring::SumProd, &[G, Q]);
        pc.output(d_k).output(d_v);
        let bindings = [
            OperandBindingSpec::plain(q, F16).with_inner_dim(D),
            OperandBindingSpec::plain(k, rhs0_elem).with_inner_dim(D),
            OperandBindingSpec::plain(v, F16).with_inner_dim(DV),
            OperandBindingSpec::plain(d_o, F16).with_inner_dim(DV),
            OperandBindingSpec::plain(lse, lse_elem),
            OperandBindingSpec::plain(delta, F32),
            OperandBindingSpec::plain(d_k, F16).with_inner_dim(D),
            OperandBindingSpec::plain(d_v, F16).with_inner_dim(DV),
        ];
        ExecutionPlan::plan(&h100, pc, &bindings)
            .expect("plan compiles")
            .stages()[0]
            .clone()
    }

    #[test]
    fn extract_declines_mixed_storage_or_non_f32_summary_elements() {
        let uniform = col_grad_stage(F16, F32);
        assert!(DualContractGradSpecs::extract(&uniform).is_ok());

        let mixed_cache = col_grad_stage(BF16, F32);
        assert_eq!(
            DualContractGradSpecs::extract(&mixed_cache),
            Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)
        );

        let non_f32_lse = col_grad_stage(F16, F16);
        assert_eq!(
            DualContractGradSpecs::extract(&non_f32_lse),
            Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)
        );
    }
}
