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

use crate::planning::StagePlan;
use crate::prepare::extract::StageExtractor;
use crate::problem::{ElementaryProblem, MapOp};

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
const DIMS_LHS: [Dimension; 5] = [B, KV, G, Q, D];
const DIMS_RHS0: [Dimension; 4] = [B, KV, S, D];
const DIMS_RHS1: [Dimension; 4] = [B, KV, S, DV];
const DIMS_OUT_GRAD: [Dimension; 5] = [B, KV, G, Q, DV];
const DIMS_ROW_DOT: [Dimension; 4] = [B, KV, G, Q];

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
    /// Band visibility extracted from any [`MapOp::BandMask`] node.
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
            .find(|node| node.problem == ElementaryProblem::Map(MapOp::Exp2))
            .and_then(|node| node.inputs.first().copied())
            .ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;

        let visibility = nodes
            .iter()
            .rev()
            .find_map(|node| match node.problem {
                ElementaryProblem::Map(MapOp::BandMask { visibility, .. }) => Some(visibility),
                _ => None,
            })
            .unwrap_or(BandVisibility::All);

        let (score_in, d_probs_in, lse_id, sub_row_dot_id, out_id) = nodes.iter().try_fold(
            (None, None, None, None, None),
            |(score, d_probs, lse, row_dot, out), node| -> Result<_, Decline> {
                match (&node.problem, node.inputs.as_slice()) {
                    (ElementaryProblem::Contract { dims, .. }, &[a, b])
                        if dims.as_slice() == [D] =>
                    {
                        Ok((score.or(Some((a, b))), d_probs, lse, row_dot, out))
                    }
                    (ElementaryProblem::Contract { dims, .. }, &[a, b])
                        if dims.as_slice() == [DV] =>
                    {
                        Ok((score, d_probs.or(Some((a, b))), lse, row_dot, out))
                    }
                    (ElementaryProblem::Map(MapOp::Sub), &[_, rhs_id]) => {
                        let rhs =
                            extractor.extract_operand(rhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                        let next = match (
                            rhs.spec.dims.as_slice() == DIMS_ROW_DOT,
                            node.outputs.first() == Some(&exp2_input),
                        ) {
                            (true, true) => (score, d_probs, Some(rhs_id), row_dot, out),
                            (true, false) => (score, d_probs, lse, row_dot.or(Some(rhs_id)), out),
                            (false, _) => (score, d_probs, lse, row_dot, out),
                        };
                        Ok(next)
                    }
                    (ElementaryProblem::Map(MapOp::Mul), &[a_id, b_id]) => {
                        let a = extractor.extract_operand(a_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                        let b = extractor.extract_operand(b_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                        let next_out = (a.spec.dims.as_slice() == DIMS_OUT_GRAD
                            && b.spec.dims.as_slice() == DIMS_OUT_GRAD)
                            .then_some(a_id);
                        Ok((score, d_probs, lse, row_dot, out.or(next_out)))
                    }
                    _ => Ok((score, d_probs, lse, row_dot, out)),
                }
            },
        )?;
        let (lhs_id, rhs0_id) = score_in.ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;
        let (out_grad_id, rhs1_id) = d_probs_in.ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;

        let (d_lhs_id, d_rhs0_id, d_rhs1_id, row_dot_id) =
            stage.problem.outputs().iter().try_fold(
                (None, None, None, sub_row_dot_id),
                |(d_lhs, d_rhs0, d_rhs1, row_dot), &id| {
                    let op = extractor.extract_operand(id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                    match op.spec.dims.as_slice() {
                        d if d == DIMS_LHS => Ok((Some(id), d_rhs0, d_rhs1, row_dot)),
                        d if d == DIMS_RHS0 => Ok((d_lhs, Some(id), d_rhs1, row_dot)),
                        d if d == DIMS_RHS1 => Ok((d_lhs, d_rhs0, Some(id), row_dot)),
                        d if d == DIMS_ROW_DOT => Ok((d_lhs, d_rhs0, d_rhs1, Some(id))),
                        _ => Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE),
                    }
                },
            )?;

        let role = match (d_lhs_id.is_some(), d_rhs0_id.is_some(), d_rhs1_id.is_some()) {
            (true, false, false) => DualContractGradRole::Row,
            (false, true, true) => DualContractGradRole::Col,
            (true, true, true) => DualContractGradRole::Joint,
            _ => return Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE),
        };

        let lhs = extractor.extract_operand(lhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let rhs0 = extractor.extract_operand(rhs0_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let rhs1 = extractor.extract_operand(rhs1_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let out_grad = extractor.extract_operand(out_grad_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        if lhs.spec.dims.as_slice() != DIMS_LHS
            || rhs0.spec.dims.as_slice() != DIMS_RHS0
            || rhs1.spec.dims.as_slice() != DIMS_RHS1
            || out_grad.spec.dims.as_slice() != DIMS_OUT_GRAD
        {
            return Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE);
        }
        let lhs_binding = lhs.binding_or(UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let element = lhs_binding.storage_elem;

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
        let binding_of = |op| ids.get(op).and_then(|id| extractor.binding(id));
        let elem_ok = DualContractGradOperand::ALL.into_iter().all(|op| {
            binding_of(op).is_none_or(|binding| match op {
                DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot => {
                    binding.storage_elem == Self::SUM
                }
                _ => binding.storage_elem == element,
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
        DualContractGradOperands::from_fn(|operand| match operand {
            DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot => Self::SUM,
            _ => self.element,
        })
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
        match self.role {
            DualContractGradRole::Row => self
                .batch_count
                .saturating_mul(self.kv_head_count)
                .saturating_mul(self.group_count)
                .saturating_mul(self.query_count)
                .saturating_mul(self.head_dim_count),
            DualContractGradRole::Col | DualContractGradRole::Joint => self
                .batch_count
                .saturating_mul(self.kv_head_count)
                .saturating_mul(self.key_count)
                .saturating_mul(self.head_dim_count),
        }
    }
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
