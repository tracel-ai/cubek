//! Pure structural specification ([`DualContractGradSpecs`]) extracted from a recomputed-
//! probability adjoint dual-contraction [`StagePlan`].

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands, DualContractGradWorkItem,
};
use cubek_std::algebra::Algebra;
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
    /// The stage holds these nodes and no other, in any order:
    ///
    /// ```text
    /// probs   = Exp2(Sub(BandMask?(Mul(Contract(lhs, rhs0, [D]), scale)?), lse))
    /// d_score = Mul(Mul(probs, Sub(Contract(out_grad, rhs1, [DV]), row_dot)), scale)?
    /// ```
    ///
    /// The role follows from the gradients, which are the stage's outputs:
    /// - `dLhs = Contract(d_score, rhs0, [S])` -> `RowGrad`, which computes
    ///   `row_dot = Reduce(Mul(out, out_grad), Sum, [DV])` and may also output it
    /// - `dRhs0 = Contract(d_score, lhs, [G, Q])` with
    ///   `dRhs1 = Contract(probs, out_grad, [G, Q])` -> `ColGrad`, which takes `row_dot` as input
    /// - all three -> `JointGrad`, which takes `row_dot` as input
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a valid recomputed-probability
    /// adjoint dual-contraction DAG over `[B, KV, G, Q, S, D, DV]`.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let (role, visibility, ids) =
            match_adjoint_graph(stage).ok_or(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)?;
        let (Some(lhs_id), Some(rhs0_id), Some(rhs1_id), Some(out_grad_id), Some(lse_id)) =
            (ids.lhs, ids.rhs0, ids.rhs1, ids.out_grad, ids.logsumexp)
        else {
            return Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE);
        };
        let lhs = extractor.extract_operand(lhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        lhs.require_dims(&DIMS_LHS, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(rhs0_id, &DIMS_RHS0, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(rhs1_id, &DIMS_RHS1, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        extractor.operand_with_dims(out_grad_id, &DIMS_OUT_GRAD, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        [Some(lse_id), ids.row_dot]
            .into_iter()
            .flatten()
            .try_for_each(|id| {
                extractor
                    .operand_with_dims(id, &DIMS_ROW_DOT, UNSUPPORTED_DUAL_CONTRACT_GRAD)
                    .map(drop)
            })?;
        if let Some(out_id) = ids.out {
            extractor.operand_with_dims(out_id, &DIMS_OUT_GRAD, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        }
        let element = lhs.binding_or(UNSUPPORTED_DUAL_CONTRACT_GRAD)?.storage_elem;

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

/// A walk over a stage's nodes that counts the ones the adjoint graph accounts for.
struct NodeClaimer<'a> {
    /// Arrival Usage.
    nodes: &'a [ProblemNode],
    claimed_count: usize,
}

impl<'a> NodeClaimer<'a> {
    fn claim(&mut self, matches: impl Fn(&ProblemNode) -> bool) -> Option<&'a ProblemNode> {
        let node = self.nodes.iter().find(|node| matches(node));
        self.claimed_count += usize::from(node.is_some());
        node
    }

    fn claim_map(&mut self, op: MapOp, inputs: &[TensorId]) -> Option<TensorId> {
        self.claim(|node| node.problem.as_map() == Some(op) && node.inputs == inputs)?
            .sole_output()
    }

    fn claim_contract(&mut self, inputs: [TensorId; 2], dims: &[Dimension]) -> Option<TensorId> {
        self.claim(|node| node.problem.is_sum_prod_over(dims) && node.inputs == inputs)?
            .sole_output()
    }
}

/// Returns the role, visibility and operands of `stage`, when every node and output of it is one
/// the adjoint kernels compute.
fn match_adjoint_graph(
    stage: &StagePlan,
) -> Option<(
    DualContractGradRole,
    BandVisibility,
    DualContractGradOperands<Option<TensorId>>,
)> {
    let operands = stage.problem.operands();
    let mut claimer = NodeClaimer {
        nodes: stage.problem.nodes(),
        claimed_count: 0,
    };

    let score = claimer.claim(|node| node.problem.is_sum_prod_over(&[D]))?;
    let (lhs, rhs0, raw_scores) = score.binary_io()?;
    let scaling = claimer.claim(|node| node.scalar_factor_of(raw_scores, operands).is_some());
    let scale = scaling.and_then(|node| node.scalar_factor_of(raw_scores, operands));
    let scores = scaling
        .and_then(ProblemNode::sole_output)
        .unwrap_or(raw_scores);
    let mask = claimer.claim(|node| is_band_only(node) && node.inputs == [scores]);
    let visibility = mask
        .and_then(|node| node.problem.band_visibility())
        .unwrap_or(BandVisibility::All);
    let masked = mask.and_then(ProblemNode::sole_output).unwrap_or(scores);
    let shifting = claimer.claim(|node| {
        node.problem.as_map() == Some(MapOp::Sub) && node.inputs.first() == Some(&masked)
    })?;
    let (_, lse, shifted) = shifting.binary_io()?;
    let probs = claimer.claim_map(MapOp::Exp2, &[shifted])?;

    let projecting = claimer.claim(|node| node.problem.is_sum_prod_over(&[DV]))?;
    let (out_grad, rhs1, d_probs) = projecting.binary_io()?;
    let centering = claimer.claim(|node| {
        node.problem.as_map() == Some(MapOp::Sub) && node.inputs.first() == Some(&d_probs)
    })?;
    let (_, row_dot, centered) = centering.binary_io()?;
    let weighted = claimer.claim_map(MapOp::Mul, &[probs, centered])?;
    let d_scores = match scale {
        Some(scale) => claimer
            .claim(|node| node.scalar_factor_of(weighted, operands) == Some(scale))?
            .sole_output()?,
        None => weighted,
    };

    let summing = claimer.claim(|node| is_value_sum(node) && node.sole_output() == Some(row_dot));
    let out = summing
        .and_then(|sum| sum.inputs.first().copied())
        .and_then(|product| {
            claimer.claim(|node| {
                node.problem.as_map() == Some(MapOp::Mul)
                    && node.sole_output() == Some(product)
                    && node.inputs.get(1) == Some(&out_grad)
            })
        })
        .and_then(|node| node.inputs.first().copied());

    let lhs_grad = claimer.claim_contract([d_scores, rhs0], &[S]);
    let rhs0_grad = claimer.claim_contract([d_scores, lhs], &[G, Q]);
    let rhs1_grad = claimer.claim_contract([probs, out_grad], &[G, Q]);

    let role = match (
        lhs_grad.is_some(),
        rhs0_grad.is_some(),
        rhs1_grad.is_some(),
        out.is_some(),
    ) {
        (true, false, false, true) => Some(DualContractGradRole::Row),
        (false, true, true, false) => Some(DualContractGradRole::Col),
        (true, true, true, false) => Some(DualContractGradRole::Joint),
        _ => None,
    }?;

    let gradients = [lhs_grad, rhs0_grad, rhs1_grad];
    let outputs = stage.problem.outputs();
    let computed_row_dot = out.map(|_| row_dot);
    let inputs = [lhs, rhs0, rhs1, out_grad, lse, out.unwrap_or(row_dot)];
    let is_whole = claimer.claimed_count == claimer.nodes.len()
        && gradients.iter().flatten().all(|id| outputs.contains(id))
        && outputs
            .iter()
            .all(|&id| gradients.contains(&Some(id)) || computed_row_dot == Some(id))
        && inputs.iter().all(|id| stage.problem.inputs().contains(id));
    is_whole.then_some((
        role,
        visibility,
        DualContractGradOperands {
            lhs: Some(lhs),
            rhs0: Some(rhs0),
            rhs1: Some(rhs1),
            out,
            out_grad: Some(out_grad),
            logsumexp: Some(lse),
            row_dot: Some(row_dot),
            lhs_grad,
            rhs0_grad,
            rhs1_grad,
        },
    ))
}

/// Returns whether `node` is a band mask with no external mask or attended lengths, which the
/// adjoint kernels bind neither of.
fn is_band_only(node: &ProblemNode) -> bool {
    matches!(
        node.problem.as_map(),
        Some(MapOp::BandMask {
            has_external_mask: false,
            has_lengths: false,
            ..
        })
    )
}

fn is_value_sum(node: &ProblemNode) -> bool {
    node.problem.as_reduce().is_some_and(|reduce| {
        reduce.algebra == Algebra::Monoid(Monoid::Sum)
            && reduce.dims == [DV]
            && reduce.runtime_k_input.is_none()
    })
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
    use cubek_std::band::BandVisibility;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::problem::{MapOp, ProblemComposition};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A part of the graph the kernel has no place for.
    #[derive(Clone, Copy)]
    enum Stray {
        ScoreBias,
        AttendedLengths,
        UnscaledAdjoint,
        MaxSumGradient,
        GradientOfOtherOperand,
        ScoresOutput,
        CallerRowDot,
        RowDotWithoutGroup,
    }

    fn col_grad_stage(
        rhs0_elem: ElemType,
        lse_elem: ElemType,
        stray: Option<Stray>,
    ) -> crate::planning::StagePlan {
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
        let row_dot_dims: &[_] = match stray {
            Some(Stray::RowDotWithoutGroup) => &[B, KV, Q],
            _ => &[B, KV, G, Q],
        };
        let delta = pc.input(row_dot_dims);
        let scale = pc.scalar();
        let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = pc.map(MapOp::Mul, &[raw_scores, scale]);
        let masked = match stray {
            Some(Stray::ScoreBias) => pc.map(MapOp::Add, &[scaled, lse]),
            Some(Stray::AttendedLengths) => pc.map(
                MapOp::BandMask {
                    visibility: BandVisibility::All,
                    has_external_mask: false,
                    has_lengths: true,
                },
                &[scaled],
            ),
            _ => scaled,
        };
        let shifted = pc.map(MapOp::Sub, &[masked, lse]);
        let p = pc.map(MapOp::Exp2, &[shifted]);
        let d_p = pc.contract(d_o, v, Semiring::SumProd, &[DV]);
        let centered = pc.map(MapOp::Sub, &[d_p, delta]);
        let d_s_raw = pc.map(MapOp::Mul, &[p, centered]);
        let d_s = match stray {
            Some(Stray::UnscaledAdjoint) => d_s_raw,
            _ => pc.map(MapOp::Mul, &[d_s_raw, scale]),
        };
        let semiring = match stray {
            Some(Stray::MaxSumGradient) => Semiring::MaxSum,
            _ => Semiring::SumProd,
        };
        let weights = match stray {
            Some(Stray::GradientOfOtherOperand) => d_s,
            _ => p,
        };
        let (d_k, d_v) = match stray {
            Some(Stray::CallerRowDot) => (pc.contract(d_s, k, Semiring::SumProd, &[S]), None),
            _ => (
                pc.contract(d_s, q, semiring, &[G, Q]),
                Some(pc.contract(weights, d_o, Semiring::SumProd, &[G, Q])),
            ),
        };
        pc.output(d_k);
        d_v.into_iter().for_each(|id| {
            pc.output(id);
        });
        let exported = matches!(stray, Some(Stray::ScoresOutput)).then_some(scaled);
        exported.into_iter().for_each(|id| {
            pc.output(id);
        });
        let mut bindings = vec![
            OperandBindingSpec::plain(q, F16).with_inner_dim(D),
            OperandBindingSpec::plain(k, rhs0_elem).with_inner_dim(D),
            OperandBindingSpec::plain(v, F16).with_inner_dim(DV),
            OperandBindingSpec::plain(d_o, F16).with_inner_dim(DV),
            OperandBindingSpec::plain(lse, lse_elem),
            OperandBindingSpec::plain(delta, F32),
            OperandBindingSpec::plain(d_k, F16).with_inner_dim(D),
        ];
        bindings.extend(d_v.map(|id| OperandBindingSpec::plain(id, F16).with_inner_dim(DV)));
        bindings.extend(exported.map(|id| OperandBindingSpec::plain(id, F32)));
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("plan compiles");
        assert_eq!(plan.stages().len(), 1, "the adjoint graph fuses to 1 stage");
        plan.stages()[0].clone()
    }

    #[test]
    fn extract_declines_mixed_storage_or_non_f32_summary_elements() {
        let uniform = col_grad_stage(F16, F32, None);
        assert!(DualContractGradSpecs::extract(&uniform).is_ok());

        let mixed_cache = col_grad_stage(BF16, F32, None);
        assert_eq!(
            DualContractGradSpecs::extract(&mixed_cache),
            Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)
        );

        let non_f32_lse = col_grad_stage(F16, F16, None);
        assert_eq!(
            DualContractGradSpecs::extract(&non_f32_lse),
            Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)
        );
    }

    fn assert_declined(stray: Stray) {
        let stage = col_grad_stage(F16, F32, Some(stray));
        assert_eq!(
            DualContractGradSpecs::extract(&stage),
            Err(UNSUPPORTED_DUAL_CONTRACT_GRAD_DECLINE)
        );
    }

    #[test]
    fn extract_declines_a_bias_on_the_scores() {
        assert_declined(Stray::ScoreBias);
    }

    #[test]
    fn extract_declines_a_mask_by_attended_lengths() {
        assert_declined(Stray::AttendedLengths);
    }

    #[test]
    fn extract_declines_an_adjoint_missing_the_score_scale() {
        assert_declined(Stray::UnscaledAdjoint);
    }

    #[test]
    fn extract_declines_a_max_sum_gradient() {
        assert_declined(Stray::MaxSumGradient);
    }

    #[test]
    fn extract_declines_a_value_gradient_of_the_score_adjoint() {
        assert_declined(Stray::GradientOfOtherOperand);
    }

    #[test]
    fn extract_declines_an_output_of_the_scores() {
        assert_declined(Stray::ScoresOutput);
    }

    #[test]
    fn extract_declines_a_query_gradient_over_a_caller_row_dot() {
        assert_declined(Stray::CallerRowDot);
    }

    #[test]
    fn extract_declines_a_row_dot_without_the_group() {
        assert_declined(Stray::RowDotWithoutGroup);
    }
}
