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

        let mut score_in: Option<(TensorId, TensorId)> = None;
        let mut d_probs_in: Option<(TensorId, TensorId)> = None;
        let mut visibility = BandVisibility::All;
        let mut exp2_input: Option<TensorId> = None;

        let mut d_lhs_id = None;
        let mut d_rhs0_id = None;
        let mut d_rhs1_id = None;
        let mut row_dot_id = None;
        let mut lse_id = None;
        let mut out_id = None;

        for node in nodes {
            if node.problem == ElementaryProblem::Map(MapOp::Exp2) {
                exp2_input = node.inputs.first().copied();
            }
        }

        for node in nodes {
            match &node.problem {
                ElementaryProblem::Contract { dims, .. } => {
                    if dims.as_slice() == [D] && score_in.is_none() && node.inputs.len() == 2 {
                        score_in = Some((node.inputs[0], node.inputs[1]));
                    } else if dims.as_slice() == [DV]
                        && d_probs_in.is_none()
                        && node.inputs.len() == 2
                    {
                        d_probs_in = Some((node.inputs[0], node.inputs[1]));
                    }
                }
                ElementaryProblem::Map(MapOp::BandMask {
                    visibility: vis, ..
                }) => {
                    visibility = *vis;
                }
                ElementaryProblem::Map(MapOp::Sub) if node.inputs.len() == 2 => {
                    let rhs = extractor
                        .extract_operand(node.inputs[1], UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                    if rhs.spec.dims.as_slice() == [B, KV, G, Q] {
                        if node.outputs.first().copied() == exp2_input {
                            lse_id = Some(node.inputs[1]);
                        } else if row_dot_id.is_none() {
                            row_dot_id = Some(node.inputs[1]);
                        }
                    }
                }
                ElementaryProblem::Map(MapOp::Mul) if node.inputs.len() == 2 => {
                    let a = extractor
                        .extract_operand(node.inputs[0], UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                    let b = extractor
                        .extract_operand(node.inputs[1], UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
                    if a.spec.dims.as_slice() == [B, KV, G, Q, DV]
                        && b.spec.dims.as_slice() == [B, KV, G, Q, DV]
                        && out_id.is_none()
                    {
                        out_id = Some(node.inputs[0]);
                    }
                }
                _ => {}
            }
        }

        if exp2_input.is_none() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
            });
        }
        let (lhs_id, rhs0_id) = score_in.ok_or(Decline::Unserved {
            why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
        })?;
        let (out_grad_id, rhs1_id) = d_probs_in.ok_or(Decline::Unserved {
            why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
        })?;

        for &id in stage.problem.outputs() {
            let op = extractor.extract_operand(id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
            match op.spec.dims.as_slice() {
                [b, kv, g, q, d] if [*b, *kv, *g, *q, *d] == [B, KV, G, Q, D] => {
                    d_lhs_id = Some(id);
                }
                [b, kv, s, d] if [*b, *kv, *s, *d] == [B, KV, S, D] => {
                    d_rhs0_id = Some(id);
                }
                [b, kv, s, dv] if [*b, *kv, *s, *dv] == [B, KV, S, DV] => {
                    d_rhs1_id = Some(id);
                }
                [b, kv, g, q] if [*b, *kv, *g, *q] == [B, KV, G, Q] => {
                    row_dot_id = Some(id);
                }
                _ => {
                    return Err(Decline::Unserved {
                        why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
                    });
                }
            }
        }

        let role = match (d_lhs_id.is_some(), d_rhs0_id.is_some(), d_rhs1_id.is_some()) {
            (true, false, false) => DualContractGradRole::Row,
            (false, true, true) => DualContractGradRole::Col,
            (true, true, true) => DualContractGradRole::Joint,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
                });
            }
        };

        let lhs = extractor.extract_operand(lhs_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let rhs0 = extractor.extract_operand(rhs0_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let rhs1 = extractor.extract_operand(rhs1_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        let out_grad = extractor.extract_operand(out_grad_id, UNSUPPORTED_DUAL_CONTRACT_GRAD)?;
        if lhs.spec.dims.as_slice() != [B, KV, G, Q, D]
            || rhs0.spec.dims.as_slice() != [B, KV, S, D]
            || rhs1.spec.dims.as_slice() != [B, KV, S, DV]
            || out_grad.spec.dims.as_slice() != [B, KV, G, Q, DV]
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_DUAL_CONTRACT_GRAD,
            });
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
        let elem_alignments = DualContractGradOperands::from_fn(|op| {
            ids.get(op)
                .and_then(|id| extractor.binding(id))
                .map_or(ElemAlignment::ONE, |b| b.placement.elem_alignment)
        });
        let start_bytes = DualContractGradOperands::from_fn(|op| {
            ids.get(op)
                .and_then(|id| extractor.binding(id))
                .map_or(0, |b| b.placement.start_bytes)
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
