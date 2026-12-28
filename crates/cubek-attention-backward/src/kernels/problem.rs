//! The backward problem and its pure per-stage composable views.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Monoid, Semiring, Space};
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{
    B, D, DV, DualContractGradOperand, DualContractGradOperands, G, KV, Q, S,
};
use cubek_compose::{Composable, CompositionRecorder, DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD};
use cubek_std::algebra::Algebra;
use cubek_std::band::BandVisibility as AttentionVisibility;
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::tensor::Placement;

/// What a backward pass declines before preparing anything: query heads that do not split
/// evenly over the key heads.
pub const ATTENTION_BACKWARD_GROUP_UNEVEN: Decline = Decline::Unserved {
    why: "attention's backward pass reads a whole group of query heads per key head",
};

/// What atomic-accumulating backward stages decline on a device that cannot add `f32` atomically.
pub const ATTENTION_BACKWARD_NO_ATOMIC_ADD: Decline = DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD;

/// The gradients of `out[b, h, q] = softmax(query[b, h, q] · key[b, h / group]ᵀ · scale) ·
/// value[b, h / group]` against its three inputs, as the host describes it: the queries are the
/// last `seq_q` positions of the `seq_kv` keys, all of which are attended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBackwardProblem {
    pub batch: usize,
    pub num_kv_heads: usize,
    /// Query heads per key head.
    pub group: usize,
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub val_dim: usize,
    /// Which keys a query sees.
    pub visibility: AttentionVisibility,
    /// The element the inputs and the gradients are stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements.
    pub elem_alignments: DualContractGradOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: DualContractGradOperands<u64>,
}

impl Composable for AttentionBackwardProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (S, self.seq_kv),
            (D, self.head_dim),
            (DV, self.val_dim),
        ]);
        let query = recorder.input(&[B, KV, G, Q, D]);
        let key = recorder.input(&[B, KV, S, D]);
        let value = recorder.input(&[B, KV, S, DV]);
        let out = recorder.input(&[B, KV, G, Q, DV]);
        let out_gradient = recorder.input(&[B, KV, G, Q, DV]);

        let out_mul = recorder.map(MapOp::Mul, &[out, out_gradient]);
        let delta = recorder.reduce(out_mul, Monoid::Sum, &[DV]);
        let scores = recorder.contract(query, key, Semiring::SumProd, &[D]);
        let probs = recorder.reduce(scores, Algebra::OnlineSoftmax, &[S]);
        let value_gradient = recorder.contract(probs, out_gradient, Semiring::SumProd, &[G, Q]);
        let d_probs = recorder.contract(out_gradient, value, Semiring::SumProd, &[DV]);
        let diff = recorder.map(MapOp::Sub, &[d_probs, delta]);
        let d_scores = recorder.map(MapOp::Mul, &[probs, diff]);
        let query_gradient = recorder.contract(d_scores, key, Semiring::SumProd, &[S]);
        let key_gradient = recorder.contract(d_scores, query, Semiring::SumProd, &[G, Q]);

        recorder
            .output(query_gradient)
            .output(key_gradient)
            .output(value_gradient)
            .output(delta)
            .dynamic(&[B, Q, S]);
    }
}

impl AttentionBackwardProblem {
    /// The element everything is summed in, and the logsumexp and the dot products stored in.
    pub(crate) const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// The query heads each key head serves: `heads` split evenly over `kv_heads`.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_GROUP_UNEVEN`], where they do not split evenly.
    pub(crate) fn group_of(heads: usize, kv_heads: usize) -> Result<usize, Decline> {
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(ATTENTION_BACKWARD_GROUP_UNEVEN);
        }
        Ok(heads / kv_heads)
    }

    /// Every dimension of the problem at its extent.
    pub(crate) fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (S, self.seq_kv),
            (D, self.head_dim),
            (DV, self.val_dim),
        ])
    }

    /// The element `operand` is stored in: the logsumexp and the dot products at the sum's, the
    /// rest at the problem's.
    pub(crate) fn elements(&self) -> DualContractGradOperands<ElemType> {
        DualContractGradOperands::from_fn(|operand| match operand {
            DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot => Self::SUM,
            _ => self.element,
        })
    }
}

/// Pure single-stage description of the row dot product `delta[b, kv, g, q] = sum_dv(out * d_out)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionBackwardDeltaProblem {
    pub batch: usize,
    pub num_kv_heads: usize,
    pub group: usize,
    pub seq_q: usize,
    pub val_dim: usize,
    pub element: ElemType,
    pub out_alignment: ElemAlignment,
    pub out_start_bytes: u64,
    pub out_grad_alignment: ElemAlignment,
    pub out_grad_start_bytes: u64,
    pub row_dot_alignment: ElemAlignment,
    pub row_dot_start_bytes: u64,
}

impl AttentionBackwardDeltaProblem {
    /// Extracts the standalone delta row-dot stage view from `problem`.
    pub fn from_problem(problem: &AttentionBackwardProblem) -> Self {
        Self {
            batch: problem.batch,
            num_kv_heads: problem.num_kv_heads,
            group: problem.group,
            seq_q: problem.seq_q,
            val_dim: problem.val_dim,
            element: problem.element,
            out_alignment: problem.elem_alignments.out,
            out_start_bytes: problem.start_bytes.out,
            out_grad_alignment: problem.elem_alignments.out_grad,
            out_grad_start_bytes: problem.start_bytes.out_grad,
            row_dot_alignment: problem.elem_alignments.row_dot,
            row_dot_start_bytes: problem.start_bytes.row_dot,
        }
    }
}

impl Composable for AttentionBackwardDeltaProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (DV, self.val_dim),
        ]);
        let out = recorder.input(&[B, KV, G, Q, DV]);
        let out_grad = recorder.input(&[B, KV, G, Q, DV]);
        let prod = recorder.map(MapOp::Mul, &[out, out_grad]);
        let delta = recorder.reduce(prod, Monoid::Sum, &[DV]);
        recorder.output(delta).dynamic(&[B, KV, Q]);
        recorder
            .bind(
                OperandBindingSpec::plain(out, self.element)
                    .with_inner_dim(DV)
                    .with_placement(Placement {
                        elem_alignment: self.out_alignment,
                        start_bytes: self.out_start_bytes,
                    }),
            )
            .bind(
                OperandBindingSpec::plain(out_grad, self.element)
                    .with_inner_dim(DV)
                    .with_placement(Placement {
                        elem_alignment: self.out_grad_alignment,
                        start_bytes: self.out_grad_start_bytes,
                    }),
            )
            .bind(
                OperandBindingSpec::plain(delta, AttentionBackwardProblem::SUM).with_placement(
                    Placement {
                        elem_alignment: self.row_dot_alignment,
                        start_bytes: self.row_dot_start_bytes,
                    },
                ),
            );
    }
}

/// Pure single-stage description of the row-owned adjoint walk computing `(dQ, delta)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBackwardLhsGradProblem {
    pub problem: AttentionBackwardProblem,
}

impl AttentionBackwardLhsGradProblem {
    /// Wraps `problem` as a single-stage `RowGrad` (`dQ` + fused `delta`) view.
    pub fn from_problem(problem: &AttentionBackwardProblem) -> Self {
        Self {
            problem: problem.clone(),
        }
    }
}

impl Composable for AttentionBackwardLhsGradProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let p = &self.problem;
        let base = describe_grad_preamble(p, recorder);
        let out = recorder.input(&[B, KV, G, Q, DV]);
        let prod = recorder.map(MapOp::Mul, &[out, base.out_grad]);
        let delta = recorder.reduce(prod, Monoid::Sum, &[DV]);
        let d_s = describe_d_scores(recorder, base.probs, base.d_probs, delta, base.scale);
        let d_q = recorder.contract(d_s, base.key, Semiring::SumProd, &[S]);
        recorder.output(d_q).output(delta).dynamic(&[B, KV, Q, S]);

        bind_grad_preamble(p, recorder, &base);
        recorder
            .bind(grad_binding(p, out, DualContractGradOperand::Out, Some(DV)))
            .bind(grad_binding(
                p,
                delta,
                DualContractGradOperand::RowDot,
                None,
            ))
            .bind(grad_binding(
                p,
                d_q,
                DualContractGradOperand::LhsGrad,
                Some(D),
            ));
    }
}

/// Pure single-stage description of the column-owned adjoint walk computing `(dK, dV)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBackwardRhsGradProblem {
    pub problem: AttentionBackwardProblem,
}

impl AttentionBackwardRhsGradProblem {
    /// Wraps `problem` as a single-stage 2-output `ColGrad` (`dK`, `dV`) view.
    pub fn from_problem(problem: &AttentionBackwardProblem) -> Self {
        Self {
            problem: problem.clone(),
        }
    }
}

impl Composable for AttentionBackwardRhsGradProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let p = &self.problem;
        let base = describe_grad_preamble(p, recorder);
        let delta = recorder.input(&[B, KV, G, Q]);
        let d_s = describe_d_scores(recorder, base.probs, base.d_probs, delta, base.scale);
        let d_k = recorder.contract(d_s, base.query, Semiring::SumProd, &[G, Q]);
        let d_v = recorder.contract(base.probs, base.out_grad, Semiring::SumProd, &[G, Q]);
        recorder.output(d_k).output(d_v).dynamic(&[B, KV, Q, S]);

        bind_grad_preamble(p, recorder, &base);
        recorder
            .bind(grad_binding(
                p,
                delta,
                DualContractGradOperand::RowDot,
                None,
            ))
            .bind(grad_binding(
                p,
                d_k,
                DualContractGradOperand::Rhs0Grad,
                Some(D),
            ))
            .bind(grad_binding(
                p,
                d_v,
                DualContractGradOperand::Rhs1Grad,
                Some(DV),
            ));
    }
}

/// Pure single-stage description of the hypercube joint adjoint walk computing `(dK, dV, dQ)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBackwardJointGradProblem {
    pub problem: AttentionBackwardProblem,
}

impl AttentionBackwardJointGradProblem {
    /// Wraps `problem` as a single-stage 3-output `JointGrad` (`dK`, `dV`, atomic `dQ`) view.
    pub fn from_problem(problem: &AttentionBackwardProblem) -> Self {
        Self {
            problem: problem.clone(),
        }
    }
}

impl Composable for AttentionBackwardJointGradProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let p = &self.problem;
        let base = describe_grad_preamble(p, recorder);
        let delta = recorder.input(&[B, KV, G, Q]);
        let d_s = describe_d_scores(recorder, base.probs, base.d_probs, delta, base.scale);
        let d_k = recorder.contract(d_s, base.query, Semiring::SumProd, &[G, Q]);
        let d_v = recorder.contract(base.probs, base.out_grad, Semiring::SumProd, &[G, Q]);
        let d_q = recorder.contract(d_s, base.key, Semiring::SumProd, &[S]);
        recorder
            .output(d_k)
            .output(d_v)
            .output(d_q)
            .dynamic(&[B, KV, Q, S]);

        bind_grad_preamble(p, recorder, &base);
        recorder
            .bind(grad_binding(
                p,
                delta,
                DualContractGradOperand::RowDot,
                None,
            ))
            .bind(grad_binding(
                p,
                d_k,
                DualContractGradOperand::Rhs0Grad,
                Some(D),
            ))
            .bind(grad_binding(
                p,
                d_v,
                DualContractGradOperand::Rhs1Grad,
                Some(DV),
            ))
            .bind(grad_binding(
                p,
                d_q,
                DualContractGradOperand::LhsGrad,
                Some(D),
            ));
    }
}

/// Variant of gradient sum copy-cast described by [`AttentionBackwardCopyCastProblem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionBackwardCopyCastKind {
    /// Single-buffer cast of accumulated `f32` query gradients `[B, KV, G, Q, D]`.
    QueryGradient {
        dst_alignment: ElemAlignment,
        dst_start_bytes: u64,
    },
    /// Paired cast of accumulated `f32` key `[B, KV, S, D]` and value `[B, KV, S, DV]` gradients,
    /// omitting the unused head-group axis `G`.
    KeyValueGradients {
        key_dst_alignment: ElemAlignment,
        key_dst_start_bytes: u64,
        value_dst_alignment: ElemAlignment,
        value_dst_start_bytes: u64,
    },
}

/// Pure single-stage description of the plane copy-cast draining `f32` atomic gradient sums into
/// the stored gradient buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionBackwardCopyCastProblem {
    pub batch: usize,
    pub num_kv_heads: usize,
    pub group: usize,
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub val_dim: usize,
    pub dst_elem: ElemType,
    pub kind: AttentionBackwardCopyCastKind,
}

impl AttentionBackwardCopyCastProblem {
    /// Builds the single-buffer copy-cast view for the accumulated query gradient sum.
    pub fn query_gradient(problem: &AttentionBackwardProblem) -> Self {
        Self {
            batch: problem.batch,
            num_kv_heads: problem.num_kv_heads,
            group: problem.group,
            seq_q: problem.seq_q,
            seq_kv: problem.seq_kv,
            head_dim: problem.head_dim,
            val_dim: problem.val_dim,
            dst_elem: problem.element,
            kind: AttentionBackwardCopyCastKind::QueryGradient {
                dst_alignment: problem.elem_alignments.lhs_grad,
                dst_start_bytes: problem.start_bytes.lhs_grad,
            },
        }
    }

    /// Builds the paired copy-cast view for the accumulated key and value gradient sums, omitting
    /// the unused head-group axis `G`.
    pub fn key_gradients(problem: &AttentionBackwardProblem) -> Self {
        Self {
            batch: problem.batch,
            num_kv_heads: problem.num_kv_heads,
            group: problem.group,
            seq_q: problem.seq_q,
            seq_kv: problem.seq_kv,
            head_dim: problem.head_dim,
            val_dim: problem.val_dim,
            dst_elem: problem.element,
            kind: AttentionBackwardCopyCastKind::KeyValueGradients {
                key_dst_alignment: problem.elem_alignments.rhs0_grad,
                key_dst_start_bytes: problem.start_bytes.rhs0_grad,
                value_dst_alignment: problem.elem_alignments.rhs1_grad,
                value_dst_start_bytes: problem.start_bytes.rhs1_grad,
            },
        }
    }
}

impl Composable for AttentionBackwardCopyCastProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let sum = AttentionBackwardProblem::SUM;
        match self.kind {
            AttentionBackwardCopyCastKind::QueryGradient {
                dst_alignment,
                dst_start_bytes,
            } => {
                recorder.dims(&[
                    (B, self.batch),
                    (KV, self.num_kv_heads),
                    (G, self.group),
                    (Q, self.seq_q),
                    (D, self.head_dim),
                ]);
                let src = recorder.input(&[B, KV, G, Q, D]);
                let dst = recorder.map(MapOp::Cast, &[src]);
                recorder.output(dst).dynamic(&[B, KV, Q]);
                recorder
                    .bind(
                        OperandBindingSpec::plain(src, sum)
                            .with_inner_dim(D)
                            .with_placement(Placement {
                                elem_alignment: dense_row_alignment(self.head_dim),
                                start_bytes: 0,
                            }),
                    )
                    .bind(
                        OperandBindingSpec::plain(dst, self.dst_elem)
                            .with_inner_dim(D)
                            .with_placement(Placement {
                                elem_alignment: dst_alignment,
                                start_bytes: dst_start_bytes,
                            }),
                    );
            }
            AttentionBackwardCopyCastKind::KeyValueGradients {
                key_dst_alignment,
                key_dst_start_bytes,
                value_dst_alignment,
                value_dst_start_bytes,
            } => {
                recorder.dims(&[
                    (B, self.batch),
                    (KV, self.num_kv_heads),
                    (S, self.seq_kv),
                    (D, self.head_dim),
                    (DV, self.val_dim),
                ]);
                let key_src = recorder.input(&[B, KV, S, D]);
                let value_src = recorder.input(&[B, KV, S, DV]);
                let key_dst = recorder.map(MapOp::Cast, &[key_src]);
                let value_dst = recorder.map(MapOp::Cast, &[value_src]);
                recorder
                    .output(key_dst)
                    .output(value_dst)
                    .dynamic(&[B, KV, S]);
                recorder
                    .bind(
                        OperandBindingSpec::plain(key_src, sum)
                            .with_inner_dim(D)
                            .with_placement(Placement {
                                elem_alignment: dense_row_alignment(self.head_dim),
                                start_bytes: 0,
                            }),
                    )
                    .bind(
                        OperandBindingSpec::plain(value_src, sum)
                            .with_inner_dim(DV)
                            .with_placement(Placement {
                                elem_alignment: dense_row_alignment(self.val_dim),
                                start_bytes: 0,
                            }),
                    )
                    .bind(
                        OperandBindingSpec::plain(key_dst, self.dst_elem)
                            .with_inner_dim(D)
                            .with_placement(Placement {
                                elem_alignment: key_dst_alignment,
                                start_bytes: key_dst_start_bytes,
                            }),
                    )
                    .bind(
                        OperandBindingSpec::plain(value_dst, self.dst_elem)
                            .with_inner_dim(DV)
                            .with_placement(Placement {
                                elem_alignment: value_dst_alignment,
                                start_bytes: value_dst_start_bytes,
                            }),
                    );
            }
        }
    }
}

struct GradPreamble {
    query: TensorId,
    key: TensorId,
    value: TensorId,
    out_grad: TensorId,
    lse: TensorId,
    scale: TensorId,
    probs: TensorId,
    d_probs: TensorId,
}

fn describe_grad_preamble(
    problem: &AttentionBackwardProblem,
    recorder: &mut CompositionRecorder,
) -> GradPreamble {
    recorder.dims(&[
        (B, problem.batch),
        (KV, problem.num_kv_heads),
        (G, problem.group),
        (Q, problem.seq_q),
        (S, problem.seq_kv),
        (D, problem.head_dim),
        (DV, problem.val_dim),
    ]);
    let query = recorder.input(&[B, KV, G, Q, D]);
    let key = recorder.input(&[B, KV, S, D]);
    let value = recorder.input(&[B, KV, S, DV]);
    let out_grad = recorder.input(&[B, KV, G, Q, DV]);
    let lse = recorder.input(&[B, KV, G, Q]);
    let scale = recorder.scalar();

    let raw_scores = recorder.contract(query, key, Semiring::SumProd, &[D]);
    let scaled = recorder.map(MapOp::Mul, &[raw_scores, scale]);
    let masked = match problem.visibility {
        AttentionVisibility::All => scaled,
        visibility => recorder.map(
            MapOp::BandMask {
                visibility,
                has_external_mask: false,
                has_lengths: false,
            },
            &[scaled],
        ),
    };
    let shifted = recorder.map(MapOp::Sub, &[masked, lse]);
    let probs = recorder.map(MapOp::Exp2, &[shifted]);
    let d_probs = recorder.contract(out_grad, value, Semiring::SumProd, &[DV]);
    GradPreamble {
        query,
        key,
        value,
        out_grad,
        lse,
        scale,
        probs,
        d_probs,
    }
}

fn describe_d_scores(
    recorder: &mut CompositionRecorder,
    probs: TensorId,
    d_probs: TensorId,
    delta: TensorId,
    scale: TensorId,
) -> TensorId {
    let centered = recorder.map(MapOp::Sub, &[d_probs, delta]);
    let d_s_raw = recorder.map(MapOp::Mul, &[probs, centered]);
    recorder.map(MapOp::Mul, &[d_s_raw, scale])
}

fn bind_grad_preamble(
    problem: &AttentionBackwardProblem,
    recorder: &mut CompositionRecorder,
    base: &GradPreamble,
) {
    recorder
        .bind(grad_binding(
            problem,
            base.query,
            DualContractGradOperand::Lhs,
            Some(D),
        ))
        .bind(grad_binding(
            problem,
            base.key,
            DualContractGradOperand::Rhs0,
            Some(D),
        ))
        .bind(grad_binding(
            problem,
            base.value,
            DualContractGradOperand::Rhs1,
            Some(DV),
        ))
        .bind(grad_binding(
            problem,
            base.out_grad,
            DualContractGradOperand::OutGrad,
            Some(DV),
        ))
        .bind(grad_binding(
            problem,
            base.lse,
            DualContractGradOperand::Logsumexp,
            None,
        ));
}

fn grad_binding(
    problem: &AttentionBackwardProblem,
    id: TensorId,
    operand: DualContractGradOperand,
    inner_dim: Option<cubecl::tile::Dimension>,
) -> OperandBindingSpec {
    let elem = problem.elements().get(operand);
    let mut spec = OperandBindingSpec::plain(id, elem).with_placement(Placement {
        elem_alignment: problem.elem_alignments.get(operand),
        start_bytes: problem.start_bytes.get(operand),
    });
    if let Some(dim) = inner_dim {
        spec = spec.with_inner_dim(dim);
    }
    spec
}

fn dense_row_alignment(row_len: usize) -> ElemAlignment {
    match row_len {
        0 => ElemAlignment::ONE,
        n => ElemAlignment::at_start(n as u64, 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_compose::ExecutionPlan;
    use cubek_std::devices;
    use cubek_std::tune_key::LineAlignment;

    #[test]
    fn dense_row_alignment_matches_dense_rows_without_allocating() {
        for row_len in [1usize, 3, 4, 6, 8, 48, 64, 96, 128] {
            let zero_alloc = dense_row_alignment(row_len);
            let dense = ElemAlignment::dense_rows(row_len);
            assert_eq!(
                LineAlignment::of(zero_alloc, ElemAlignment::at_start(0, 4)),
                LineAlignment::of(dense, ElemAlignment::at_start(0, 4)),
                "row_len={row_len}: zero_alloc={zero_alloc:?}, dense={dense:?}"
            );
        }
    }

    #[test]
    fn backward_problem_compiles_to_multi_stage_plan() {
        let hw = devices::h100();
        let problem = AttentionBackwardProblem {
            batch: 2,
            num_kv_heads: 4,
            group: 2,
            seq_q: 32,
            seq_kv: 64,
            head_dim: 64,
            val_dim: 64,
            visibility: AttentionVisibility::All,
            element: ElemType::Float(FloatKind::F16),
            elem_alignments: DualContractGradOperands::from_fn(|_| ElemAlignment::dense_rows(8)),
            start_bytes: DualContractGradOperands::from_fn(|_| 0),
        };
        let plan =
            ExecutionPlan::plan_composable(&hw, &problem).expect("backward composition compiles");
        assert!(plan.stages().len() >= 2);
    }
}
