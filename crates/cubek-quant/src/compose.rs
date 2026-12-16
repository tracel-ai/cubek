//! Declarative [`ProblemComposition`] builders for symmetric per-row dynamic quantization and
//! dequantization over `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ComposedOp, GraphInputs, ProblemComposition, Strategy, ValueSpec};
use cubek_std::Hardware;
use cubek_std::expr::{BinaryOp, ExprId, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};
use cubek_std::tensor::PlainTensor;

/// Row dimension `M`.
pub const M: Dimension = Dimension(0);
/// Column dimension `K` (quantization reduction axis).
pub const K: Dimension = Dimension(1);

/// Mathematical specification of symmetric per-row dynamic quantization:
/// `scale[m] = max(max_k |x[m, k]| / q_max, eps)` and `q[m, k] = clamp(round(x[m, k] / scale[m]), -q_max, q_max)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricRowQuantizeProblem {
    pub rows: usize,
    pub cols: usize,
    pub q_max: f32,
    pub in_elem: ElemType,
    pub out_elem: ElemType,
}

impl SymmetricRowQuantizeProblem {
    /// Build a 3-node [`ProblemComposition`] returning `(quantized[M, K], scale[M])`.
    pub fn composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(M, self.rows), (K, self.cols)]);
        let mut comp = ProblemComposition::new(space);
        let x = comp.add_input(ValueSpec::input(vec![M, K], self.in_elem));

        let amax = comp.reduce(ReductionAlgebra::MaxAbs, vec![K], x, f32_ty);
        let scale = comp.map(
            vec![amax],
            scale_from_amax_expr(self.q_max),
            ValueSpec::intermediate(vec![M], f32_ty),
        );
        let quant = comp.map(
            vec![x, scale],
            quantize_clamp_expr(self.q_max),
            ValueSpec::intermediate(vec![M, K], self.out_elem),
        );

        comp.mark_output(quant);
        comp.mark_output(scale);
        comp
    }

    /// Execute dynamic symmetric per-row quantization on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if composition planning or launch fails.
    pub fn execute(
        &self,
        client: &Client,
        input: PlainTensor,
        quant_out: PlainTensor,
        scale_out: PlainTensor,
        strategy: &Strategy,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<()>::new(self.composition()).map_err(|_| Decline::Unserved {
            why: "invalid symmetric row quantize composition",
        })?;
        // ValueId order: `scale` was created before `quant`, so outputs are `[scale, quant]`.
        op.launch(
            client,
            &hw,
            strategy,
            &GraphInputs::new(vec![input], vec![scale_out, quant_out]),
        )
    }
}

/// Mathematical specification of symmetric per-row dequantization: `out[m, k] = q[m, k] * scale[m]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymmetricRowDequantizeProblem {
    pub rows: usize,
    pub cols: usize,
    pub in_elem: ElemType,
    pub out_elem: ElemType,
}

impl SymmetricRowDequantizeProblem {
    /// Build a 1-node [`ProblemComposition`] dequantizing `q[M, K]` by `scale[M]`.
    pub fn composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(M, self.rows), (K, self.cols)]);
        let mut comp = ProblemComposition::new(space);
        let q = comp.add_input(ValueSpec::input(vec![M, K], self.in_elem));
        let scale = comp.add_input(ValueSpec::input(vec![M], f32_ty));
        let out = comp.map(
            vec![q, scale],
            ExprTree::mul(),
            ValueSpec::intermediate(vec![M, K], self.out_elem),
        );
        comp.mark_output(out);
        comp
    }

    /// Execute symmetric per-row dequantization on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if composition planning or launch fails.
    pub fn execute(
        &self,
        client: &Client,
        quant_in: PlainTensor,
        scale_in: PlainTensor,
        out: PlainTensor,
        strategy: &Strategy,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<()>::new(self.composition()).map_err(|_| Decline::Unserved {
            why: "invalid symmetric row dequantize composition",
        })?;
        op.launch(
            client,
            &hw,
            strategy,
            &GraphInputs::new(vec![quant_in, scale_in], vec![out]),
        )
    }
}

fn scale_from_amax_expr(q_max: f32) -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),
            ExprNode::ConstantBits((1.0f32 / q_max).to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: ExprId(0),
                rhs: ExprId(1),
            },
            ExprNode::ConstantBits(1e-12f32.to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Max,
                lhs: ExprId(2),
                rhs: ExprId(3),
            },
        ],
        root: ExprId(4),
    }
}

fn quantize_clamp_expr(q_max: f32) -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),                  // 0: x
            ExprNode::Input(ExprInput(1)),                  // 1: scale
            ExprNode::Binary {
                op: BinaryOp::Div,
                lhs: ExprId(0),
                rhs: ExprId(1),
            },                                              // 2: x / scale
            ExprNode::Unary {
                op: UnaryOp::Round,
                operand: ExprId(2),
            },                                              // 3: round(x / scale)
            ExprNode::ConstantBits((-q_max).to_bits()),     // 4: -q_max
            ExprNode::ConstantBits(q_max.to_bits()),        // 5: q_max
            ExprNode::Binary {
                op: BinaryOp::Max,
                lhs: ExprId(3),
                rhs: ExprId(4),
            },                                              // 6: max(r, -q_max)
            ExprNode::Binary {
                op: BinaryOp::Min,
                lhs: ExprId(6),
                rhs: ExprId(5),
            },                                              // 7: clamp
        ],
        root: ExprId(7),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::zspace::metadata::Metadata;
    use cubecl::zspace::striding::row_major_contiguous_strides;

    #[test]
    fn compositional_symmetric_row_quant_dequant_round_trip() {
        let client = cubecl::test_device().client();
        let f32_ty = ElemType::Float(FloatKind::F32);
        let (rows, cols) = (7usize, 19usize);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.37).sin() * 3.5)
            .collect();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let handle = client.create_from_slice(&bytes);
        let meta = Metadata::new(vec![rows, cols], row_major_contiguous_strides([rows, cols]));
        let x = PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
            handle, meta, f32_ty,
        ));

        let (_q_h, q_p) = PlainTensor::empty_contiguous(&client, vec![rows, cols].into(), f32_ty);
        let (_s_h, s_p) = PlainTensor::empty_contiguous(&client, vec![rows].into(), f32_ty);
        let (dq_h, dq_p) = PlainTensor::empty_contiguous(&client, vec![rows, cols].into(), f32_ty);

        SymmetricRowQuantizeProblem {
            rows,
            cols,
            q_max: 127.0,
            in_elem: f32_ty,
            out_elem: f32_ty,
        }
        .execute(&client, x, q_p.clone(), s_p.clone(), &Strategy::Heuristic)
        .expect("compositional quantize succeeds");

        SymmetricRowDequantizeProblem {
            rows,
            cols,
            in_elem: f32_ty,
            out_elem: f32_ty,
        }
        .execute(&client, q_p, s_p, dq_p, &Strategy::Heuristic)
        .expect("compositional dequantize succeeds");

        let out_bytes = client.read_one(dq_h.handle).expect("read succeeds");
        let dq: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for (i, (&orig, &rec)) in data.iter().zip(&dq).enumerate() {
            assert!(
                (orig - rec).abs() < 0.05,
                "round-trip mismatch at {i}: orig={orig}, rec={rec}"
            );
        }
    }
}
