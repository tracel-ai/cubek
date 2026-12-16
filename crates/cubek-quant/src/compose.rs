//! Declarative [`ProblemComposition`] builders for symmetric per-row dynamic quantization and
//! dequantization over `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ComposedOp, GraphInputs, ProblemComposition, Strategy};
use cubek_std::Hardware;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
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
        let mut g = ProblemComposition::builder(Space::new(&[(M, self.rows), (K, self.cols)]));
        let x = g.input(&[M, K], self.in_elem);

        let amax = g.reduce(ReductionAlgebra::MaxAbs, &[K], x, f32_ty);
        let scale = g.map(&[amax], scale_from_amax_expr(self.q_max), &[M], f32_ty);
        let quant = g.map(&[x, scale], quantize_clamp_expr(self.q_max), &[M, K], self.out_elem);

        g.outputs(&[quant, scale]);
        g.build().expect("valid symmetric row quantize composition")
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
        op.launch(
            client,
            &hw,
            strategy,
            &GraphInputs::new(vec![input], vec![quant_out, scale_out]),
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
        let mut g = ProblemComposition::builder(Space::new(&[(M, self.rows), (K, self.cols)]));
        let q = g.input(&[M, K], self.in_elem);
        let scale = g.input(&[M], f32_ty);
        let out = g.map(&[q, scale], ExprTree::mul(), &[M, K], self.out_elem);
        g.output(out);
        g.build().expect("valid symmetric row dequantize composition")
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
    let mut e = ExprTree::builder();
    let amax = e.input(0);
    let inv_qmax = e.constant(1.0 / q_max);
    let eps = e.constant(1e-12);
    let scaled = e.mul(amax, inv_qmax);
    let out = e.max(scaled, eps);
    e.finish(out)
}

fn quantize_clamp_expr(q_max: f32) -> ExprTree {
    let mut e = ExprTree::builder();
    let x = e.input(0);
    let scale = e.input(1);
    let lo = e.constant(-q_max);
    let hi = e.constant(q_max);
    let q = e.div(x, scale);
    let r = e.round(q);
    let clamped_lo = e.max(r, lo);
    let out = e.min(clamped_lo, hi);
    e.finish(out)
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
