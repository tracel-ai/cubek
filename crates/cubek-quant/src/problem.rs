//! Composable problem descriptions for symmetric quantization ([`QuantizeProblem`]),
//! dequantization ([`DequantizeProblem`]), and tiled 2-D dequantization
//! ([`DequantizeTiledProblem`]).

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::Dimension;
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::operand::OperandBindingSpec;

use crate::scheme::QuantScheme;

/// Logical 1-D work-item dimension shared by unit-scope quantization and dequantization stages.
pub const WORK: Dimension = Dimension(0);

/// Symmetric quantization problem over `work_items` vector/word units, writing quantized values,
/// rounded-up inner scales, and (for two-level schemes) copied coarser scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeProblem {
    /// Total logical work items covered by the launch grid.
    pub work_items: usize,
    /// Input floating-point element type.
    pub input_elem: ElemType,
    /// Inner scale storage element type.
    pub scale_elem: ElemType,
    /// Quantized output values storage element type.
    pub output_elem: ElemType,
    /// Target quantization scheme (1- or 2-level, native or packed `u32`).
    pub scheme: QuantScheme,
    /// Whether a coarser second scale level accompanies the inner level.
    pub has_coarser: bool,
}

impl Composable for QuantizeProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(WORK, self.work_items)]);
        let x = recorder.input(&[WORK]);
        let scale_in = recorder.input(&[WORK]);
        let coarser_in = self.has_coarser.then(|| recorder.input(&[WORK]));
        let q_out = match coarser_in {
            Some(c_in) => recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: self.scheme,
                },
                &[x, scale_in, c_in],
            ),
            None => recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: self.scheme,
                },
                &[x, scale_in],
            ),
        };
        let scale_out = recorder.map(MapOp::RoundScaleUp, &[scale_in]);
        let coarser_out = coarser_in.map(|c_in| recorder.map(MapOp::Identity, &[c_in]));

        recorder.output(q_out);
        recorder.output(scale_out);
        if let Some(c_out) = coarser_out {
            recorder.output(c_out);
        }
        recorder.dynamic(&[WORK]);

        recorder.bind_plain(x, self.input_elem);
        recorder.bind_plain(scale_in, self.input_elem);
        recorder.bind(OperandBindingSpec::stored(
            q_out,
            self.output_elem,
            self.scheme,
        ));
        recorder.bind_plain(scale_out, self.scale_elem);
        if let (Some(c_in), Some(c_out)) = (coarser_in, coarser_out) {
            let f32_elem = ElemType::Float(FloatKind::F32);
            recorder.bind_plain(c_in, f32_elem);
            recorder.bind_plain(c_out, f32_elem);
        }
    }
}

/// Symmetric dequantization problem over `work_items` vector/word units reconstructing stored
/// quantized values under 1- or 2-level scales into floating-point output elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequantizeProblem {
    /// Total logical work items covered by the launch grid.
    pub work_items: usize,
    /// Quantized input values storage element type.
    pub input_elem: ElemType,
    /// Inner scale storage element type.
    pub scale_elem: ElemType,
    /// Output floating-point element type.
    pub output_elem: ElemType,
    /// Source quantization scheme (1- or 2-level, native or packed `u32`).
    pub scheme: QuantScheme,
    /// Whether a coarser second scale level accompanies the inner level.
    pub has_coarser: bool,
}

impl Composable for DequantizeProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(WORK, self.work_items)]);
        let q_in = recorder.input(&[WORK]);
        let scale_in = recorder.input(&[WORK]);
        let coarser_in = self.has_coarser.then(|| recorder.input(&[WORK]));
        let out = match coarser_in {
            Some(c_in) => recorder.map(MapOp::Cast, &[q_in, scale_in, c_in]),
            None => recorder.map(MapOp::Cast, &[q_in, scale_in]),
        };

        recorder.output(out).dynamic(&[WORK]);

        recorder.bind(OperandBindingSpec::stored(
            q_in,
            self.input_elem,
            self.scheme,
        ));
        recorder.bind_plain(scale_in, self.scale_elem);
        if let Some(c_in) = coarser_in {
            recorder.bind_plain(c_in, ElemType::Float(FloatKind::F32));
        }
        recorder.bind_plain(out, self.output_elem);
    }
}

/// 2-D `[M, N]` tiled dequantization problem decoding natively stored 8-bit per-tensor
/// `f32`-scaled quantized words directly into a floating-point matrix via `Tile::dequantize_from`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequantizeTiledProblem {
    /// Matrix row count.
    pub rows: usize,
    /// Matrix column count.
    pub cols: usize,
    /// Source native 8-bit per-tensor `f32`-scaled quantization scheme.
    pub scheme: QuantScheme,
    /// Output floating-point element type.
    pub output_elem: ElemType,
}

impl Composable for DequantizeTiledProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.rows), (N, self.cols)]);
        let q_in = recorder.input(&[M, N]);
        let out = recorder.map(MapOp::Cast, &[q_in]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::stored(
            q_in,
            ElemType::UInt(UIntKind::U32),
            self.scheme,
        ));
        recorder.bind_plain(out, self.output_elem);
    }
}
