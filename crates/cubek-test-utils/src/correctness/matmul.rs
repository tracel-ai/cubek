//! Host CPU matrix multiplication reference ([`HostMatmul`]), accumulated in `f64` with
//! right-aligned NumPy batch broadcasting.

use cubecl::ir::ElemType;
use cubecl::zspace::Shape;

use crate::{HostData, HostDataVec, Progress, StridedLayout};

/// Host CPU matrix multiplication reference, accumulated in `f64`.
///
/// # Assumptions
///
/// - `lhs` and `rhs` have rank `>= 2`.
/// - `lhs.shape[lhs_rank - 1] == rhs.shape[rhs_rank - 2]` (matching contraction extent `k`).
/// - Leading batch dimensions of `lhs` and `rhs` are right-aligned broadcast-compatible.
///
/// # Guarantees
///
/// - Accumulates every dot product in `f64` and converts each output cell to `out_dtype`.
/// - Allocates zero GPU memory.
/// - Handles zero extents (`m == 0`, `n == 0`, `k == 0`, or zero batch extent) without panicking.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostMatmul;

impl HostMatmul {
    /// Right-aligned NumPy broadcast of `lhs_batches` and `rhs_batches`, or `None` when any
    /// aligned pair differs with neither equal to 1. Preserves size-0 axes when broadcast with 1.
    pub fn broadcast_batch_shape(
        lhs_batches: &[usize],
        rhs_batches: &[usize],
    ) -> Option<Vec<usize>> {
        let rank = lhs_batches.len().max(rhs_batches.len());
        let mut out = Vec::with_capacity(rank);
        for d in 0..rank {
            let lhs = d
                .checked_sub(rank - lhs_batches.len())
                .map_or(1, |i| lhs_batches[i]);
            let rhs = d
                .checked_sub(rank - rhs_batches.len())
                .map_or(1, |i| rhs_batches[i]);
            let dim = match (lhs, rhs) {
                (a, b) if a == b => a,
                (1, b) => b,
                (a, 1) => a,
                _ => return None,
            };
            out.push(dim);
        }
        Some(out)
    }

    /// Output shape `[..out_batches, m, n]` for `lhs_shape` × `rhs_shape`, or `None` when ranks
    /// are `< 2`, contraction dims mismatch, or batches cannot broadcast.
    pub fn output_shape(lhs_shape: &[usize], rhs_shape: &[usize]) -> Option<Shape> {
        let lhs_rank = lhs_shape.len();
        let rhs_rank = rhs_shape.len();
        if lhs_rank < 2 || rhs_rank < 2 || lhs_shape[lhs_rank - 1] != rhs_shape[rhs_rank - 2] {
            return None;
        }
        let mut out =
            Self::broadcast_batch_shape(&lhs_shape[..lhs_rank - 2], &rhs_shape[..rhs_rank - 2])?;
        out.push(lhs_shape[lhs_rank - 2]);
        out.push(rhs_shape[rhs_rank - 1]);
        Some(Shape::from(out))
    }

    /// Total number of output cells written by [`evaluate`](Self::evaluate).
    pub fn total_output_count(lhs_shape: &[usize], rhs_shape: &[usize]) -> u64 {
        Self::output_shape(lhs_shape, rhs_shape)
            .map_or(0, |shape| shape.iter().product::<usize>() as u64)
    }

    /// Computes `lhs @ rhs` on the host in `f64`, returning row-major [`HostData`] in `out_dtype`.
    ///
    /// # Panics
    ///
    /// Where `lhs` and `rhs` break [`HostMatmul`]'s Assumptions (rank `< 2`, mismatched `k`, or
    /// non-broadcastable batches).
    pub fn evaluate(
        lhs: &HostData,
        rhs: &HostData,
        out_dtype: ElemType,
        progress: Option<&Progress>,
    ) -> HostData {
        let out_shape = Self::output_shape(&lhs.shape, &rhs.shape).unwrap_or_else(|| {
            panic!(
                "HostMatmul::evaluate: incompatible shapes {:?} and {:?}",
                lhs.shape, rhs.shape
            )
        });
        let lhs_rank = lhs.shape.len();
        let rhs_rank = rhs.shape.len();
        let out_rank = out_shape.len();
        let m = lhs.shape[lhs_rank - 2];
        let k = lhs.shape[lhs_rank - 1];
        let n = rhs.shape[rhs_rank - 1];
        let out_batches = &out_shape[..out_rank - 2];
        let lhs_batches = &lhs.shape[..lhs_rank - 2];
        let rhs_batches = &rhs.shape[..rhs_rank - 2];
        let batch_count: usize = out_batches.iter().product();
        let total = batch_count * m * n;
        if let Some(p) = progress {
            p.set_total(total as u64);
        }

        let mut out = vec![0.0f64; total];
        let mut batch_coords = vec![0usize; out_batches.len()];
        let mut lhs_index = vec![0usize; lhs_rank];
        let mut rhs_index = vec![0usize; rhs_rank];
        let lhs_batch_offset = out_batches.len() - lhs_batches.len();
        let rhs_batch_offset = out_batches.len() - rhs_batches.len();

        for batch_flat in 0..batch_count {
            decode_batch_coords(batch_flat, out_batches, &mut batch_coords);
            map_right_aligned_batches(
                &batch_coords[lhs_batch_offset..],
                lhs_batches,
                &mut lhs_index,
            );
            map_right_aligned_batches(
                &batch_coords[rhs_batch_offset..],
                rhs_batches,
                &mut rhs_index,
            );

            for i in 0..m {
                lhs_index[lhs_rank - 2] = i;
                for j in 0..n {
                    rhs_index[rhs_rank - 1] = j;
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        lhs_index[lhs_rank - 1] = kk;
                        rhs_index[rhs_rank - 2] = kk;
                        sum += lhs.get_f64(&lhs_index) * rhs.get_f64(&rhs_index);
                    }
                    out[batch_flat * (m * n) + i * n + j] = sum;
                    if let Some(p) = progress {
                        p.bump();
                    }
                }
            }
        }

        let strides = StridedLayout::RowMajor.compute_strides(&out_shape);
        let data = HostDataVec::from((out, out_dtype));
        HostData {
            data,
            shape: out_shape,
            strides,
        }
    }
}

fn decode_batch_coords(mut flat: usize, batches: &[usize], coords: &mut [usize]) {
    for d in (0..batches.len()).rev() {
        coords[d] = flat % batches[d];
        flat /= batches[d];
    }
}

fn map_right_aligned_batches(src_coords: &[usize], operand_batches: &[usize], index: &mut [usize]) {
    for d in 0..operand_batches.len() {
        index[d] = match operand_batches[d] {
            1 => 0,
            _ => src_coords[d],
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn broadcast_preserves_zero_axis_against_one() {
        assert_eq!(HostMatmul::broadcast_batch_shape(&[0], &[1]), Some(vec![0]));
        assert_eq!(
            HostMatmul::broadcast_batch_shape(&[2, 1], &[3]),
            Some(vec![2, 3])
        );
        assert_eq!(HostMatmul::broadcast_batch_shape(&[2], &[3]), None);
    }

    #[test]
    fn evaluate_broadcasts_rank3_lhs_against_rank2_rhs() {
        // lhs: [2, 2, 2], rhs: [2, 2]
        let lhs = HostData::row_major(
            HostDataVec::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            Shape::new([2, 2, 2]),
        );
        let rhs = HostData::row_major(
            HostDataVec::F32(vec![1.0, 0.0, 0.0, 2.0]),
            Shape::new([2, 2]),
        );
        let out = HostMatmul::evaluate(&lhs, &rhs, F32, None);
        assert_eq!(out.shape.as_slice(), &[2, 2, 2]);
        let HostDataVec::F32(values) = out.data else {
            panic!("expected f32 output");
        };
        assert_eq!(values, vec![1.0, 4.0, 3.0, 8.0, 5.0, 12.0, 7.0, 16.0]);
    }

    #[test]
    fn evaluate_broadcasts_rank2_lhs_against_rank3_rhs() {
        // lhs: [2, 2], rhs: [2, 2, 2]
        let lhs = HostData::row_major(
            HostDataVec::F32(vec![1.0, 2.0, 3.0, 4.0]),
            Shape::new([2, 2]),
        );
        let rhs = HostData::row_major(
            HostDataVec::F32(vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]),
            Shape::new([2, 2, 2]),
        );
        let out = HostMatmul::evaluate(&lhs, &rhs, F32, None);
        assert_eq!(out.shape.as_slice(), &[2, 2, 2]);
        let HostDataVec::F32(values) = out.data else {
            panic!("expected f32 output");
        };
        assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn evaluate_handles_zero_contraction_as_zeros() {
        let lhs = HostData::row_major(HostDataVec::F32(vec![]), Shape::new([2, 0]));
        let rhs = HostData::row_major(HostDataVec::F32(vec![]), Shape::new([0, 3]));
        let out = HostMatmul::evaluate(&lhs, &rhs, F32, None);
        assert_eq!(out.shape.as_slice(), &[2, 3]);
        let HostDataVec::F32(values) = out.data else {
            panic!("expected f32 output");
        };
        assert_eq!(values, vec![0.0; 6]);
    }
}
