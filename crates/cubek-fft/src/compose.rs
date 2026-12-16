//! Compositional 1-D batched complex DFT/FFT plugged into `cubek-compose` as a `DomainTransform`
//! [`MicrokernelSet`].

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Region, Space, Tile};
use cubek_compose::{
    ComposedOp, GraphInputs, MicrokernelCall, MicrokernelSet, ProblemComposition,
    StandardMicrokernelSet, Strategy, TileTable, ValueSpec,
};
use cubek_std::Hardware;
use cubek_std::scope::Scope as ExecScope;
use cubek_std::tensor::PlainTensor;

use crate::FftNormalization;

/// Batch dimension `B`.
pub const B: Dimension = Dimension(0);
/// Frequency / output bin dimension `OUT_F`.
pub const OUT_F: Dimension = Dimension(1);
/// Input sample dimension `IN_F` (consumed across the full row by the transform).
pub const IN_F: Dimension = Dimension(2);

/// Domain-transform payload configuring one batched complex 1-D FFT/IFFT stage over split `(re, im)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fft1dTransform {
    pub len: usize,
    pub inverse: bool,
    pub normalization: FftNormalization,
}

/// Mathematical specification of a batched 1-D complex FFT/IFFT over split `(re, im)` tensors of
/// shape `[batch, len]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fft1dProblem {
    pub batch: usize,
    pub len: usize,
    pub inverse: bool,
    pub normalization: FftNormalization,
}

impl Fft1dProblem {
    /// Build a 1-node [`ProblemComposition<Fft1dTransform>`] mapping `(in_re, in_im)` to
    /// `(out_re, out_im)`.
    pub fn composition(&self) -> ProblemComposition<Fft1dTransform> {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(B, self.batch), (OUT_F, self.len), (IN_F, self.len)]);
        let mut comp = ProblemComposition::new(space);
        let in_re = comp.add_input(ValueSpec::input(vec![B, IN_F], f32_ty));
        let in_im = comp.add_input(ValueSpec::input(vec![B, IN_F], f32_ty));
        let outs = comp.extension(
            vec![in_re, in_im],
            vec![
                ValueSpec::intermediate(vec![B, OUT_F], f32_ty),
                ValueSpec::intermediate(vec![B, OUT_F], f32_ty),
            ],
            Fft1dTransform {
                len: self.len,
                inverse: self.inverse,
                normalization: self.normalization,
            },
        );
        comp.mark_output(outs[0]);
        comp.mark_output(outs[1]);
        comp
    }

    /// Execute the batched 1-D complex transform through `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if planning or launch fails.
    pub fn execute(
        &self,
        client: &Client,
        in_re: PlainTensor,
        in_im: PlainTensor,
        out_re: PlainTensor,
        out_im: PlainTensor,
        strategy: &Strategy,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<Fft1dTransform, FftMicrokernelSet>::new(self.composition())
            .map_err(|_| Decline::Unserved {
                why: "invalid fft1d composition",
            })?;
        op.launch(
            client,
            &hw,
            strategy,
            &GraphInputs::new(vec![in_re, in_im], vec![out_re, out_im]),
        )
    }
}

/// [`MicrokernelSet`] dispatching [`Fft1dTransform`] and delegating all standard calls to
/// [`StandardMicrokernelSet`].
pub struct FftMicrokernelSet;

#[cube]
fn extract_lane<E: Numeric, W: Size>(vec: Vector<E, W>, lane: usize) -> E {
    let mut out = vec.extract(0usize);
    #[unroll]
    for i in 1..W::value() {
        out = select(lane == i, vec.extract(i), out);
    }
    out
}

#[cube]
fn fft1d_strided(
    region: &Region,
    in_re: &Tile,
    in_im: &Tile,
    out_re: &mut Tile,
    out_im: &mut Tile,
    #[comptime] transform: Fft1dTransform,
    start: usize,
    stride: usize,
) {
    let size!(InW) = in_re.vector_size();
    let size!(OutW) = out_re.vector_size();
    let out_space = out_re.space();
    let out_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));

    let f_ext = comptime!(out_space.extent(OUT_F));
    let f_origin = region.origin(OUT_F);
    let n = comptime!(transform.len);

    let sign = comptime!(if transform.inverse { 1.0f64 } else { -1.0f64 });
    let norm = comptime!(match transform.normalization {
        FftNormalization::None => 1.0f64,
        FftNormalization::ByN => 1.0 / (n as f64),
        FftNormalization::Ortho => 1.0 / (n as f64).sqrt(),
    });
    let two_pi_over_n = comptime!(sign * core::f64::consts::TAU / (n as f64));

    let in_re_view = in_re.flat::<f32, InW>();
    let in_im_view = in_im.flat::<f32, InW>();
    let mut out_re_view = out_re.flat_mut::<f32, OutW>();
    let mut out_im_view = out_im.flat_mut::<f32, OutW>();

    let mut line = start;
    while line < total_lines {
        let mut re_vec = Vector::<f32, OutW>::empty();
        let mut im_vec = Vector::<f32, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            if out_idx < out_cells {
                let local_b = out_idx / f_ext;
                let local_k = out_idx % f_ext;
                let k = f_origin + local_k;
                let row_base = local_b * n;

                let mut sum_re = 0.0f32;
                let mut sum_im = 0.0f32;
                for j in 0..n {
                    let angle = f32::cast_from(k * j) * f32::new(two_pi_over_n);
                    let c = angle.cos();
                    let s = angle.sin();
                    let off = row_base + j;
                    let xr = extract_lane::<f32, InW>(
                        in_re_view.read(off / InW::value()),
                        off % InW::value(),
                    );
                    let xi = extract_lane::<f32, InW>(
                        in_im_view.read(off / InW::value()),
                        off % InW::value(),
                    );
                    sum_re += xr * c - xi * s;
                    sum_im += xr * s + xi * c;
                }
                re_vec.insert(lane, sum_re * f32::new(norm));
                im_vec.insert(lane, sum_im * f32::new(norm));
            }
        }
        out_re_view.write(line, re_vec);
        out_im_view.write(line, im_vec);
        line += stride;
    }
}

#[cube]
impl MicrokernelSet<Fft1dTransform> for FftMicrokernelSet {
    fn call(
        #[comptime] call: MicrokernelCall<Fft1dTransform>,
        region: &Region,
        tiles: &mut TileTable,
    ) {
        if comptime!(matches!(call, MicrokernelCall::Extension { .. })) {
            let (exec_scope, in0, in1, out0, out1, transform) = comptime!(match call {
                MicrokernelCall::Extension {
                    scope,
                    inputs,
                    outputs,
                    payload,
                } => (scope, inputs[0], inputs[1], outputs[0], outputs[1], payload),
                _ => unreachable!(),
            });
            let src_re = tiles.tile_cloned(in0);
            let src_im = tiles.tile_cloned(in1);
            let mut dst_re = tiles.tile_cloned(out0);
            let mut dst_im = tiles.tile_cloned(out1);
            match comptime!(exec_scope) {
                ExecScope::Unit | ExecScope::UnitGroup(_) => {
                    fft1d_strided(
                        region,
                        &src_re,
                        &src_im,
                        &mut dst_re,
                        &mut dst_im,
                        transform,
                        0usize,
                        1usize,
                    );
                }
                ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                    fft1d_strided(
                        region,
                        &src_re,
                        &src_im,
                        &mut dst_re,
                        &mut dst_im,
                        transform,
                        UNIT_POS_PLANE as usize,
                        PLANE_DIM as usize,
                    );
                }
                ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                    fft1d_strided(
                        region,
                        &src_re,
                        &src_im,
                        &mut dst_re,
                        &mut dst_im,
                        transform,
                        UNIT_POS as usize,
                        CUBE_DIM as usize,
                    );
                }
            }
        } else {
            let std_call = comptime!(call.into_standard().expect("non-extension call"));
            StandardMicrokernelSet::call(std_call, region, tiles);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::zspace::metadata::Metadata;
    use cubecl::zspace::striding::row_major_contiguous_strides;

    #[test]
    fn compositional_fft1d_forward_inverse_round_trip() {
        let client = cubecl::test_device().client();
        let f32_ty = ElemType::Float(FloatKind::F32);
        let (batch, len) = (3usize, 16usize);
        let re_data: Vec<f32> = (0..batch * len).map(|i| ((i as f32) * 0.25).sin()).collect();
        let im_data: Vec<f32> = (0..batch * len).map(|i| ((i as f32) * 0.13).cos()).collect();

        let upload = |vals: &[f32]| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let handle = client.create_from_slice(&bytes);
            let meta = Metadata::new(vec![batch, len], row_major_contiguous_strides([batch, len]));
            PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
                handle, meta, f32_ty,
            ))
        };

        let in_re = upload(&re_data);
        let in_im = upload(&im_data);
        let (_f_re_h, f_re_p) = PlainTensor::empty_contiguous(&client, vec![batch, len].into(), f32_ty);
        let (_f_im_h, f_im_p) = PlainTensor::empty_contiguous(&client, vec![batch, len].into(), f32_ty);
        let (b_re_h, b_re_p) = PlainTensor::empty_contiguous(&client, vec![batch, len].into(), f32_ty);
        let (b_im_h, b_im_p) = PlainTensor::empty_contiguous(&client, vec![batch, len].into(), f32_ty);

        Fft1dProblem {
            batch,
            len,
            inverse: false,
            normalization: FftNormalization::None,
        }
        .execute(&client, in_re, in_im, f_re_p.clone(), f_im_p.clone(), &Strategy::Heuristic)
        .expect("compositional forward fft succeeds");

        Fft1dProblem {
            batch,
            len,
            inverse: true,
            normalization: FftNormalization::ByN,
        }
        .execute(&client, f_re_p, f_im_p, b_re_p, b_im_p, &Strategy::Heuristic)
        .expect("compositional inverse fft succeeds");

        let read = |h: cubecl::std::tensor::TensorHandle| -> Vec<f32> {
            let bytes = client.read_one(h.handle).expect("read succeeds");
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let rec_re = read(b_re_h);
        let rec_im = read(b_im_h);
        for i in 0..batch * len {
            assert!(
                (rec_re[i] - re_data[i]).abs() < 1e-4,
                "re mismatch at {i}: {} vs {}",
                rec_re[i],
                re_data[i]
            );
            assert!(
                (rec_im[i] - im_data[i]).abs() < 1e-4,
                "im mismatch at {i}: {} vs {}",
                rec_im[i],
                im_data[i]
            );
        }
    }
}
