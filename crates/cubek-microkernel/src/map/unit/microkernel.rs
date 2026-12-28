use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::{Dimension, Partitioning, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::{
    MapGenerator, PrngState, block_scale_address, coarser_scale_level, dequantize_symmetric_values,
    inner_scale_level, linear_line_offset, pack_quantized_word, quantize_symmetric_values,
    round_scale_up, unpack_quantized_word,
};

/// Draws a contiguous run of `out` for one unit from a coordinate-seeded [`PrngState`].
///
/// The PRNG stream index is derived solely from `unit.origin(dim) / N` (never `ABSOLUTE_POS`),
/// guaranteeing deterministic, launch-geometry-independent streams.
#[cube]
pub fn unit_generate_microkernel<E: Numeric, N: Size>(
    unit: &Region,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    param0: f32,
    param1: f32,
    seed0: u32,
    seed1: u32,
    seed2: u32,
    seed3: u32,
    #[comptime] generator: MapGenerator,
) {
    let stream_line = unit.origin(dim) / N::value();
    let mut state = PrngState::<N>::seeded(stream_line, seed0, seed1, seed2, seed3);
    let params = PrngState::<N>::prepare_params::<E>(param0, param1, generator);
    let lines_per_draw = generator.lines_per_draw_count();
    let line_count = out.flat::<E, N>().shape();
    let draws = line_count.div_ceil(lines_per_draw);
    let mut lines = out.flat_mut::<E, N>();
    for nth in 0..draws {
        let drawn = state.draw::<E>(&params, generator);
        #[unroll]
        for k in 0..lines_per_draw {
            let line = nth * lines_per_draw + k;
            if line < line_count {
                lines.write(line, *drawn.index(k));
            }
        }
    }
}

/// Quantizes floating-point values into a natively stored quantization scheme and writes rounded
/// inner (and optional coarser) scales across every unit of `partitioning`.
#[cube]
pub fn unit_quantize_native_microkernel<F: Float, N: Size, FS: Numeric, Q: Numeric>(
    partitioning: &Partitioning,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<Vector<Q, N>>,
    out_scale: &mut Tensor<FS>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    range_min: f32,
    range_max: f32,
    #[comptime] scheme: QuantScheme,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] output_contiguous: bool,
) {
    let total = output.len();
    let rmin = F::cast_from(range_min);
    let rmax = F::cast_from(range_max);

    #[comptime]
    match out_coarser {
        ComptimeOption::Some(coarser_out) => {
            for unit in partitioning {
                let base = unit.origin(dim);
                #[unroll(items_per_unit == 1)]
                for step in 0..items_per_unit {
                    let work_idx = base + step;
                    if work_idx < total {
                        quantize_native_at::<F, N, FS, Q>(
                            work_idx,
                            input,
                            scale,
                            coarser,
                            output,
                            out_scale,
                            ComptimeOption::new_Some(coarser_out),
                            rmin,
                            rmax,
                            scheme,
                            rank,
                            input_contiguous,
                            output_contiguous,
                        );
                    }
                }
            }
        }
        ComptimeOption::None => {
            for unit in partitioning {
                let base = unit.origin(dim);
                #[unroll(items_per_unit == 1)]
                for step in 0..items_per_unit {
                    let work_idx = base + step;
                    if work_idx < total {
                        quantize_native_at::<F, N, FS, Q>(
                            work_idx,
                            input,
                            scale,
                            coarser,
                            output,
                            out_scale,
                            ComptimeOption::new_None(),
                            rmin,
                            rmax,
                            scheme,
                            rank,
                            input_contiguous,
                            output_contiguous,
                        );
                    }
                }
            }
        }
    }
}

/// Quantizes floating-point values into `u32`-packed words (`QS`) and writes rounded inner (and
/// optional coarser) scales across every unit of `partitioning`.
#[cube]
pub fn unit_quantize_packed_microkernel<F: Float, N: Size, FS: Numeric, QS: Int>(
    partitioning: &Partitioning,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<QS>,
    out_scale: &mut Tensor<FS>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    range_min: f32,
    range_max: f32,
    #[comptime] scheme: QuantScheme,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] in_rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] out_rank: usize,
    #[comptime] output_contiguous: bool,
) {
    let total = output.len();
    let rmin = F::cast_from(range_min);
    let rmax = F::cast_from(range_max);

    #[comptime]
    match out_coarser {
        ComptimeOption::Some(coarser_out) => {
            for unit in partitioning {
                let base = unit.origin(dim);
                #[unroll(items_per_unit == 1)]
                for step in 0..items_per_unit {
                    let work_idx = base + step;
                    if work_idx < total {
                        quantize_packed_at::<F, N, FS, QS>(
                            work_idx,
                            input,
                            scale,
                            coarser,
                            output,
                            out_scale,
                            ComptimeOption::new_Some(coarser_out),
                            rmin,
                            rmax,
                            scheme,
                            in_rank,
                            input_contiguous,
                            out_rank,
                            output_contiguous,
                        );
                    }
                }
            }
        }
        ComptimeOption::None => {
            for unit in partitioning {
                let base = unit.origin(dim);
                #[unroll(items_per_unit == 1)]
                for step in 0..items_per_unit {
                    let work_idx = base + step;
                    if work_idx < total {
                        quantize_packed_at::<F, N, FS, QS>(
                            work_idx,
                            input,
                            scale,
                            coarser,
                            output,
                            out_scale,
                            ComptimeOption::new_None(),
                            rmin,
                            rmax,
                            scheme,
                            in_rank,
                            input_contiguous,
                            out_rank,
                            output_contiguous,
                        );
                    }
                }
            }
        }
    }
}

/// Dequantizes natively stored quantized values into floating-point output vectors across every
/// unit of `partitioning`.
#[cube]
pub fn unit_dequantize_native_microkernel<F: Float, N: Size, FS: Numeric, Q: Numeric>(
    partitioning: &Partitioning,
    input: &Tensor<Vector<Q, N>>,
    scale: &Tensor<FS>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<Vector<F, N>>,
    #[comptime] scheme: QuantScheme,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] output_contiguous: bool,
) {
    let total = input.len();
    let n_val = N::value();
    let native_packing = Q::packing_factor();

    for unit in partitioning {
        let base = unit.origin(dim);
        #[unroll(items_per_unit == 1)]
        for step in 0..items_per_unit {
            let work_idx = base + step;
            if work_idx < total {
                let logical_pos = work_idx * n_val * native_packing;
                let (inner_scale, coarser_val) = read_dequantize_scales::<Vector<F, N>, FS>(
                    logical_pos,
                    &*output,
                    scale,
                    coarser,
                    scheme,
                    rank,
                );
                let in_idx = linear_line_offset::<Vector<Q, N>>(
                    work_idx,
                    input,
                    rank,
                    input_contiguous,
                    n_val,
                );
                let out_idx = linear_line_offset::<Vector<F, N>>(
                    work_idx,
                    &*output,
                    rank,
                    output_contiguous,
                    n_val,
                );
                let values = Vector::<F, N>::cast_from(input[in_idx]);
                output[out_idx] =
                    dequantize_symmetric_values::<F, N, FS>(values, inner_scale, coarser_val);
            }
        }
    }
}

/// Dequantizes `u32`-packed words (`QS`) into floating-point output vectors across every unit of
/// `partitioning`.
#[cube]
pub fn unit_dequantize_packed_microkernel<F: Float, NF: Size, FS: Numeric, QS: Int, NQ: Size>(
    partitioning: &Partitioning,
    input: &Tensor<Vector<QS, NQ>>,
    scale: &Tensor<FS>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<Vector<F, NF>>,
    #[comptime] scheme: QuantScheme,
    #[comptime] dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] in_rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] out_rank: usize,
    #[comptime] output_contiguous: bool,
) {
    let total = input.len();
    for unit in partitioning {
        let base = unit.origin(dim);
        #[unroll(items_per_unit == 1)]
        for step in 0..items_per_unit {
            let work_idx = base + step;
            if work_idx < total {
                dequantize_packed_at::<F, NF, FS, QS, NQ>(
                    work_idx,
                    input,
                    scale,
                    coarser,
                    output,
                    scheme,
                    in_rank,
                    input_contiguous,
                    out_rank,
                    output_contiguous,
                );
            }
        }
    }
}

#[cube]
fn write_coarser_scale<TL: CubePrimitive>(
    logical_pos: usize,
    logical_tensor: &Tensor<TL>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    val: f32,
    is_start: bool,
    #[comptime] rank: usize,
    #[comptime] coarser_block: cubecl::quant::scheme::BlockSize,
) {
    #[comptime]
    match out_coarser {
        ComptimeOption::Some(coarser_out) => {
            if is_start {
                let (c_out_offs, _) = block_scale_address(
                    logical_pos,
                    logical_tensor,
                    &*coarser_out,
                    rank,
                    coarser_block,
                );
                coarser_out[c_out_offs] = val;
            }
        }
        ComptimeOption::None => {}
    }
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
fn read_and_write_quantize_scales<TL: CubePrimitive, F: Float, FS: Numeric>(
    logical_pos: usize,
    logical_tensor: &Tensor<TL>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    out_scale: &mut Tensor<FS>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    #[comptime] scheme: QuantScheme,
    #[comptime] rank: usize,
) -> (FS, ComptimeOption<f32>) {
    let coarser_val = #[comptime]
    match coarser.clone() {
        ComptimeOption::Some(coarser_in) => {
            let coarser_block = comptime!(
                coarser_scale_level(&scheme)
                    .expect("two-level quantization scheme carries a coarser scale level")
                    .size
            );
            let (c_in_offs, c_is_start) =
                block_scale_address(logical_pos, logical_tensor, coarser_in, rank, coarser_block);
            let val = coarser_in[c_in_offs];
            write_coarser_scale(
                logical_pos,
                logical_tensor,
                out_coarser,
                val,
                c_is_start,
                rank,
                coarser_block,
            );
            ComptimeOption::new_Some(val)
        }
        ComptimeOption::None => ComptimeOption::new_None(),
    };

    let inner = comptime!(inner_scale_level(&scheme));
    let (scale_in_offs, inner_is_start) =
        block_scale_address(logical_pos, logical_tensor, scale, rank, inner.size);
    let inner_scale = round_scale_up::<F, FS>(scale[scale_in_offs], inner.dtype);
    if inner_is_start {
        let (scale_out_offs, _) =
            block_scale_address(logical_pos, logical_tensor, &*out_scale, rank, inner.size);
        out_scale[scale_out_offs] = inner_scale;
    }

    (inner_scale, coarser_val)
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
fn read_dequantize_scales<TL: CubePrimitive, FS: Numeric>(
    logical_pos: usize,
    logical_tensor: &Tensor<TL>,
    scale: &Tensor<FS>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    #[comptime] scheme: QuantScheme,
    #[comptime] rank: usize,
) -> (FS, ComptimeOption<f32>) {
    let inner_block = comptime!(inner_scale_level(&scheme).size);
    let (scale_offs, _) =
        block_scale_address(logical_pos, logical_tensor, scale, rank, inner_block);
    let inner_scale = scale[scale_offs];
    let coarser_val = #[comptime]
    match coarser.clone() {
        ComptimeOption::Some(coarser_in) => {
            let coarser_block = comptime!(
                coarser_scale_level(&scheme)
                    .expect("two-level dequantization scheme carries a coarser scale level")
                    .size
            );
            let (c_offs, _) =
                block_scale_address(logical_pos, logical_tensor, coarser_in, rank, coarser_block);
            ComptimeOption::new_Some(coarser_in[c_offs])
        }
        ComptimeOption::None => ComptimeOption::new_None(),
    };
    (inner_scale, coarser_val)
}

#[cube]
fn quantize_native_at<F: Float, N: Size, FS: Numeric, Q: Numeric>(
    work_idx: usize,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<Vector<Q, N>>,
    out_scale: &mut Tensor<FS>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    range_min: F,
    range_max: F,
    #[comptime] scheme: QuantScheme,
    #[comptime] rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] output_contiguous: bool,
) {
    let native_packing = Q::packing_factor();
    let in_pos = work_idx * N::value() * native_packing;
    let (inner_scale, coarser_val) = read_and_write_quantize_scales::<Vector<F, N>, F, FS>(
        in_pos,
        input,
        scale,
        coarser,
        out_scale,
        out_coarser,
        scheme,
        rank,
    );
    let n_val = N::value();
    let in_idx = linear_line_offset::<Vector<F, N>>(work_idx, input, rank, input_contiguous, n_val);
    let out_idx =
        linear_line_offset::<Vector<Q, N>>(work_idx, &*output, rank, output_contiguous, n_val);
    let quantized = quantize_symmetric_values::<F, N, FS>(
        input[in_idx],
        inner_scale,
        coarser_val,
        range_min,
        range_max,
        scheme.value,
    );
    output[out_idx] = Vector::cast_from(quantized);
}

#[cube]
fn quantize_and_pack_word<F: Float, NW: Size, FS: Numeric, QS: Int>(
    values: Vector<F, NW>,
    inner_scale: FS,
    coarser_val: ComptimeOption<f32>,
    range_min: F,
    range_max: F,
    #[comptime] quant: cubecl::quant::scheme::QuantValue,
) -> QS {
    let quantized = quantize_symmetric_values::<F, NW, FS>(
        values,
        inner_scale,
        coarser_val,
        range_min,
        range_max,
        quant,
    );
    pack_quantized_word::<F, NW, QS>(quantized, quant)
}

#[cube]
fn quantize_packed_at<F: Float, N: Size, FS: Numeric, QS: Int>(
    work_idx: usize,
    input: &Tensor<Vector<F, N>>,
    scale: &Tensor<F>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<QS>,
    out_scale: &mut Tensor<FS>,
    out_coarser: ComptimeOption<&mut Tensor<f32>>,
    range_min: F,
    range_max: F,
    #[comptime] scheme: QuantScheme,
    #[comptime] in_rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] out_rank: usize,
    #[comptime] output_contiguous: bool,
) {
    let num_quants = scheme.num_quants();
    let packed_pos = work_idx * num_quants;
    let (inner_scale, coarser_val) = read_and_write_quantize_scales::<Vector<F, N>, F, FS>(
        packed_pos,
        input,
        scale,
        coarser,
        out_scale,
        out_coarser,
        scheme,
        in_rank,
    );

    let out_idx = linear_line_offset::<QS>(work_idx, &*output, out_rank, output_contiguous, 1usize);
    let n_val = N::value();
    if comptime!(n_val == num_quants) {
        let in_idx =
            linear_line_offset::<Vector<F, N>>(work_idx, input, in_rank, input_contiguous, n_val);
        output[out_idx] = quantize_and_pack_word::<F, N, FS, QS>(
            input[in_idx],
            inner_scale,
            coarser_val,
            range_min,
            range_max,
            scheme.value,
        );
    } else {
        let size!(NQ) = num_quants;
        let mut values = Vector::<F, NQ>::empty();
        #[unroll]
        for i in 0..num_quants {
            let elem_idx = linear_line_offset::<Vector<F, N>>(
                packed_pos + i,
                input,
                in_rank,
                input_contiguous,
                1usize,
            );
            values.insert(i, input[elem_idx].extract(0usize));
        }
        output[out_idx] = quantize_and_pack_word::<F, NQ, FS, QS>(
            values,
            inner_scale,
            coarser_val,
            range_min,
            range_max,
            scheme.value,
        );
    }
}

#[cube]
fn dequantize_packed_at<F: Float, NF: Size, FS: Numeric, QS: Int, NQ: Size>(
    work_idx: usize,
    input: &Tensor<Vector<QS, NQ>>,
    scale: &Tensor<FS>,
    coarser: &ComptimeOption<&Tensor<f32>>,
    output: &mut Tensor<Vector<F, NF>>,
    #[comptime] scheme: QuantScheme,
    #[comptime] in_rank: usize,
    #[comptime] input_contiguous: bool,
    #[comptime] out_rank: usize,
    #[comptime] output_contiguous: bool,
) {
    let num_quants = scheme.num_quants();
    let nq_val = NQ::value();
    let nf_val = NF::value();
    let in_idx =
        linear_line_offset::<Vector<QS, NQ>>(work_idx, input, in_rank, input_contiguous, nq_val);
    let packed_words = input[in_idx];
    let base_pos = work_idx * nq_val * num_quants;

    #[unroll]
    for i in 0..nq_val {
        let pos = base_pos + i * num_quants;
        let (inner_scale, coarser_val) = read_dequantize_scales::<Vector<F, NF>, FS>(
            pos, &*output, scale, coarser, scheme, out_rank,
        );
        if comptime!(nf_val == num_quants) {
            let floats = unpack_quantized_word::<F, NF, QS>(packed_words.extract(i), scheme);
            let out_idx = linear_line_offset::<Vector<F, NF>>(
                work_idx * nq_val + i,
                &*output,
                out_rank,
                output_contiguous,
                nf_val,
            );
            output[out_idx] =
                dequantize_symmetric_values::<F, NF, FS>(floats, inner_scale, coarser_val);
        } else {
            let size!(NU) = num_quants;
            let floats = unpack_quantized_word::<F, NU, QS>(packed_words.extract(i), scheme);
            let deq = dequantize_symmetric_values::<F, NU, FS>(floats, inner_scale, coarser_val);
            #[unroll]
            for j in 0..num_quants {
                let elem_idx = linear_line_offset::<Vector<F, NF>>(
                    pos + j,
                    &*output,
                    out_rank,
                    output_contiguous,
                    1usize,
                );
                output[elem_idx] = Vector::new(deq.extract(j));
            }
        }
    }
}
