//! What the selection ([`super::selector::select`]) asks of a packed input: whether the kernels
//! stream its scheme ([`matmul_supported`]).

use crate::kernels::tensor::StoredTensor;
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
use cubek_std::NVFP4_BLOCK;
use cubek_std::layout::stored::Operand;

/// Whether the packed kernels stream `input` packed under `scheme`: the packed int formats
/// (`q4f`/`q4s`/`q8f`/`q8s`), the fp4 one (`e2m1`) or the fp8 ones (`e4m3`/`e5m2`), in
/// either packed-u32 form — `PackedU32(0)` with blocks along the output dimension (the
/// framework's artifact form) or `PackedU32(1)` with blocks along the reduction (the
/// col-requantized serving form) — with block-level scales running the packed
/// direction and covering whole `u32`s (see
/// [`Operand::of_scheme`](cubek_std::layout::stored::Operand::of_scheme)), at any block-scale
/// dtype, and under a second level constant along the packed direction or not; or fp8 under one
/// level of scales constant along the reduction ([`StoredTensor::reads`]). The values must be numbers:
/// an index into a table ([`QuantValue::is_index`]) carries its table beside it, which no packed
/// input here binds, so its codes would be read as the integers they are stored as.
///
/// It takes the device because streaming a packed field means *decoding* it,
/// and whether a decode runs is the device's answer, not the scheme's: asking
/// the scheme alone once said `true` on a device whose kernel failed at codegen
/// on a worker thread and left its output as the allocator had it. Every
/// decode the kernels have is software — `e2m1` included, unpacked as
/// every other read of it is — so the device currently declines nothing, and
/// the parameter is where the next format that needs a named type asks.
///
/// A scheme outside this set still goes through the family's entry — dequantized
/// first, or on the framework's quantized matmul — it just never reaches one
/// of the tiled kernels packed. This is the gate that decides which, so
/// everything downstream may take the form, and the decode, for granted.
pub fn matmul_supported(_hw: &Hardware, scheme: &QuantScheme, input: MatmulOperand) -> bool {
    let value = matches!(
        scheme.value,
        QuantValue::Q4F
            | QuantValue::Q4S
            | QuantValue::Q8F
            | QuantValue::Q8S
            // The fp4 formats' value type: a code rather than a small integer, decoded in
            // software wherever it is read. NVFP4 and MXFP4 differ only in their scale
            // levels, which the packing answers.
            | QuantValue::E2M1
            // The fp8 formats' value types, MXFP8's among them: a byte a code, four a word,
            // decoded in software as `e2m1` is.
            | QuantValue::E4M3
            | QuantValue::E5M2
    );
    let numbers = !scheme.value.is_index();
    // A rule runs ahead of the launch, so the strides that decide the dimension everywhere else are
    // not here and the scheme's own claim answers.
    let dimensions = input.dimensions();
    let packed = Operand::dimension_of(scheme, dimensions)
        .and_then(|dimension| Operand::of_scheme(scheme, dimension, dimensions))
        .is_some();
    value && numbers && (packed || StoredTensor::reads_scales_along(scheme, dimensions))
}

/// Values of `k` one word of an NVFP4 input's scales covers: four one-byte scales, a block each.
pub const NVFP4_SCALE_WORD_SPAN: usize = NVFP4_BLOCK * 4;

/// NVFP4 over a matrix stored with its contraction innermost: `e2m1` values along its last axis,
/// eight to a word, under a `ue4m3` scale every [`NVFP4_BLOCK`] and one `f32` over the whole of
/// it.
pub fn nvfp4_scheme() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_levels([
            BlockScale::per_block([NVFP4_BLOCK as u8], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32),
        ])
        .with_store(QuantStore::PackedU32(0))
}

/// [`nvfp4_scheme`] under one `f32` a row in place of its one over the whole.
#[cfg(test)]
pub(crate) fn nvfp4_row_scaled_scheme() -> QuantScheme {
    use cubecl::quant::scheme::BlockSize;
    nvfp4_scheme().with_levels([
        BlockScale::per_block([NVFP4_BLOCK as u8], ScaleDtype::UE4M3),
        BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
    ])
}
