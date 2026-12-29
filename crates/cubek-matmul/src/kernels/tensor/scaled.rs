//! How 8-bit floats under one level of scales constant along the contraction are read: the facts
//! of a scheme that says so, which [`StoredTensor`](super::StoredTensor) asks.

use super::PlainTensor;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::K;

/// What [`StoredTensor::of_quantized`](super::StoredTensor::of_quantized) declines: a scheme or
/// layout it does not read as scaled 8-bit floats.
pub const SCALES_WITHIN_CONTRACTION: Decline = Decline::Unserved {
    why: "a matrix under scales alone is 8-bit floats a byte each, under one level of scales, \
          each over the whole contraction and over one position or all of the other dimension, \
          a constant step apart",
};

/// Whether `scheme` stores a matrix over `dimensions` as 8-bit floats under one level of scales
/// constant along the contraction, but for how its values lie.
pub(crate) fn reads(scheme: &QuantScheme, dimensions: [Dimension; 2]) -> bool {
    element(scheme).is_some() && scaled_along(scheme, dimensions).is_some()
}

/// The 8-bit float `scheme` stores its values as, a byte each or four to a word along the
/// innermost dimension. `None` for any other.
pub(super) fn element(scheme: &QuantScheme) -> Option<ElemType> {
    let stored = matches!(scheme.store, QuantStore::Native | QuantStore::PackedU32(0));
    match scheme.value {
        QuantValue::E4M3 if stored => Some(ElemType::Float(FloatKind::E4M3)),
        QuantValue::E5M2 if stored => Some(ElemType::Float(FloatKind::E5M2)),
        _ => None,
    }
}

/// The dimension the scales of `scheme`'s one level vary along over `dimensions`, one position of
/// it a scale, or `Some(None)` for one scale over the matrix. `None` for a scheme of more levels
/// than one, or whose scales vary otherwise.
pub(super) fn scaled_along(
    scheme: &QuantScheme,
    dimensions: [Dimension; 2],
) -> Option<Option<Dimension>> {
    let contracted = dimensions.iter().position(|&dimension| dimension == K)?;
    let along = Operand::constant_along(&scheme.levels().next()?, contracted)?;
    (scheme.levels().count() == 1).then(|| along.map(|position| dimensions[position]))
}

/// `values`, stored as `scheme` says, as the `element` their bytes are. Packed four to a word in
/// rows, a word counts as four values along the innermost dimension (requiring contiguous
/// innermost stride); in tiles, the binding is stated in values, as every tiled binding is, so
/// the words are read as the bytes they hold.
///
/// # Errors
///
/// [`SCALES_WITHIN_CONTRACTION`] when packed words are not contiguous along the innermost
/// dimension (e.g. a transposed view of packed FP8 words).
pub(super) fn bytes_of(
    values: TensorBinding,
    scheme: &QuantScheme,
    element: ElemType,
) -> Result<PlainTensor, Decline> {
    match (scheme.store, values.tiling.is_tiled()) {
        (QuantStore::PackedU32(_), false) => {
            let unpacked = unpacked(values, scheme).ok_or(SCALES_WITHIN_CONTRACTION)?;
            Ok(PlainTensor::new(unpacked, element))
        }
        _ => Ok(PlainTensor::new(values, element)),
    }
}

/// `values`, words of `scheme`'s values along the innermost dimension, bound in values.
/// Returns `None` if `values` has rank `< 2` or is not unit-stride along its innermost axis
/// (where scaling outer strides by `num_quants` would corrupt transposed/strided packed words).
fn unpacked(mut values: TensorBinding, scheme: &QuantScheme) -> Option<TensorBinding> {
    let rank = values.shape.rank();
    if rank < 2 {
        return None;
    }
    let innermost = rank - 1;
    if values.shape[innermost] > 1 && values.strides[innermost] != 1 {
        return None;
    }
    let factor = scheme.num_quants();
    for dim in 0..innermost {
        values.strides[dim] = values.strides[dim].checked_mul(factor)?;
    }
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::UIntKind;
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::metadata::Metadata;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_test_utils::client;

    #[test]
    fn one_scale_a_row_of_8_bit_floats_is_read() {
        assert!(reads(&QuantScheme::fp8_per_row(), [M, K]));
    }

    #[test]
    fn one_scale_a_row_across_the_contraction_is_not_read() {
        assert!(!reads(&QuantScheme::fp8_per_row(), [K, M]));
    }

    #[test]
    fn blocks_along_the_contraction_are_not_read() {
        let blocks = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_store(QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)]);
        assert!(!reads(&blocks, [M, K]));
    }

    #[test]
    fn values_other_than_8_bit_floats_are_not_read() {
        let integers = QuantScheme::fp8_per_row().with_value(QuantValue::Q8S);
        assert!(!reads(&integers, [M, K]));
    }

    #[test]
    fn transposed_packed_fp8_is_declined() {
        let scheme = QuantScheme::fp8_per_row().with_store(QuantStore::PackedU32(0));
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let handle = TensorHandle::zeros(&client(), vec![4, 16], u32_elem);
        let transposed = PlainTensor::from_handle(handle)
            .viewed(Metadata::new([16, 4], [1, 16]))
            .into_binding();
        let err = bytes_of(transposed, &scheme, ElemType::Float(FloatKind::E4M3)).unwrap_err();
        assert_eq!(err, SCALES_WITHIN_CONTRACTION);
    }
}
