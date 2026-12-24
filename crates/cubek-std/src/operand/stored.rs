//! Validated runtime operand bundle ([`StoredOperand`]) pairing stored values, quantization
//! scheme, scale tensors, and optional codebook and residual buffers.

use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::launch::Decline;

use crate::tensor::PlainTensor;

const SCALE_COUNT_MISMATCH: &str =
    "stored operand scale tensor count does not match quantization scheme level count";
const MISSING_CODEBOOK: &str = "index-quantized stored operand requires a codebook tensor";
const UNEXPECTED_CODEBOOK: &str = "non-index stored operand must not carry a codebook tensor";
const RESIDUAL_WITHOUT_CODEBOOK: &str = "stored operand QJL residual requires a codebook tensor";

/// Runtime operand validated against its [`QuantScheme`].
///
/// # Guarantees
///
/// - The number of scale tensors returned by [`scales`](Self::scales) equals the number of scale
///   levels declared by [`scheme`](Self::scheme).
/// - A codebook tensor is present if and only if the scheme's value format is index-quantized.
/// - A QJL residual tensor is present only when a codebook tensor is also present.
#[derive(Debug, Clone)]
pub struct StoredOperand {
    values: PlainTensor,
    scheme: QuantScheme,
    /// Scale tensors ordered from innermost to outermost quantization level. Position Usage.
    scales: Vec<PlainTensor>,
    codebook: Option<PlainTensor>,
    qjl_residual: Option<PlainTensor>,
}

impl StoredOperand {
    /// Builds a validated stored operand from its runtime tensors and quantization scheme.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::FormatUnserved`] when `scales.len()` does not match `scheme`'s level count,
    /// when codebook presence disagrees with `scheme.value.is_index()`, or when `qjl_residual` is
    /// provided without `codebook`.
    pub fn try_new(
        values: PlainTensor,
        scheme: QuantScheme,
        scales: Vec<PlainTensor>,
        codebook: Option<PlainTensor>,
        qjl_residual: Option<PlainTensor>,
    ) -> Result<Self, Decline> {
        validate_stored_operand(
            &scheme,
            scales.len(),
            codebook.is_some(),
            qjl_residual.is_some(),
        )?;
        Ok(Self {
            values,
            scheme,
            scales,
            codebook,
            qjl_residual,
        })
    }

    /// Borrows the primary values tensor.
    pub fn values(&self) -> &PlainTensor {
        &self.values
    }

    /// Returns the quantization scheme describing this operand.
    pub fn scheme(&self) -> QuantScheme {
        self.scheme
    }

    /// Borrows the companion scale tensors in scheme level order.
    pub fn scales(&self) -> &[PlainTensor] {
        &self.scales
    }

    /// Borrows the lookup codebook tensor, when present.
    pub fn codebook(&self) -> Option<&PlainTensor> {
        self.codebook.as_ref()
    }

    /// Borrows the QJL residual tensor, when present.
    pub fn qjl_residual(&self) -> Option<&PlainTensor> {
        self.qjl_residual.as_ref()
    }
}

fn validate_stored_operand(
    scheme: &QuantScheme,
    scale_count: usize,
    has_codebook: bool,
    has_qjl_residual: bool,
) -> Result<(), Decline> {
    if scale_count != scheme.levels().count() {
        return Err(Decline::FormatUnserved {
            why: SCALE_COUNT_MISMATCH,
        });
    }
    if scheme.value.is_index() && !has_codebook {
        return Err(Decline::FormatUnserved {
            why: MISSING_CODEBOOK,
        });
    }
    if !scheme.value.is_index() && has_codebook {
        return Err(Decline::FormatUnserved {
            why: UNEXPECTED_CODEBOOK,
        });
    }
    if has_qjl_residual && !has_codebook {
        return Err(Decline::FormatUnserved {
            why: RESIDUAL_WITHOUT_CODEBOOK,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::tile_order::nvfp4_scheme;
    use cubecl::quant::scheme::{QuantStore, QuantValue};

    #[test]
    fn accepts_matching_unquantized_and_two_level_schemes() {
        let f32_scheme = QuantScheme::new(QuantValue::F32, QuantStore::Native);
        assert_eq!(
            validate_stored_operand(&f32_scheme, 0, false, false),
            Ok(())
        );
        assert_eq!(
            validate_stored_operand(&nvfp4_scheme(), 2, false, false),
            Ok(())
        );
    }

    #[test]
    fn rejects_mismatched_scale_count() {
        let result = validate_stored_operand(&nvfp4_scheme(), 1, false, false);
        assert_eq!(
            result,
            Err(Decline::FormatUnserved {
                why: SCALE_COUNT_MISMATCH,
            })
        );
    }

    #[test]
    fn rejects_missing_or_unexpected_codebook() {
        let index_scheme = QuantScheme::new(QuantValue::Index4, QuantStore::PackedU32(0));
        assert_eq!(
            validate_stored_operand(&index_scheme, 0, false, false),
            Err(Decline::FormatUnserved {
                why: MISSING_CODEBOOK,
            })
        );
        assert_eq!(
            validate_stored_operand(&index_scheme, 0, true, false),
            Ok(())
        );
        assert_eq!(
            validate_stored_operand(&index_scheme, 0, true, true),
            Ok(())
        );

        let f32_scheme = QuantScheme::new(QuantValue::F32, QuantStore::Native);
        assert_eq!(
            validate_stored_operand(&f32_scheme, 0, true, false),
            Err(Decline::FormatUnserved {
                why: UNEXPECTED_CODEBOOK,
            })
        );
    }

    #[test]
    fn rejects_residual_without_codebook() {
        let f32_scheme = QuantScheme::new(QuantValue::F32, QuantStore::Native);
        assert_eq!(
            validate_stored_operand(&f32_scheme, 0, false, true),
            Err(Decline::FormatUnserved {
                why: RESIDUAL_WITHOUT_CODEBOOK,
            })
        );
    }
}
