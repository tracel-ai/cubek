//! One gated product as its launches read it ([`GatedProductCall`]).

use crate::kernels::{GatedProductKey, GatedProductProblem, GatedSink};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::plan::MatmulCall;
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_matmul::kernels::{MatmulRegionOutput, MatmulTensors};
use cubek_std::layout::ColumnRoles;

/// What should hold of a gated call, and every launch of it is [`Broken`](Decline::Broken)
/// without.
pub const GATED_CALL_MISSTATED: Decline = Decline::Broken {
    condition: "a gated call's product names no destination of its own, and its output element is its half's",
    cause: None,
};

/// What should hold of `amax` when bound on a gated call.
pub const GATED_AMAX_MISSTATED: Decline = Decline::Broken {
    condition: "amax must be a 4-byte aligned f32 or u32 buffer holding at least one 32-bit word",
    cause: None,
};

/// One gated product as a launch reads it: the plain product's call, whose `destination` is
/// `None`, over a weight whose columns hold a gate and an up in pairs, and the half it writes,
/// `[rows, n / 2]` in the call's output element.
///
/// # Assumptions
///
/// - When `amax` is `Some`, it names a 4-byte aligned `f32` or `u32` buffer holding at least one
///   usable 32-bit word, initialized to the bit-pattern of a non-negative `f32` (typically `0`
///   for `0.0f32`), and disjoint from `half`.
/// - Callers that race multiple settings on the same `GatedProductCall` reset `amax` between runs
///   if they read it afterwards, because each launch atomically raises `amax[0]`.
#[derive(Clone)]
pub struct GatedProductCall {
    pub product: MatmulCall,
    pub half: TensorHandle,
    pub amax: Option<TensorHandle>,
}

impl GatedProductCall {
    /// What sink mode this call asks for.
    pub fn sink(&self) -> GatedSink {
        match self.amax.is_some() {
            true => GatedSink::SwigluAmax,
            false => GatedSink::Swiglu,
        }
    }

    /// The key a caller measures the gated product under.
    pub fn key(&self) -> GatedProductKey {
        GatedProductKey {
            product: self.product.key(),
            sink: self.sink(),
        }
    }

    /// The tensors a launch binds: the product's inputs, each cube's Region of it handed to the
    /// half ([`MatmulTensors::for_region`]).
    ///
    /// # Errors
    ///
    /// [`GATED_CALL_MISSTATED`] where the product names a destination or another output element
    /// than the half's; [`GATED_AMAX_MISSTATED`] where `amax` is invalid; as
    /// [`MatmulTensors::for_region`].
    pub fn tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        self.validate_amax()?;
        let half = self.half();
        if self.product.destination.is_some() || self.product.out != half.elem {
            return Err(GATED_CALL_MISSTATED);
        }
        MatmulTensors::for_region(
            &self.product.client,
            self.product.lhs.tensor.clone(),
            self.product.rhs.tensor.clone(),
            ColumnRoles::Pairs,
            half,
        )
    }

    /// The problem the call states, which every setting prepares against.
    ///
    /// # Errors
    ///
    /// As [`tensors`](Self::tensors).
    pub fn problem(&self) -> Result<GatedProductProblem, Decline> {
        let half = self.half();
        Ok(GatedProductProblem {
            product: self.tensors()?.problem(),
            half_alignment: ElemAlignment::from(&half.binding),
            half_start_bytes: half.start_bytes(),
            sink: self.sink(),
        })
    }
}

impl GatedProductCall {
    /// Validates `self.amax` when present: at least one 32-bit `f32` or `u32` element in a
    /// 4-byte aligned backing handle with at least 4 usable bytes.
    fn validate_amax(&self) -> Result<(), Decline> {
        let Some(amax) = self.amax.as_ref() else {
            return Ok(());
        };
        Self::validate_amax_handle(amax)
    }

    fn validate_amax_handle(amax: &TensorHandle) -> Result<(), Decline> {
        let valid_dtype = matches!(
            amax.dtype,
            ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
        );
        let elements: usize = amax.shape().iter().product();
        let word_bytes = core::mem::size_of::<u32>() as u64;
        let offset_start = amax.handle.offset_start.unwrap_or(0);
        let offset_end = amax.handle.offset_end.unwrap_or(0);
        let usable_bytes = amax
            .handle
            .size()
            .saturating_sub(offset_start)
            .saturating_sub(offset_end);
        if !valid_dtype
            || elements == 0
            || usable_bytes < word_bytes
            || !offset_start.is_multiple_of(word_bytes)
        {
            return Err(GATED_AMAX_MISSTATED);
        }
        Ok(())
    }

    fn half(&self) -> PlainTensor {
        PlainTensor::of_handle(self.half.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::zspace::{Shape, Strides};

    fn handle_with(
        bytes: usize,
        shape: Shape,
        dtype: ElemType,
        offset_start: Option<u64>,
        offset_end: Option<u64>,
    ) -> TensorHandle {
        let client = cubecl::test_device().client();
        let mut handle = client.empty(bytes);
        handle.offset_start = offset_start;
        handle.offset_end = offset_end;
        let strides = Strides::from(vec![1; shape.rank()]);
        TensorHandle::new(handle, shape, strides, dtype)
    }

    #[test]
    fn validate_amax_accepts_f32_and_u32_word() {
        let f32_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::Float(FloatKind::F32),
            None,
            None,
        );
        let u32_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::UInt(UIntKind::U32),
            None,
            None,
        );
        assert!(GatedProductCall::validate_amax_handle(&f32_word).is_ok());
        assert!(GatedProductCall::validate_amax_handle(&u32_word).is_ok());
    }

    #[test]
    fn validate_amax_rejects_non_32bit_dtype() {
        let f16_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::Float(FloatKind::F16),
            None,
            None,
        );
        let err =
            GatedProductCall::validate_amax_handle(&f16_word).expect_err("f16 should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_empty_shape() {
        let empty = handle_with(
            4,
            Shape::from([0]),
            ElemType::Float(FloatKind::F32),
            None,
            None,
        );
        let err = GatedProductCall::validate_amax_handle(&empty).expect_err("empty should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_sliced_handle_with_too_few_usable_bytes() {
        // Backing allocation is >= 8 bytes, but offset_start leaves 0 usable bytes.
        let client = cubecl::test_device().client();
        let mut handle = client.empty(8);
        let used = handle.size_in_used();
        handle.offset_start = Some(used);
        let sliced = TensorHandle::new(
            handle,
            Shape::from([1]),
            Strides::from([1]),
            ElemType::Float(FloatKind::F32),
        );
        let err = GatedProductCall::validate_amax_handle(&sliced)
            .expect_err("sliced handle with 0 usable bytes should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_misaligned_offset() {
        let misaligned = handle_with(
            8,
            Shape::from([1]),
            ElemType::Float(FloatKind::F32),
            Some(2),
            None,
        );
        let err = GatedProductCall::validate_amax_handle(&misaligned)
            .expect_err("2-byte offset should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }
}
