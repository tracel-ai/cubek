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
/// When `amax` is `Some`, it names a 4-byte aligned `f32` or `u32` buffer holding at least one
/// 32-bit word (initialized to `0`, the bit-pattern of `0.0f32`) that each cube atomically raises
/// to the bit-pattern of the largest finite magnitude written to `half`. Callers that race
/// multiple settings on the same `GatedProductCall` should note that `amax` accumulates the
/// maximum across launches unless zeroed between runs.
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

    /// Validates `self.amax` when present: at least one 32-bit `f32` or `u32` element in a
    /// 4-byte aligned backing handle of at least 4 bytes.
    pub(crate) fn validate_amax(&self) -> Result<(), Decline> {
        let Some(amax) = self.amax.as_ref() else {
            return Ok(());
        };
        let valid_dtype = matches!(
            amax.dtype,
            ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
        );
        let elements: usize = amax.shape().iter().product();
        let word_bytes = core::mem::size_of::<u32>() as u64;
        if !valid_dtype
            || elements == 0
            || amax.handle.size() < word_bytes
            || amax.handle.offset_start.unwrap_or(0) % word_bytes != 0
        {
            return Err(GATED_AMAX_MISSTATED);
        }
        Ok(())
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

    fn half(&self) -> PlainTensor {
        PlainTensor::of_handle(self.half.clone())
    }
}
