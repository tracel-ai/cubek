//! One gated product as its launches read it ([`GatedProductCall`]).

use crate::kernels::{GatedProductKey, GatedProductProblem, GatedSink};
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

/// One gated product as a launch reads it: the plain product's call, whose `destination` is
/// `None`, over a weight whose columns hold a gate and an up in pairs, and the half it writes,
/// `[rows, n / 2]` in the call's output element.
///
/// When `amax` is `Some`, it names a 1-word `u32` buffer (initialized to `0`, the bit-pattern of
/// `0.0f32`) that each cube atomically raises to the bit-pattern of the largest magnitude written
/// to `half`.
#[derive(Clone)]
pub struct GatedProductCall {
    pub product: MatmulCall,
    pub half: TensorHandle,
    pub amax: Option<TensorHandle>,
}

impl GatedProductCall {
    /// The key a caller measures the gated product under.
    pub fn key(&self) -> GatedProductKey {
        GatedProductKey {
            product: self.product.key(),
            sink: match self.amax.is_some() {
                true => GatedSink::SwigluAmax,
                false => GatedSink::Swiglu,
            },
        }
    }

    /// The tensors a launch binds: the product's inputs, each cube's Region of it handed to the
    /// half ([`MatmulTensors::for_region`]).
    ///
    /// # Errors
    ///
    /// [`GATED_CALL_MISSTATED`] where the product names a destination or another output element
    /// than the half's; as [`MatmulTensors::for_region`].
    pub fn tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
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
        })
    }

    fn half(&self) -> PlainTensor {
        PlainTensor::of_handle(self.half.clone())
    }
}
