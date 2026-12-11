use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use crate::kernels::{MatmulTuneKey, Product};
use cubecl::CubeTuneId;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::metadata::Metadata;
use cubek_std::Hardware;
use cubek_std::plan::BoxedPlan;
use cubek_std::tune_key::LineAlignment;
use std::sync::Arc;

/// A plan of the matmul family: what a product's launch tries, on one [`MatmulCall`].
pub type MatmulPlan = BoxedPlan<MatmulCall, TensorHandle>;

/// One product a plan runs: its two inputs, each as it is stored, the element it is written in,
/// and the device it runs on as the plan prepares for it.
#[derive(Clone)]
pub struct MatmulCall {
    pub hw: Hardware,
    pub client: Client,
    /// The device's identity, which an autotune keys its measurements by.
    pub tune_id: CubeTuneId,
    pub lhs: MatmulCallInput,
    pub rhs: MatmulCallInput,
    /// The element the product is written in.
    pub out: ElemType,
    /// The buffer the product is written into, where the caller allocated it at the product's
    /// shape; a launch allocates one otherwise.
    pub destination: Option<TensorHandle>,
}

impl MatmulCall {
    /// The key a caller measures the product under: its extents, the element it is written in,
    /// each input as it lies with its buffer start offset, and the destination's alignment where
    /// the caller supplied one.
    pub fn key(&self) -> MatmulTuneKey {
        let out_alignment = self.destination.as_ref().map(|destination| {
            let plain = PlainTensor::from_handle(destination.clone());
            LineAlignment::of(
                plain.elem_alignment(),
                ElemAlignment::at_start(plain.start_bytes(), plain.elem().size()),
            )
        });
        MatmulTuneKey::of(
            self.out,
            (
                &self.lhs.meta,
                self.lhs.tensor.kind(),
                self.lhs.tensor.values().elem(),
                self.lhs.tensor.values().start_bytes(),
            ),
            (
                &self.rhs.meta,
                self.rhs.tensor.kind(),
                self.rhs.tensor.values().elem(),
                self.rhs.tensor.values().start_bytes(),
            ),
            out_alignment,
        )
    }

    /// This call writing into its destination, allocated here at the product's shape where the
    /// caller gave none: a float product in its inputs' element, a packed one in the call's. What an
    /// autotune measures on, so every candidate and the winner write the one buffer the call
    /// returns.
    pub fn with_destination(mut self) -> Self {
        if self.destination.is_some() {
            return self;
        }
        let float = [&self.lhs.tensor, &self.rhs.tensor]
            .iter()
            .all(|input| input.read() == StoredRead::Float);
        let elem = match float {
            true => self.lhs.tensor.values().elem(),
            false => self.out,
        };
        let (handle, _) = PlainTensor::empty(&self.client, self.product_shape().into(), elem);
        self.destination = Some(handle);
        self
    }
}

impl MatmulCall {
    /// The kind of product its inputs make: what a candidate listed for the other kind declines.
    pub(crate) fn product(&self) -> Product {
        Product::of([self.lhs.tensor.kind(), self.rhs.tensor.kind()])
    }

    /// The product's shape: the inputs' broadcast batch dimensions, then the lhs's rows and the
    /// rhs's columns, read off their logical shapes.
    fn product_shape(&self) -> Vec<usize> {
        let (lhs, rhs) = (logical_shape(&self.lhs), logical_shape(&self.rhs));
        let rank = lhs.rank();
        (0..rank - 2)
            .map(|dim| lhs[dim].max(rhs[dim]))
            .chain([lhs[rank - 2], rhs[rank - 1]])
            .collect()
    }
}

/// Logical shape of `input` read from its metadata.
fn logical_shape(input: &MatmulCallInput) -> cubecl::zspace::Shape {
    input
        .meta
        .logical_shape()
        .expect("a tensor's tiling describes its own rank")
}

/// One input of a [`MatmulCall`]: the tensor as it is stored, how it lies as its caller states it,
/// and, where it is packed, how the caller's framework dequantizes it.
///
/// The framework's dequantize reads every scheme, and the kernels here do not: a plan reaches for
/// it where no kernel reads the scheme, and where the decode declines an input. It is the caller's
/// own tensor that the framework reads, so the caller binds it here and the plan never sees it.
#[derive(Clone)]
pub struct MatmulCallInput {
    pub tensor: StoredTensor,
    /// Its logical shape and strides, which a tuning key reads.
    pub meta: Metadata,
    pub framework_dequantize: Option<FrameworkDequantize>,
}

/// The framework's dequantize of one packed input, into the element the product is written in.
pub type FrameworkDequantize = Arc<dyn Fn() -> Result<PlainTensor, Decline> + Send + Sync>;

impl MatmulCallInput {
    /// A float input, which no dequantize is asked about.
    pub fn plain(tensor: PlainTensor) -> Self {
        Self {
            meta: tensor.meta(),
            tensor: StoredTensor::plain(tensor),
            framework_dequantize: None,
        }
    }
}
