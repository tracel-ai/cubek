use crate::kernels::tiled::ConvEpilogueTensors;
use cubecl::client::Client;
use cubecl::prelude::TensorBinding;

/// The buffers of one convolution and their client, by the role each plays in the contraction.
#[derive(Clone)]
pub struct ConvOperands {
    pub client: Client,
    pub input: TensorBinding,
    pub rhs: TensorBinding,
    pub out: TensorBinding,
    pub bias: Option<TensorBinding>,
    pub epilogue: Option<ConvEpilogueTensors>,
}

impl ConvOperands {
    /// Whether the output holds no element, so a launch has nothing to compute.
    pub fn writes_nothing(&self) -> bool {
        self.out.shape.iter().any(|&extent| extent == 0)
    }
}
