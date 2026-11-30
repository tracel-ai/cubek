use serde::{Deserialize, Serialize};

/// Whether a convolution's instruction rows run along one output row or along every output
/// position of an image flattened into one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvFlatten {
    /// Along the last output dimension: a row tile holds part of one output row of one image.
    Unflattened,
    /// Along the output positions of one image flattened into one dimension, [`P`](crate::kernels::tiled::P):
    /// a row tile spans several output rows, which fills it on small spatial maps.
    Flattened,
}
