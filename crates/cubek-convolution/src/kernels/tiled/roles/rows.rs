use serde::{Deserialize, Serialize};

/// The free dimension a convolution's instruction rows run along.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvRows {
    /// The last output dimension: a row tile holds part of one output row of one image.
    OutWidth,
    /// The output positions of one image folded into one dimension, [`P`](crate::kernels::tiled::P):
    /// a row tile spans several output rows, which fills it on small spatial maps.
    OutPositions,
}
