use serde::{Deserialize, Serialize};

/// Whether a convolution walks its batch and output positions one by one, or flattened into one
/// dimension: a forward's rows or a weight backward's contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvFlatten {
    /// One by one: a forward's row tile holds part of one output row of one image, and a weight
    /// backward walks its contraction a row at a time.
    Unflattened,
    /// Flattened into one dimension, [`P`](crate::kernels::tiled::P): a forward's row tile spans
    /// output rows and images, which fills it on small maps, and a weight backward's contraction
    /// runs in whole steps.
    Flattened,
}
