use crate::kernels::tiled::{P, WINDOW};
use cubecl::tile::Dimension;
use serde::{Deserialize, Serialize};

/// Which dimensions of a convolution run flattened into one: the batch and output positions, or a
/// forward's window. Only one of them flattens at a time, as a gathered axis reads one digit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvFlatten {
    /// One by one: a forward's row tile holds part of one output row of one image, and a weight
    /// backward walks its contraction a row at a time.
    Unflattened,
    /// Flattened into one dimension, [`P`](crate::kernels::tiled::P): a forward's row tile spans
    /// output rows and images, which fills it on small maps, and a weight backward's contraction
    /// runs in whole steps.
    Flattened,
    /// A forward's window flattened into one contracted dimension,
    /// [`WINDOW`](crate::kernels::tiled::WINDOW): the kernel taps and the input channels, so a
    /// step is filled with cells of the window where the channels alone are too few to fill it.
    Window,
}

impl ConvFlatten {
    /// The dimension the flattened ones run as, if any.
    pub const fn merged_into(self) -> Option<Dimension> {
        match self {
            Self::Unflattened => None,
            Self::Flattened => Some(P),
            Self::Window => Some(WINDOW),
        }
    }
}
