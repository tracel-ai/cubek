//! Device launch argument for [`EncodedRowDestination`](super::EncodedRowDestination):
//! [`EncodedRowDestinationArg`].

use cubecl::tile::{TileSpec, TileTensor};
use cubecl::{self as cubecl, prelude::*};

/// Launch argument carrying the packed output [`TileTensor`] and unreduced template geometry for
/// [`EncodedRowDestination`](super::EncodedRowDestination).
#[derive(CubeType, CubeLaunch)]
pub struct EncodedRowDestinationArg {
    pub out: TileTensor<'static>,
    pub template_shape: Sequence<u32>,
    pub template_strides: Sequence<u32>,
    #[cube(comptime)]
    pub axis_count: usize,
    #[cube(comptime)]
    pub template_spec: TileSpec,
}
