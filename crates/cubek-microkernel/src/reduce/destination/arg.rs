//! Device launch argument for [`ReduceDestination`](super::ReduceDestination):
//! [`ReduceDestinationArg`].

use crate::reduce::ReduceOperation;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, TileSpec};
use cubecl::{self as cubecl, prelude::*};

/// Launch argument carrying the reduced output buffer, upstream output geometry, and reduction
/// configuration for [`ReduceDestination`](super::ReduceDestination).
#[derive(CubeType, CubeLaunch)]
pub struct ReduceDestinationArg<E: Numeric> {
    pub out: OwnedTensor<E>,
    pub out_strides: Sequence<u32>,
    pub template_shape: Sequence<u32>,
    pub template_strides: Sequence<u32>,
    #[cube(comptime)]
    pub axis_count: usize,
    #[cube(comptime)]
    pub template_spec: TileSpec,
    #[cube(comptime)]
    pub reduce_dim: Dimension,
    #[cube(comptime)]
    pub owner_scope: ComputeScope,
    #[cube(comptime)]
    pub operation: ReduceOperation,
}
