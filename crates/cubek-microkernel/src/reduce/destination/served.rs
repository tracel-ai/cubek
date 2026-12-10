//! Served state of [`ReduceDestination`](super::ReduceDestination): [`ServedReduceDestination`].

use core::marker::PhantomData;

use super::opened::OpenedReduceDestination;
use crate::reduce::{ReduceCarrierFamily, ReduceOperation};
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Region, Tile, TileSpec};
use cubecl::{self as cubecl, cube, prelude::*};

/// Served state holding the unreduced template [`Tile`] and the reduced output tensor for
/// [`ReduceDestination`](super::ReduceDestination).
#[derive(CubeType)]
pub struct ServedReduceDestination<F: ReduceCarrierFamily, E: Numeric> {
    pub(super) template: Tile,
    pub(super) out: OwnedTensor<E>,
    pub(super) out_strides: Sequence<u32>,
    pub(super) template_shape: Sequence<u32>,
    #[cube(comptime)]
    pub(super) template_spec: TileSpec,
    #[cube(comptime)]
    pub(super) reduce_dim: Dimension,
    #[cube(comptime)]
    pub(super) owner_scope: ComputeScope,
    #[cube(comptime)]
    pub(super) operation: ReduceOperation,
    #[cube(comptime)]
    pub(super) _family: PhantomData<F>,
}

#[cube]
impl<F: ReduceCarrierFamily, E: Numeric> ServedReduceDestination<F, E> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        template: Tile,
        out: OwnedTensor<E>,
        out_strides: Sequence<u32>,
        template_shape: Sequence<u32>,
        #[comptime] template_spec: TileSpec,
        #[comptime] reduce_dim: Dimension,
        #[comptime] owner_scope: ComputeScope,
        #[comptime] operation: ReduceOperation,
    ) -> Self {
        ServedReduceDestination::<F, E> {
            template,
            out,
            out_strides,
            template_shape,
            template_spec,
            reduce_dim,
            owner_scope,
            operation,
            _family: comptime!(PhantomData),
        }
    }
}

#[cube]
impl<F: ReduceCarrierFamily, E: Numeric> ServedDestination for ServedReduceDestination<F, E> {
    type Opened = OpenedReduceDestination<F, E>;

    fn tile(&self) -> Tile {
        self.template.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> Self::Opened {
        OpenedReduceDestination::<F, E>::new(
            self.template.clone(),
            self.out.clone(),
            self.out_strides.clone(),
            self.template_shape.clone(),
            comptime!(self.template_spec.clone()),
            comptime!(self.reduce_dim),
            comptime!(self.owner_scope),
            comptime!(self.operation),
        )
    }

    fn writes_directly(&self) -> comptime_type!(bool) {
        comptime!(false)
    }

    fn finish(&self) {}
}
