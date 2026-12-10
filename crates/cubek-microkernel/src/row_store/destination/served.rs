//! Served state of [`EncodedRowDestination`](super::EncodedRowDestination):
//! [`ServedEncodedRowDestination`].

use super::opened::OpenedEncodedRowDestination;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Served state holding the floating-point template [`Tile`] and packed output [`Tile`] for
/// [`EncodedRowDestination`](super::EncodedRowDestination).
#[derive(CubeType)]
pub struct ServedEncodedRowDestination {
    pub(super) template: Tile,
    pub(super) out: Tile,
}

#[cube]
impl ServedEncodedRowDestination {
    pub(super) fn new(template: Tile, out: Tile) -> Self {
        ServedEncodedRowDestination { template, out }
    }
}

#[cube]
impl ServedDestination for ServedEncodedRowDestination {
    type Opened = OpenedEncodedRowDestination;

    fn tile(&self) -> Tile {
        self.template.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> Self::Opened {
        OpenedEncodedRowDestination::new(self.template.clone(), self.out.clone())
    }

    fn writes_directly(&self) -> comptime_type!(bool) {
        comptime!(false)
    }

    fn finish(&self) {}
}
