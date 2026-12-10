//! Opened state of [`EncodedRowDestination`](super::EncodedRowDestination):
//! [`OpenedEncodedRowDestination`].

use cubecl::tile::launch::{OpenedDestination, OpenedDestinationExpand};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Opened state staging each finished cube tile in shared memory and cooperatively quantizing it
/// into the packed output tile via [`Tile::quantize_from`].
#[derive(CubeType)]
pub struct OpenedEncodedRowDestination {
    pub(super) template: Tile,
    pub(super) out: Tile,
}

#[cube]
impl OpenedEncodedRowDestination {
    pub(super) fn new(template: Tile, out: Tile) -> Self {
        OpenedEncodedRowDestination { template, out }
    }
}

#[cube]
impl OpenedDestination for OpenedEncodedRowDestination {
    fn consume(&mut self, at: &Region, sum: &Tile) {
        let smem = self.template.at(at).smem_box();
        sum.drained_into(&smem);
        sync_cube();
        self.out.at(at).quantize_from(&smem);
        sync_cube();
    }

    fn close(&mut self) {}
}
