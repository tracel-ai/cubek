//! Zero-payload [`Destination`] ([`VoidDestination`]) for composition launches that deliver all
//! outputs through [`RawOutputs`](crate::launch::raw_outputs::RawOutputs) instead of a tiled
//! destination buffer.

use cubecl::tile::launch::{
    Destination, DestinationLaunch, OpenedDestination, OpenedDestinationExpand, ServedDestination,
    ServedDestinationExpand,
};
use cubecl::tile::{Partitioning, Region, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// Destination carrying no output buffer; `serve` and `finish` are compile-time no-ops.
pub struct VoidDestination;

/// Served state of [`VoidDestination`].
#[derive(CubeType, Clone, Copy)]
pub struct VoidServedDestination {}

#[cube]
impl Destination for VoidDestination {
    type Arg<E: Numeric> = ComptimeOption<u32>;
    type Served<E: Numeric> = VoidServedDestination;

    fn serve<E: Numeric, V: Size>(
        _arg: &mut Self::Arg<E>,
        _partitioning: &Partitioning,
    ) -> VoidServedDestination {
        VoidServedDestination {}
    }
}

impl DestinationLaunch for VoidDestination {
    type Operand = ();

    fn arg<E: Numeric>(_operand: ()) -> ComptimeOptionArgs<u32> {
        ComptimeOptionArgs::None
    }
}

#[cube]
impl ServedDestination for VoidServedDestination {
    type Opened = VoidServedDestination;

    fn tile(&self) -> Tile {
        intrinsic!(|_| panic!("VoidDestination serves no Tile; launch through RawOutputs instead"))
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> VoidServedDestination {
        VoidServedDestination {}
    }

    fn finish(&self) {}
}

#[cube]
impl OpenedDestination for VoidServedDestination {
    fn consume(&mut self, _at: &Region, _sum: &Tile) {}

    fn close(&mut self) {}
}
