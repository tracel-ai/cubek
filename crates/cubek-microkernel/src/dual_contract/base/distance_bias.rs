use crate::dual_contract::{G, Q, S};
use cubecl::tile::procedural::MemoryValues;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// `table[b, kv, g, q, d]`, what the score of query `q` over the key `d` positions before it is
/// summed with, zero at a distance past the table.
///
/// The table is read by its buffer's coordinates, which no index places, so where the queries lie
/// end to end a sequence's rows start at `first_query`.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct DistanceBias {
    table: MemoryValues,
    first_query: u32,
}

#[cube]
impl DistanceBias {
    /// The bias of `owner`'s sequence and key head in `table`, over `[B, KV, G, Q, S]` with the
    /// distance along `S`.
    pub fn new(table: &Tile, owner: &Region, first_query: u32) -> DistanceBias {
        DistanceBias {
            table: table.at(owner).values(),
            first_query,
        }
    }

    /// The bias of query `query` of head `head` over the key `distance` positions before it.
    pub fn at<E: Numeric>(&self, head: u32, query: u32, distance: u32) -> E {
        let mut cell = Sequence::<u32>::new();
        cell.push(head);
        cell.push(self.first_query + query);
        cell.push(distance);
        self.table.read::<E>(comptime!(vec![G, Q, S]), &cell)
    }
}
