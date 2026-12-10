use crate::attention::{B, G, KV, Q, S};
use cubecl::tile::procedural::MemoryValues;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// What a score is summed with by how far its key lies before its query: `table[.., q, d]` for the
/// key `d` positions before query `q`.
///
/// # Assumptions
///
/// - The table is bound over `[B, KV, G, Q, S]` with the distance along `S`.
/// - Its query rows start at `first_query` for the sequence the bias is cut to, and the queries
///   read lie within the rows it holds.
///
/// # Guarantees
///
/// A distance at or past the table's extent along `S` reads as zero.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct DistanceBias {
    pub table: MemoryValues,
    pub sequence: u32,
    pub key_head: u32,
    /// Where the sequence's queries start along the table's queries: their run's start where every
    /// sequence's queries lie end to end, zero otherwise.
    pub first_query: u32,
}

#[cube]
impl DistanceBias {
    /// The bias `table` holds for the queries of `owner`'s sequence and key head.
    pub fn new(table: &Tile, owner: &Region, first_query: u32) -> DistanceBias {
        DistanceBias {
            table: table.values(),
            sequence: u32::cast_from(owner.origin(B)),
            key_head: u32::cast_from(owner.origin(KV)),
            first_query,
        }
    }

    /// The bias of query `query` of head `head` over the key `distance` positions before it.
    pub fn at<E: Numeric>(&self, head: u32, query: u32, distance: u32) -> E {
        let mut cell = Sequence::<u32>::new();
        cell.push(self.sequence);
        cell.push(self.key_head);
        cell.push(head);
        cell.push(self.first_query + query);
        cell.push(distance);
        self.table.read::<E>(comptime!(vec![B, KV, G, Q, S]), &cell)
    }
}
