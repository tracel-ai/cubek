//! The operands a launch reads or writes one value a query of ([`RowOperands`]).

use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The tiles of one value a query, `[b, kv, g, q]`, where a launch binds them.
///
/// Built in the kernel rather than launched: one argument declares its buffers written or read as a
/// whole.
#[derive(CubeType)]
pub struct RowOperands {
    /// Each query's logsumexp, written.
    pub logsumexp: ComptimeOption<Tile>,
    /// The logit each query takes in once with no value, read.
    pub sinks: ComptimeOption<Tile>,
}

#[cube]
impl RowOperands {
    /// Each tile's window over `region`'s queries.
    pub fn at(&self, region: &Region) -> RowOperands {
        let logsumexp = self.logsumexp.as_ref().map(|lse| lse.at(region));
        let sinks = self.sinks.as_ref().map(|sinks| sinks.at(region));

        RowOperands { logsumexp, sinks }
    }
}
