//! Compile-time [`expand`] unroller walking a [`MicrokernelComposition`] into flat Cube IR.

use cubecl::prelude::*;
use cubecl::tile::Region;
use cubek_std::scope::Scope as ExecScope;

use crate::expand::{MicrokernelSet, TileTable};
use crate::plan::MicrokernelComposition;

#[cube]
fn sync_for_scope(#[comptime] exec_scope: ExecScope) {
    match comptime!(exec_scope) {
        ExecScope::Unit | ExecScope::UnitGroup(_) => {}
        ExecScope::Plane | ExecScope::PlaneGroup(_) => sync_plane(),
        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => sync_cube(),
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn expand_sequence<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    #[comptime] children: Vec<MicrokernelComposition<E>>,
    #[comptime] exec_scope: ExecScope,
    region: &Region,
    tiles: &mut TileTable,
) {
    let count = comptime!(children.len());
    #[unroll]
    for i in 0..count {
        expand::<E, M>(comptime!(children[i].clone()), exec_scope, region, tiles);
        if comptime!(i + 1 < count) {
            sync_for_scope(exec_scope);
        }
    }
}

/// Expand `composition` at compile time over `region`, handing each leaf call to `M::call`.
///
/// # Assumptions
///
/// Every `ValueId` referenced by `composition` is bound in `tiles`.
///
/// # Guarantees
///
/// Compiles every node with zero GPU runtime dispatch and inserts scope barriers between
/// sequential children.
#[cube]
pub fn expand<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    #[comptime] composition: MicrokernelComposition<E>,
    #[comptime] exec_scope: ExecScope,
    region: &Region,
    tiles: &mut TileTable,
) {
    match comptime!(composition) {
        MicrokernelComposition::Sequence(children) => {
            expand_sequence::<E, M>(children, exec_scope, region, tiles);
        }
        MicrokernelComposition::Call(call) => {
            M::call(call, region, tiles);
        }
    }
}
