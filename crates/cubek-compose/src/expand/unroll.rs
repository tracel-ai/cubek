//! Compile-time [`expand`] unroller walking a [`MicrokernelComposition`] into flat Cube IR.

use cubecl::prelude::*;
use cubecl::tile::Region;
use cubek_std::scope::Scope as ExecScope;

use crate::expand::{MicrokernelSet, TileTable};
use crate::plan::MicrokernelComposition;

/// Expand `composition` at compile time over `region`, handing each leaf call to `M::call`.
///
/// Zero runtime dispatch: every `Walk`, `Sequence`, and `Call` unrolls at CubeCL expansion time.
/// Between sequential children sharing local tiles, inserts the appropriate scope barrier.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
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
        MicrokernelComposition::Walk { dim: _, body } => {
            for sub in region {
                expand::<E, M>(comptime!((*body).clone()), exec_scope, &sub, tiles);
            }
        }
        MicrokernelComposition::Sequence {
            children,
            edge_residencies: _,
        } => {
            let count = comptime!(children.len());
            #[unroll]
            for i in 0..count {
                expand::<E, M>(comptime!(children[i].clone()), exec_scope, region, tiles);
                if comptime!(i + 1 < count) {
                    match comptime!(exec_scope) {
                        ExecScope::Unit | ExecScope::UnitGroup(_) => {}
                        ExecScope::Plane | ExecScope::PlaneGroup(_) => sync_plane(),
                        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                            sync_cube()
                        }
                    }
                }
            }
        }
        MicrokernelComposition::Call(call) => {
            M::call(call, region, tiles);
        }
    }
}
