//! Extensible [`MicrokernelSet`] Facade Trait dispatching [`MicrokernelCall`]s at compile time.

use cubecl::prelude::*;
use cubecl::tile::Region;

use crate::expand::TileTable;
use crate::plan::MicrokernelCall;

/// Compile-time microkernel dispatcher parameterized by domain extension type `E`.
///
/// # Assumptions
///
/// Every [`ValueId`](crate::problem::ValueId) referenced by `call` is present in `tiles` with a
/// compatible `Space` and element type.
///
/// # Guarantees
///
/// Expands `call` into device IR with zero runtime dispatch over `call`'s variant.
#[cube]
pub trait MicrokernelSet<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
>: Send + Sync + 'static
{
    /// Expand one single-task [`MicrokernelCall`] on its tiles in `tiles`.
    fn call(#[comptime] call: MicrokernelCall<E>, region: &Region, tiles: &mut TileTable);
}
