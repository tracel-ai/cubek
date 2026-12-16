//! Shared `#[cube]` region-execution helper invoked by every scope Launch Function.

use cubecl::prelude::*;
use cubecl::tile::{Partitioning, TileTensor};
use cubek_std::scope::Scope as ExecScope;

use crate::expand::{MicrokernelSet, TileTable, expand};
use crate::plan::KernelPlan;

/// Execute `plan` over every cube region produced by `partitioning` at execution scope
/// `exec_scope`.
#[cube]
pub fn run_composed_partitioning<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    scalars: &Sequence<f32>,
    partitioning: &Partitioning,
    #[comptime] plan: KernelPlan<E>,
    #[comptime] exec_scope: ExecScope,
) {
    for region in partitioning {
        let mut tiles = TileTable::open_region(
            inputs,
            outputs,
            scalars,
            partitioning,
            &region,
            comptime!(plan.bindings.clone()),
        );
        expand::<E, M>(
            comptime!(plan.composition.clone()),
            exec_scope,
            &region,
            &mut tiles,
        );
    }
}
