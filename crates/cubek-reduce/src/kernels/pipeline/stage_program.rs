//! Elementwise stage program trait for co-partitioned row pipelines: [`RowStageProgram`] and
//! [`RowStageProgramLaunch`].

use cubecl::{self as cubecl, cube, prelude::*};

/// Family of device elementwise programs run between reductions and at finalization inside a
/// co-partitioned [`RowPipeline`](super::RowPipeline).
///
/// # Assumptions
///
/// - [`prepare_stage`](Self::prepare_stage) is invoked with `stage < operations.len()` and
///   `reduced[0..stage]` holding the finalized broadcast scalar of each preceding reduction stage.
/// - [`finish_cell`](Self::finish_cell) is invoked with `reduced[0..operations.len()]` holding
///   every stage's finalized broadcast scalar.
///
/// # Guarantees
///
/// - Neither [`prepare_stage`](Self::prepare_stage) nor [`finish_cell`](Self::finish_cell) issues
///   any synchronization barrier spanning outside its caller's owner scope.
#[cube]
pub trait RowStageProgram: 'static + Send + Sync {
    /// Device launch argument type carried into the row-pipeline kernel.
    type Arg<E: Numeric>: LaunchArg + CubeType;
    /// Device-side served state constructed once per invocation.
    type Served<E: Numeric>: CubeType;

    /// Construct the served state from the kernel launch argument.
    fn serve<E: Numeric>(arg: &mut Self::Arg<E>) -> Self::Served<E>;

    /// Compute the scalar value fed into reduction `stage` from input element `x` at `(outer, col)`
    /// and the `stage` previously reduced broadcast scalars in `reduced`.
    fn prepare_stage<E: Float>(
        served: &Self::Served<E>,
        #[comptime] stage: usize,
        outer: usize,
        col: usize,
        x: E,
        reduced: &Array<E>,
    ) -> E;

    /// Compute the final output element at `(outer, col)` from input element `x` and all
    /// completed broadcast reduction scalars in `reduced`.
    fn finish_cell<E: Float>(
        served: &Self::Served<E>,
        outer: usize,
        col: usize,
        x: E,
        reduced: &Array<E>,
    ) -> E;
}

/// Host-side launch companion to [`RowStageProgram`].
pub trait RowStageProgramLaunch: RowStageProgram {
    /// Host operand prepared ahead of kernel launch.
    type Operand;

    /// Convert `operand` into the runtime argument passed to the kernel.
    fn into_arg<E: Numeric>(operand: Self::Operand) -> <Self::Arg<E> as LaunchArg>::RuntimeArg;
}
