use super::settings::PlaneWindowConvSettings;
use crate::kernels::tiled::{ConvPartitioning, ConvProblem};
use core::fmt::{Debug, Display};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;
use std::borrow::Cow;

/// Which rows the boxes of the output of a plane window launch cover, and what the launch decides
/// about them: the problem and settings it takes, what it declines, how the planes are laid over
/// the rows and what else the operands' widths must meet.
///
/// # Assumptions
///
/// [`conv`](Self::conv) is the convolution the launch's kernel contracts, and
/// [`box_problem`](Self::box_problem) is called with the rows one cube's box holds under the
/// settings later passed to [`partitioning`](Self::partitioning).
///
/// # Guarantees
///
/// Each function returns the same value for the same arguments. [`check`](Self::check) declines,
/// before any block is sized, every problem whose statement the launch cannot compute at any
/// setting; a decline that depends on a setting's box comes from
/// [`box_problem`](Self::box_problem). [`partitioning`](Self::partitioning) covers every output
/// cell of the box problem with whole blocks of the microkernel.
pub trait WindowRows: Debug + Clone + PartialEq {
    /// The problem the launch takes.
    type Problem: Debug + Clone + EstimatedProblem;
    /// The knobs a measurement settles.
    type Settings: Debug + Clone + Copy + Display;
    /// The compile-time decisions of the kernel beyond the microkernel and the placement.
    type Rows: Debug + Clone + PartialEq;

    /// The settings worth measuring on `hw`, the one a caller gets by default first.
    fn settings(hw: &Hardware) -> Vec<Self::Settings>;

    /// The register block and plane layout `settings` state, as the shared steps read them.
    fn window_settings(settings: &Self::Settings) -> PlaneWindowConvSettings;

    /// The convolution the register block, the estimate and the work item are counted from.
    fn conv(problem: &Self::Problem) -> &ConvProblem;

    /// Why no setting serves `problem` on `hw`, before any block is sized.
    ///
    /// # Errors
    ///
    /// The decline of a problem this launch cannot compute.
    fn check(hw: &Hardware, problem: &Self::Problem) -> Result<(), Decline>;

    /// The problem the boxes are laid over, where a cube's box holds `box_row_count` output rows.
    ///
    /// # Errors
    ///
    /// The decline of a problem whose boxes cannot be laid over its rows.
    fn box_problem(
        problem: &Self::Problem,
        box_row_count: usize,
    ) -> Result<Cow<'_, ConvProblem>, Decline>;

    /// How the planes are laid over `problem`, `blocks_per_plane` blocks along the columns to a
    /// plane.
    fn partitioning(
        hw: &Hardware,
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks_per_plane: usize,
        settings: &PlaneWindowConvSettings,
    ) -> ConvPartitioning;

    /// What the rows require of the operands' widths past what every window launch requires.
    fn vectorize_rows(problem: &Self::Problem, vectorization: &mut Vectorization<MatmulOperand>);

    /// The compile-time decisions of the kernel for `problem`.
    fn rows(problem: &Self::Problem) -> Self::Rows;
}
