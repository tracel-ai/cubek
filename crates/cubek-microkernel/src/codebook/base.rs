use crate::codebook::LineDeal;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Dimension, Region};
use cubecl::{self as cubecl, cube, prelude::*};

/// Where one unit stands in a step walk: its team and lane within the team, the count of active
/// steps along `step_dim`, and how the plane's teams share each step's positions.
#[derive(CubeType, Clone)]
pub struct StepWalk {
    /// Index of this unit's team within the plane.
    pub team: usize,
    /// Index of this unit within its team.
    pub lane: usize,
    /// Active step count along [`step_dim`](Self::step_dim); steps past this bound read zero when
    /// checked.
    pub active_step_count: u32,
    /// Number of teams sharing the plane.
    #[cube(comptime)]
    pub team_count: usize,
    /// Number of steps each team holds in flight simultaneously.
    #[cube(comptime)]
    pub steps_in_flight_count: usize,
    /// Number of units collaborating on one step.
    #[cube(comptime)]
    pub units_per_step_count: usize,
    /// Dimension indexed by each step along the walk.
    #[cube(comptime)]
    pub step_dim: Dimension,
}

/// The rows a unit meets its lines of the steps in flight with: `row_count` rows, each of
/// `steps_in_flight_count` steps meeting each in `lines_per_unit` lines.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct HeldRows {
    pub row_count: usize,
    pub steps_in_flight_count: usize,
    pub lines_per_unit: usize,
}

/// Strategy for reading one step's vector lines from a dense tile or codebook-packed buffer,
/// issuing every load before any is consumed, and holding them its storage's way until the unit
/// dots them with its queries ([`CodebookStepReader::partial_dots`]) or adds them to its outputs
/// ([`CodebookStepReader::add_weighted`]).
///
/// # Assumptions
///
/// - In `read_step`, `walk.team < walk.team_count` and
///   `walk.lane < walk.units_per_step_count`.
/// - When `!checked`, every step `step.origin(walk.step_dim) + c * walk.team_count + walk.team`
///   for `c in 0..walk.steps_in_flight_count` satisfies `< walk.active_step_count` and lies in
///   bounds of the underlying storage.
///
/// # Guarantees
///
/// - `read_step` reads no line `>= line_count` and, when `checked`, none of a step
///   `>= walk.active_step_count`: such a step scores zero and adds nothing.
#[cube]
pub trait CodebookStepReader<N: Size>: CubeType + Sized {
    /// What a unit's registers hold of a step between its loads and their use.
    type Held: CubeType;

    /// How the lines of a row are dealt to a team's units, of this operand and of the rows it
    /// meets.
    fn deal(&self) -> comptime_type!(LineDeal);

    /// Reads this unit's lines for each step its team owns in `step`.
    fn read_step(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] line_count: usize,
        #[comptime] checked: bool,
    ) -> Self::Held;

    /// How many of a plane's `row_count` rows one call of
    /// [`partial_dots`](CodebookStepReader::partial_dots) meets, a divisor of them: every row where
    /// using a line costs a decode, one where it costs nothing and the scores of the rows after
    /// would only wait in registers.
    fn rows_met_together(&self, #[comptime] row_count: usize) -> comptime_type!(usize);

    /// This unit's part of each step's dot with each of the `shape.row_count` rows of `queries`
    /// from `first_row` on, which holds each row's lines together as
    /// [`deal`](CodebookStepReader::deal) deals them: `steps_in_flight_count` dots a row, a row's
    /// together, without the [per-tensor scale](CodebookStepReader::per_tensor_scale).
    fn partial_dots<EA: Float>(
        &self,
        held: &Self::Held,
        queries: &Array<Vector<EA, N>>,
        #[comptime] first_row: usize,
        #[comptime] shape: HeldRows,
    ) -> Array<EA>;

    /// Each row of `sums` times its entry of `corrections`, with the lines `held` added, each
    /// under its entry of `weights`, `steps_in_flight_count` weights a row, a row's together, and
    /// without the [per-tensor scale](CodebookStepReader::per_tensor_scale).
    fn add_weighted<EA: Float>(
        &self,
        held: &Self::Held,
        weights: &Array<EA>,
        corrections: &Array<EA>,
        sums: &mut Array<Vector<EA, N>>,
        #[comptime] shape: HeldRows,
    );

    /// Per-tensor scale factor factored out of the stored operand (`1.0` when unscaled or read
    /// under per-row scales).
    fn per_tensor_scale(&self) -> f32;

    /// Windows this reader to `region` so subsequent steps are cut relative to `region`.
    fn at(&self, region: &Region) -> Self;

    /// Reads the page-table entry covering `region` ahead of a step cut, returning
    /// [`PageEntry::unlisted`] when the underlying storage is not paged.
    fn read_page_entry(&self, region: &Region) -> PageEntry;

    /// Binds a prefetched page-table `entry` to subsequent cuts of this reader.
    fn with_page_entry(&self, entry: &PageEntry) -> Self;
}
