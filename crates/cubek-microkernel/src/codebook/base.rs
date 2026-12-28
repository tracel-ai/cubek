use crate::codebook::{HeldRows, LineDeal};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Dimension, Monoid, Region, Tile};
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
/// - What `partial_dots` and `add_weighted` take as `held`, this reader's `read_step` returned
///   under the same `walk`, and their rows are dealt to the walk's teams as `deal` states.
/// - In `partial_dots`, `queries` holds the rows up to `first_row + met_row_count`.
///
/// # Guarantees
///
/// - `read_step` reads no line past its operand's row and, when `checked`, none of a step
///   `>= walk.active_step_count`: such a step scores zero and adds nothing.
#[cube]
pub trait CodebookStepReader<N: Size>: CubeType + Sized {
    /// What a unit's registers hold of a step between its loads and their use.
    type Held: CubeType;

    /// How the lines of a row are dealt to a team's units, of this operand and of the rows it
    /// meets.
    fn deal(&self) -> comptime_type!(LineDeal);

    /// Reads this unit's lines for each step its team owns in `step`.
    fn read_step(&self, step: &Region, walk: &StepWalk, #[comptime] checked: bool) -> Self::Held;

    /// How many of a plane's `row_count` rows one call of
    /// [`partial_dots`](CodebookStepReader::partial_dots) meets, a divisor of them: every row where
    /// using a line costs a decode, one where it costs nothing and the scores of the rows after
    /// would only wait in registers.
    fn rows_met_together(&self, #[comptime] row_count: usize) -> comptime_type!(usize);

    /// This unit's part of the dot of each of the walk's steps in flight with each of the
    /// `met_row_count` rows of `queries` from `first_row` on: a dot a step, a row's together,
    /// without the [per-tensor scale](CodebookStepReader::per_tensor_scale).
    fn partial_dots<EA: Float>(
        &self,
        held: &Self::Held,
        queries: &HeldRows<EA, N>,
        walk: &StepWalk,
        #[comptime] first_row: usize,
        #[comptime] met_row_count: usize,
    ) -> Array<EA>;

    /// Each row of `sums` times its entry of `corrections`, with the lines `held` added, each
    /// under its entry of `weights`, a weight a step in flight, a row's together, and without the
    /// [per-tensor scale](CodebookStepReader::per_tensor_scale).
    fn add_weighted<EA: Float>(
        &self,
        held: &Self::Held,
        weights: &Array<EA>,
        corrections: &Array<EA>,
        sums: &mut HeldRows<EA, N>,
        walk: &StepWalk,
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

/// Lines of `N` elements in a row of `operand`, which run along its innermost dimension.
#[cube]
pub fn lines_per_row<N: Size>(operand: &Tile) -> comptime_type!(usize) {
    let width = N::value();
    comptime!({
        let space = operand.space();
        space.extent_at(space.rank() - 1) / width
    })
}

/// `dot` with the products of `query` and `line` summed into it.
#[cube]
pub fn add_dot<EA: Float, N: Size>(dot: EA, query: Vector<EA, N>, line: Vector<EA, N>) -> EA {
    let products = Monoid::Prod.combine::<Vector<EA, N>>(query, line);
    let sum = Monoid::reduce::<EA, N>(products, N::value(), Monoid::Sum);
    Monoid::Sum.combine::<EA>(dot, sum)
}
