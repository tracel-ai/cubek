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

/// Strategy for reading one step's vector lines from a dense tile or codebook-packed buffer,
/// issuing every load before any is consumed.
///
/// # Assumptions
///
/// - In [`read_step`](Self::read_step), `walk.team < walk.team_count` and
///   `walk.lane < walk.units_per_step_count`.
/// - When `!checked`, every step `step.origin(walk.step_dim) + c * walk.team_count + walk.team`
///   for `c in 0..walk.steps_in_flight_count` satisfies `< walk.active_step_count` and lies in
///   bounds of the underlying storage.
///
/// # Guarantees
///
/// - [`read_step`](Self::read_step) returns
///   `walk.steps_in_flight_count * line_count.div_ceil(walk.units_per_step_count)` vectors.
/// - Every line `>= line_count` reads zero; when `checked`, every step `>= walk.active_step_count`
///   reads zero.
#[cube]
pub trait CodebookStepReader<N: Size>: CubeType + Sized {
    /// Scalar element type in which lines are returned (the operand's stored type or the decoded
    /// type for packed codebooks).
    type Element: Float;

    /// Reads this unit's lines for each step its team owns in `step`.
    fn read_step(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] line_count: usize,
        #[comptime] checked: bool,
    ) -> Array<Vector<Self::Element, N>>;

    /// Per-tensor scale factor factored out of the stored operand (`1.0` when unscaled or already
    /// applied per row during decoding).
    fn per_tensor_scale(&self) -> f32;

    /// Windows this reader to `region` so subsequent steps are cut relative to `region`.
    fn at(&self, region: &Region) -> Self;

    /// Reads the page-table entry covering `region` ahead of a step cut, returning
    /// [`PageEntry::unlisted`] when the underlying storage is not paged.
    fn read_page_entry(&self, region: &Region) -> PageEntry;

    /// Binds a prefetched page-table `entry` to subsequent cuts of this reader.
    fn with_page_entry(&self, entry: &PageEntry) -> Self;
}
