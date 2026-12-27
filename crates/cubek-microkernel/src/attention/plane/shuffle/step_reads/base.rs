use crate::attention::plane::LineDeal;
use cubecl::tile::Region;
use cubecl::tile::layout::PageEntry;
use cubecl::{self as cubecl, cube, prelude::*};

/// Where one unit stands in a step: its team and its lane in the team, the keys attended, and
/// how the plane's teams share the step's keys, `keys_in_flight` each, `units_per_key` units on
/// each key.
#[derive(CubeType, Clone)]
pub struct StepWalk {
    pub team: usize,
    pub lane: usize,
    pub attended: u32,
    #[cube(comptime)]
    pub teams: usize,
    #[cube(comptime)]
    pub keys_in_flight: usize,
    #[cube(comptime)]
    pub units_per_key: usize,
}

/// The rows a unit meets its lines of a step's keys with: `rows` rows, each of `keys_in_flight`
/// keys meeting each in `lines_per_unit` lines.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct HeldRows {
    pub rows: usize,
    pub keys_in_flight: usize,
    pub lines_per_unit: usize,
}

/// One operand of a step, keys or values, as a plane's teams read it, keep it and meet it with
/// their rows: each unit loads its lines of each of its team's keys ([`StepReads::load`]), every
/// load issued before any is used, and holds them its operand's way until it dots them with the
/// queries ([`StepReads::partial_dots`]) or adds them to the outputs
/// ([`StepReads::add_weighted`]).
#[cube]
pub trait StepReads<N: Size>: CubeType + Sized {
    /// What a unit's registers hold of a step between its loads and their use.
    type Held: CubeType;

    /// How the lines of a row are dealt to a team's units, of this operand and of the rows it
    /// meets.
    fn deal(&self) -> comptime_type!(LineDeal);

    /// Load this unit's lines for each key its team owns in `step`.
    ///
    /// # Assumptions
    ///
    /// - `walk.team < walk.teams` and `walk.lane < walk.units_per_key`.
    /// - When `!checked`, every key `step.origin(S) + c * walk.teams + walk.team` for
    ///   `c in 0..walk.keys_in_flight` satisfies `< walk.attended` and lies in bounds of the
    ///   underlying storage.
    ///
    /// # Guarantees
    ///
    /// - Reads no line `>= lines` and, when `checked`, none of a key `>= walk.attended`: such a key
    ///   scores zero and adds nothing.
    fn load(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] lines: usize,
        #[comptime] checked: bool,
    ) -> Self::Held;

    /// How many of a plane's `rows` rows one call of [`partial_dots`](Self::partial_dots) meets,
    /// a divisor of them: every row where using a line costs a decode, one where it costs nothing
    /// and the scores of the rows after would only wait in registers.
    fn rows_met_together(&self, #[comptime] rows: usize) -> comptime_type!(usize);

    /// This unit's part of each key's dot with each of the `shape.rows` rows of `queries` from
    /// `first_row` on, which holds each row's lines together as [`deal`](Self::deal) deals them:
    /// `keys_in_flight` dots a row, a row's together, without the
    /// [per-tensor scale](Self::per_tensor_scale).
    fn partial_dots<EA: Float>(
        &self,
        held: &Self::Held,
        queries: &Array<Vector<EA, N>>,
        #[comptime] first_row: usize,
        #[comptime] shape: HeldRows,
    ) -> Array<EA>;

    /// Each row of `sums` times its entry of `corrections`, with the values `held` added, each
    /// under its entry of `weights`, `keys_in_flight` weights a row, a row's together, and without
    /// the [per-tensor scale](Self::per_tensor_scale).
    fn add_weighted<EA: Float>(
        &self,
        held: &Self::Held,
        weights: &Array<EA>,
        corrections: &Array<EA>,
        sums: &mut Array<Vector<EA, N>>,
        #[comptime] shape: HeldRows,
    );

    /// The one scale every line [`load`](Self::load) reads is multiplied by: the per-tensor
    /// scale the operand is stored under, which its lines are read without and the sums they enter
    /// take on once. `1` where the lines are the operand's values whole.
    fn per_tensor_scale(&self) -> f32;

    /// These lines cut to `region`'s window, so the steps inside it are cut from there rather
    /// than from the operand's top.
    fn at(&self, region: &Region) -> Self;

    /// The page table entry `region`'s window is cut with, read ahead of the step that cuts it
    /// and handed to that step's lines ([`with_page_entry`](Self::with_page_entry)).
    /// [`PageEntry::unlisted`] where these lines are not paged.
    fn read_page_entry(&self, region: &Region) -> PageEntry;

    /// These lines taking their pages from `entry` where a cut names its sequence and column.
    /// `entry` must come from lines reading the same page table, as keys and values do.
    fn with_page_entry(&self, entry: &PageEntry) -> Self;
}
