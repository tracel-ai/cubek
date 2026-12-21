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

#[cube]
impl StepWalk {
    /// Whether every key the team holds of the step from `first_key` is attended: its keys
    /// ascend, so the last one stands for all.
    pub(crate) fn attends_team_keys(&self, first_key: usize) -> bool {
        let (teams, keys_in_flight) = comptime!((self.teams, self.keys_in_flight));
        let last = first_key + (keys_in_flight - 1) * teams + self.team;
        (last as u32) < self.attended
    }
}

/// The lines a step's teams load from one operand, keys or values: the unit's lines of each of
/// its team's keys of `step`, every load issued before any is used. Lines past `lines` always read
/// zero; keys past `walk.attended` read zero when `checked`.
#[cube]
pub trait StepReads<N: Size>: CubeType + Sized {
    /// The element its lines arrive in: the operand's own, or what a packed one decodes to.
    type Element: Float;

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
    /// - Returns `walk.keys_in_flight * lines.div_ceil(walk.units_per_key)` vectors.
    /// - Every line `>= lines` reads zero; when `checked`, every key `>= walk.attended` reads zero.
    fn load(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] lines: usize,
        #[comptime] checked: bool,
    ) -> Array<Vector<Self::Element, N>>;

    /// The one scale every line [`load`](Self::load) returns is multiplied by: the per-tensor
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
