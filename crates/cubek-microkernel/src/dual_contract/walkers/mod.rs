//! What the cube attention microkernels share and no consumer names: the walkers that take each
//! step of keys into a plane's rows, and the slots a cube's planes leave their rows in.

mod fragment;
mod shuffle;
mod slots;

pub use fragment::{
    FragmentPartialScratch, PlaneFragmentDualContract, StageScore, StagedCache, query_for_planes,
};
pub use shuffle::{
    PlaneShuffleDualContract, is_region_unmasked, step_max, step_weight, walk_pages,
    walk_reading_ahead,
};
pub use slots::{
    plane_dv_origin_and_is_first, plane_slot_box, row_group, split_planes_in_slots,
    store_fragment_plane_partials, store_shuffle_plane_partials,
};
