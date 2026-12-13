//! What the cube attention microkernels share and no consumer names: the walkers that take each
//! step of keys into a plane's rows, and the slots a cube's planes leave their rows in.

mod fragment;
mod shuffle;
mod slots;

pub use fragment::{
    PlaneFragmentAttention, PlaneFragmentAttentionExpand, plane_fragment_attention_microkernel,
    query_for_planes,
};
pub use shuffle::{PlaneShuffleAttention, PlaneShuffleAttentionExpand};
pub use slots::{split_planes_in_slots, store_plane_partials};
