//! A file per routine, each against the host's passes in [`base`].

mod base;
mod depthwise;
mod direct;
mod im2col;
mod multi_level;
mod split;
mod unit;

pub(crate) use base::*;
