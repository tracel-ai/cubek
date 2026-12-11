//! Plain tensor views ([`PlainTensor`]), alignment placement ([`Placement`]), and device element
//! decline ([`ELEMENT_NOT_ON_DEVICE`]).

mod placement;
mod plain;

pub use placement::{ELEMENT_NOT_ON_DEVICE, Placement};
pub use plain::PlainTensor;
