//! Plain tensor views ([`PlainTensor`]), alignment placement ([`Placement`]), arrival counters
//! ([`ArrivalCounters`]), and device element decline ([`ELEMENT_NOT_ON_DEVICE`]).

mod counters;
mod placement;
mod plain;

pub use counters::ArrivalCounters;
pub use placement::{ELEMENT_NOT_ON_DEVICE, Placement};
pub use plain::PlainTensor;
