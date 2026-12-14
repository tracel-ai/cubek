//! What a reduction accumulates its lines into ([`Accumulable`]), one module a carrier.

mod base;
mod family;
mod indexed;
mod line;
mod top_k;
mod top_values;
mod values;

pub use base::Accumulable;
pub use family::ReduceCarrierFamily;
pub use indexed::IndexedReduceCarrierFamily;
pub use line::{accumulate_read, row_value_count};
pub use top_k::TopKReduceCarrierFamily;
pub use top_values::TopValuesReduceCarrierFamily;
pub use values::ValuesReduceCarrierFamily;
