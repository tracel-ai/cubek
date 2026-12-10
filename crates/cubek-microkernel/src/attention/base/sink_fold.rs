use cubecl::{self as cubecl, cube, prelude::*};

/// A softmax row's running state after one more logit with no value.
#[derive(CubeType, Clone)]
pub struct SinkFold<EA: Float> {
    /// The row's max after the logit.
    pub max: EA,
    /// The row's sum after the logit, at the new max.
    pub total: EA,
    /// What the row's earlier output scales by, `exp(max before - max after)`.
    pub factor: EA,
}

/// The row with `running_max` and `running_total` moved on past `sink`, in natural units: the max rises to it
/// where it is higher, and one of the two exponents is zero, so neither overflows. A row that saw
/// no key gets a total of one and a factor of zero.
#[cube]
pub fn fold_sink<EA: Float>(running_max: EA, running_total: EA, sink: EA) -> SinkFold<EA> {
    let raised = max(running_max, sink);
    let factor = (running_max - raised).exp();

    SinkFold::<EA> {
        max: raised,
        total: running_total * factor + (sink - raised).exp(),
        factor,
    }
}
