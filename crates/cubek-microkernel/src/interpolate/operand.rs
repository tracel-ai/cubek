/// One of the operands of an interpolation that are bound to a buffer. The weights are computed,
/// never read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolateOperand {
    /// `[b, ih, iw, c]`, gathered over the taps of each output position.
    Input,
    /// `[b, oh, ow, c]`.
    Output,
}
