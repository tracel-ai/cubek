/// One of the operands of a max pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolOperand {
    /// `[b, ih, iw, c]`, gathered over the window of each output position.
    Input,
    /// `[b, oh, ow, c]`.
    Output,
}
