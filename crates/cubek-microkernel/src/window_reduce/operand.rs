/// One of the operands of a windowed reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowReduceOperand {
    /// Input tensor gathered over the window of each output position.
    Input,
    /// Reduced output tensor.
    Output,
}
