/// What one unit of a max pooling is handed: the output values it holds at once, each taking the
/// largest tap of its window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolWorkItem {
    /// The output values a unit holds at once: its positions times its channels.
    pub output_count: usize,
}
