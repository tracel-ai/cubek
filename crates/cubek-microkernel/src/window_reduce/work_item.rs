use cubecl::tile::Monoid;

/// What one unit of a windowed reduction is handed: the reduction monoid and the count of output
/// values it holds at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowReduceWorkItem {
    /// Associative monoid combining window taps.
    pub monoid: Monoid,
    /// Output values a unit holds at once: its positions times its channels.
    pub output_count: usize,
}
