/// What one unit of an interpolation is handed: the output values it accumulates at once, each
/// reducing its taps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterpolateWorkItem {
    /// The output values a unit accumulates at once: its positions times its channels.
    pub output_count: usize,
}
