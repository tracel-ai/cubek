//! Strategy selection for [`Relayout`](super::Relayout).

use super::routine::CubeRelayoutRoutineSettings;

/// Selects how [`Relayout`](super::Relayout) prepares its device kernel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RelayoutStrategy {
    /// Selects the first routine setting accepted on the target device.
    #[default]
    Heuristic,
    /// Pins a specific [`CubeRelayoutRoutineSettings`].
    Specific(CubeRelayoutRoutineSettings),
}
