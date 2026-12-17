//! Workspace allocation specification ([`ScratchSpec`]) for one scratch buffer required by a
//! planned stage.

use cubecl::ir::ElemType;

/// One device scratch buffer required by a stage launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScratchSpec {
    /// Element type stored in the scratch buffer.
    pub elem: ElemType,
    /// Number of elements in the scratch buffer.
    pub element_count: usize,
    /// Required starting alignment, in bytes.
    pub alignment_bytes: usize,
    /// Whether the caller must supply a zero-initialized buffer.
    pub zero_initialized: bool,
    /// Whether the buffer holds retained cross-cube arrival counters.
    pub is_arrival_counter: bool,
}
