//! Row-data residency choice for co-partitioned row pipelines: [`RowResidency`].

/// Where a [`RowPipeline`](super::RowPipeline) routine keeps a row's input values between
/// reduction stages and the final output write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowResidency {
    /// Each unit holds its share of the row in registers (a local `Array`).
    Registers,
    /// The owning plane or cube caches the row once in shared memory.
    SharedMemory,
    /// Input values are re-read from the input operand on each pass; serves any row length
    /// without extra register or shared-memory footprint.
    ReRead,
}
