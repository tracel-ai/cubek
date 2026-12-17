//! Closed compile-time microkernel composition IR ([`MicrokernelNode`],
//! [`MicrokernelComposition`]).

use cubek_std::scope::Scope;

/// Closed compile-time step expanding directly into a microkernel invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MicrokernelNode {
    /// Loads a tile from an input operand.
    Load,
    /// Stores a tile to an output operand.
    Store,
    /// Applies a pointwise map microkernel.
    Map,
    /// Runs a reduction microkernel.
    Reduce,
    /// Runs a contraction microkernel.
    Contract,
    /// Runs one fused online-softmax attention step.
    OnlineSoftmaxStep,
    /// Runs a prefix-scan microkernel.
    Scan,
    /// Runs a scatter microkernel.
    Scatter,
    /// Hands a computed region across scopes or to a sink boundary.
    RegionHandoff,
    /// Coordinates cross-cube arrival before merging partial results.
    ArrivalGate,
    /// Encodes output rows (for example, packed quantized rows).
    EncodeRows,
    /// Runs a domain-transform FFT microkernel.
    Fft,
}

/// Compile-time sequence of [`MicrokernelNode`]s executed at one [`Scope`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MicrokernelComposition {
    /// Execution scope owning this composition.
    pub scope: Scope,
    /// Ordered compile-time microkernel steps. Arrival Usage.
    pub nodes: Vec<MicrokernelNode>,
    /// Number of tile slots kept live across the composition.
    pub tile_slot_count: u16,
    /// Maximum loop unroll factor permitted while expanding the composition.
    pub max_unroll_count: u16,
}
