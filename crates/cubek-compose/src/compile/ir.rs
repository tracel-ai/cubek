//! Closed compile-time microkernel composition IR ([`ContractMicrokernel`], [`MicrokernelNode`],
//! [`MicrokernelComposition`]).

use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_std::scope::Scope;

/// Resolved contraction microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum ContractMicrokernel {
    /// Unit-scope tiled-row contraction with each unit owning a register block.
    UnitRegisters(UnitRegistersMatmulMicrokernel),
    /// Unit-scope whole-row contraction with each unit walking the full reduction axis alone.
    UnitWholeK(UnitRegistersMatmulMicrokernel),
    /// Plane-scope whole-row contraction reducing across the plane via shuffles.
    PlaneShuffle(PlaneShuffleMatmulMicrokernel),
    /// Cube-scope whole-row contraction splitting the reduction axis across a cube's planes.
    CubeShuffle {
        /// Resolved cube-shuffle microkernel.
        microkernel: CubeShuffleMatmulResolved,
        /// Per-operand read mode applied during the walk.
        reads: MatmulOperands<MatmulRead>,
        /// Whether cubes iterate over a persistent portion of output boxes.
        persistent: bool,
    },
    /// Cube-scope staged contraction microkernel resolved against its cube box and ring room.
    CubeStaged(CubeStagedMatmulResolved),
    /// Hypercube-scope staged contraction merged across cubes via last arrival.
    HypercubeStaged(HypercubeStagedMatmulResolved),
}

/// Closed compile-time step expanding directly into a microkernel invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum MicrokernelNode {
    /// Loads a tile from an input operand.
    Load,
    /// Stores a tile to an output operand.
    Store,
    /// Applies a pointwise map microkernel.
    Map,
    /// Runs a reduction microkernel.
    Reduce,
    /// Runs a resolved contraction microkernel.
    Contract(ContractMicrokernel),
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
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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
