//! Closed compile-time microkernel composition IR ([`ContractMicrokernel`],
//! [`RowNormMicrokernel`], [`ReduceMicrokernel`], [`MapMicrokernel`], [`MicrokernelNode`],
//! [`MicrokernelComposition`]).

use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::pool::cube::CubeMaxPoolMicrokernel;
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::rms_norm::cube::{CubeGroupsRmsNormMicrokernel, CubeRmsNormMicrokernel};
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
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

/// Resolved row-normalization microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowNormMicrokernel {
    /// Plane-scope RMS normalization where each plane owns one whole row.
    PlaneRmsNorm(PlaneRmsNormMicrokernel),
    /// Cube-scope RMS normalization where each cube splits one row across its planes.
    CubeRmsNorm {
        /// Resolved cube RMS-norm microkernel.
        microkernel: CubeRmsNormMicrokernel,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
    /// Cube-scope RMS normalization where each unit group owns one row.
    CubeGroupsRmsNorm {
        /// Resolved cube-groups RMS-norm microkernel.
        microkernel: CubeGroupsRmsNormMicrokernel,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
}

/// Resolved reduction microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum ReduceMicrokernel {
    /// Unbound placeholder reduction step.
    Unbound,
    /// Unit-scope direct reduction where each unit reduces its assigned rows alone.
    UnitDirect(UnitDirectReduceMicrokernel),
    /// Plane-scope shuffle reduction combining lanes across a plane.
    PlaneShuffle(PlaneShuffleReduceMicrokernel),
    /// Cube-scope staged reduction combining planes through shared memory.
    CubeStaged(CubeStagedReduceMicrokernel),
    /// Hypercube-scope split reduction merged across cubes by the last-arriving cube.
    HypercubeLastArrival(HypercubeLastArrivalReduceMicrokernel),
    /// Hypercube-scope split sum reduction accumulated directly into the output via atomics.
    HypercubeAtomic(HypercubeAtomicReduceMicrokernel),
    /// Cube-scope 2-D windowed max pooling reduction across gathered window taps.
    CubeMaxPool(CubeMaxPoolMicrokernel),
}

/// Resolved pointwise map microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapMicrokernel {
    /// Unbound placeholder pointwise step.
    Unbound,
    /// Unit-scope zero fill over each unit's assigned cells.
    UnitZero(UnitDirectZeroMicrokernel),
    /// Cube-scope SwiGLU activation over fused gate-and-up rows.
    CubeSwiglu {
        /// Resolved cube SwiGLU microkernel.
        microkernel: CubeSwigluMicrokernel,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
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
    Map(MapMicrokernel),
    /// Runs a resolved reduction microkernel.
    Reduce(ReduceMicrokernel),
    /// Runs a resolved row-normalization microkernel.
    RowNorm(RowNormMicrokernel),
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
    pub steps: Vec<MicrokernelNode>,
    /// Number of tile slots kept live across the composition.
    pub tile_slot_count: u16,
    /// Maximum loop unroll factor permitted while expanding the composition.
    pub max_unroll_count: u16,
}
