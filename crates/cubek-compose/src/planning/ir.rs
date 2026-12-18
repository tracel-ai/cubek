//! Closed compile-time microkernel composition IR ([`ContractMicrokernel`],
//! [`RowNormMicrokernel`], [`MapMicrokernel`], [`AttentionMicrokernel`],
//! [`AttentionBackwardMicrokernel`], [`MicrokernelNode`], [`MicrokernelComposition`]).

use cubecl::tile::stage::Pipelining;
use cubek_microkernel::attention::AttentionVisibility;
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::unit::UnitAttentionMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::hypercube::HypercubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::unit::UnitKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::cube::CubeQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::unit::UnitQueryGradientMicrokernel;
use cubek_microkernel::map::cube::CubeMapMicrokernel;
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::rms_norm::cube::{CubeGroupsRmsNormMicrokernel, CubeRmsNormMicrokernel};
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;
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
    /// Cube-scope 2-D windowed reduction across gathered window taps under a compile-time monoid.
    CubeWindow(CubeWindowReduceMicrokernel),
}

/// Resolved pointwise map microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum MapMicrokernel {
    /// Unbound placeholder pointwise step.
    Unbound,
    /// Unit-scope zero fill over each unit's assigned cells.
    UnitZero(UnitDirectZeroMicrokernel),
    /// Cube-scope generic pointwise map over row-wise runs.
    Cube {
        /// Resolved cube map microkernel carrying its compile-time bytecode program.
        microkernel: CubeMapMicrokernel,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
    /// Unit-scope composition of listed block indices with a cache page table.
    UnitBlockPages,
    /// Unit-scope strided-to-contiguous query element conversion.
    UnitConvertQuery,
}

/// Resolved forward attention or split-keys merge microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum AttentionMicrokernel {
    /// Unit-scope attention where each unit owns whole query rows.
    Unit {
        /// Resolved unit attention microkernel.
        microkernel: UnitAttentionMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Cube-scope staged attention with plane fragments reading shared-memory stages.
    CubeStaged {
        /// Resolved cube staged attention microkernel.
        microkernel: CubeStagedAttentionMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether cubes index compacted `(sequence, q_block)` tiles routed via `query_ends`.
        compact: bool,
    },
    /// Cube-scope unstaged attention with planes of shuffles reading keys directly.
    CubeShuffle {
        /// Resolved cube unstaged attention microkernel.
        microkernel: CubeUnstagedAttentionMicrokernel,
        /// Value head dimension extent in elements.
        value_dim_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether cubes index compacted `(sequence, q_block)` tiles routed via `query_ends`.
        compact: bool,
    },
    /// Hypercube-scope unstaged attention where the last cube to arrive merges its box's slots.
    HypercubeLastArrivalShuffle {
        /// Resolved hypercube unstaged attention microkernel.
        microkernel: HypercubeUnstagedAttentionMicrokernel,
        /// Resolved hypercube split-keys merge microkernel.
        merge: HypercubeSplitKeysMergeMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether keys and values are read from a packed codebook cache.
        packed: bool,
    },
    /// Hypercube-scope unstaged attention leaving partial outputs in slots for a merge pass.
    HypercubeShufflePartial {
        /// Resolved hypercube unstaged attention microkernel.
        microkernel: HypercubeUnstagedAttentionMicrokernel,
        /// Number of cubes splitting each box's keys.
        cube_count: usize,
        /// Value head dimension extent in elements.
        value_dim_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether keys and values are read from a packed codebook cache.
        packed: bool,
    },
    /// Hypercube-scope staged attention leaving partial outputs in slots for a merge pass.
    HypercubeFragmentPartial {
        /// Resolved hypercube staged attention microkernel.
        microkernel: HypercubeStagedAttentionMicrokernel,
        /// Number of cubes splitting each box's keys.
        cube_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Hypercube-scope streaming staged attention sharing all boxes' key steps across cubes.
    HypercubeStreamFragment {
        /// Resolved hypercube staged attention microkernel.
        microkernel: HypercubeStagedAttentionMicrokernel,
        /// Maximum number of runs sharing one box's slots.
        split_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope merge of split-keys attention partials into the final output.
    PlaneSplitKeysMerge(PlaneSplitKeysMergeMicrokernel),
}

/// Resolved attention backward-pass microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum AttentionBackwardMicrokernel {
    /// Unit-scope query gradient and output-gradient dot product (`delta`).
    UnitQueryGradient {
        /// Resolved unit query-gradient microkernel.
        microkernel: UnitQueryGradientMicrokernel,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Unit-scope key and value gradients.
    UnitKeyGradient {
        /// Resolved unit key-gradient microkernel.
        microkernel: UnitKeyGradientMicrokernel,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope fragment query gradient and `delta`.
    PlaneFragmentQueryGradient {
        /// Resolved plane query-gradient microkernel.
        microkernel: PlaneQueryGradientMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Number of planes per cube.
        plane_count: usize,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope fragment key and value gradients.
    PlaneFragmentKeyGradient {
        /// Resolved plane key-gradient microkernel.
        microkernel: PlaneKeyGradientMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Number of planes per cube.
        plane_count: usize,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope dot product of attention output with its gradient (`delta`).
    PlaneDelta,
    /// Plane-scope cast of atomic key and value gradient sums (first head of each group only).
    PlaneCastKeyGradient,
    /// Plane-scope cast of atomic query gradient sum to the target element.
    PlaneCastQueryGradient,
    /// Cube-scope staged query gradient and `delta`.
    CubeStagedQueryGradient {
        /// Resolved cube query-gradient microkernel.
        microkernel: CubeQueryGradientMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Cube-scope staged key and value gradients (direct or atomic-summed across group heads).
    CubeStagedKeyGradient {
        /// Resolved cube key-gradient microkernel.
        microkernel: CubeKeyGradientMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
        /// Whether key and value gradients accumulate into `f32` atomic outputs.
        atomic_sum: bool,
    },
    /// Hypercube-scope staged key/value gradients with atomic query-gradient accumulation.
    HypercubeKeyGradient {
        /// Resolved hypercube key-gradient microkernel.
        microkernel: HypercubeKeyGradientMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
        /// Whether key and value gradients also accumulate into `f32` atomic outputs.
        atomic_kv: bool,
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
    /// Runs a resolved forward attention or split-keys merge microkernel.
    Attention(AttentionMicrokernel),
    /// Runs a resolved attention backward-pass microkernel.
    AttentionBackward(AttentionBackwardMicrokernel),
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
