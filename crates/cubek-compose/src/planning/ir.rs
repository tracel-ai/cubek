//! Closed compile-time microkernel composition IR ([`ContractMicrokernel`],
//! [`ReduceMicrokernel`], [`MapMicrokernel`], [`DomainTransformMicrokernel`],
//! [`AttentionMicrokernel`], [`AttentionBackwardMicrokernel`], [`MicrokernelNode`],
//! [`MicrokernelComposition`]).

use cubecl::ir::{ElemType, IntKind, UIntKind};
use cubecl::tile::Dimension;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernel, CubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeUnstagedDualContractMicrokernel,
};
use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernel;
use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernel;
use cubek_microkernel::fft::cube::CubeFftMicrokernel;
use cubek_microkernel::fft::unit::UnitFftMicrokernel;
use cubek_microkernel::map::cube::{
    CubeMapMicrokernel, CubeRegionMapMicrokernel, CubeRegionNvfp4MapMicrokernel,
    CubeTileCastMicrokernel,
};
use cubek_microkernel::map::plane::{PlaneCopyCastMicrokernel, PlaneMapMicrokernel};
use cubek_microkernel::map::unit::{
    UnitIndexComposeMicrokernel, UnitMapMicrokernel, UnitStridedCastMicrokernel,
};
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneWindowMatmulMicrokernel,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{ContractEpilogue, MatmulOperands, MatmulRead};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::radix_top_k::cube::CubeRadixTopKMicrokernel;
use cubek_microkernel::radix_top_k::hypercube::HypercubeRadixTopKMicrokernel;
use cubek_microkernel::reduce::ReduceWrites;
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeRowReduceMicrokernel,
};
use cubek_microkernel::row_reduce::plane::PlaneRowReduceMicrokernel;
use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernel;
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::band::BandVisibility;
use cubek_std::band::BandVisibility as AttentionVisibility;
use cubek_std::operand::{ResampleMode, ResampleRational};
use cubek_std::scope::Scope;

/// Cube-scope staged contraction payload carrying its resolved walk, post-contraction epilogue,
/// and optional procedural bias broadcast dimensions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeStagedContractNode {
    /// Resolved cube-staged matmul walk.
    pub walk: CubeStagedMatmulResolved,
    /// Post-contraction epilogue applied after draining the accumulator.
    pub epilogue: ContractEpilogue,
    /// Dimensions spanned by the procedural bias broadcast tile when bias is present.
    /// Arrival Usage.
    pub bias_dims: Vec<Dimension>,
}

/// Plane-scope windowed contraction payload carrying its window matmul microkernel, epilogue,
/// bounded output dimensions, and optional bias broadcast dimensions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneWindowContractNode {
    /// Window matmul microkernel run by each unit of the plane.
    pub microkernel: PlaneWindowMatmulMicrokernel,
    /// Post-contraction epilogue applied after the plane's units finish.
    pub epilogue: ContractEpilogue,
    /// Dimensions whose runtime extents guard active planes against overhang. Arrival Usage.
    pub bounded_dims: Vec<Dimension>,
    /// Dimensions spanned by the procedural bias broadcast tile when bias is present.
    /// Arrival Usage.
    pub bias_dims: Vec<Dimension>,
}

/// Cube-scope windowed contraction payload pairing procedural separable filter weights with a
/// gathered input contracted via [`PlaneWindowMatmulMicrokernel`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeWindowContractNode {
    /// Window matmul microkernel contracting procedural filter weights against gathered samples.
    pub microkernel: PlaneWindowMatmulMicrokernel,
    /// Reconstruction filter mode generating the procedural weights tile.
    pub mode: ResampleMode,
    /// Non-resampled dimensions retained on the procedural weights tile. Arrival Usage.
    pub fixed_dims: Vec<Dimension>,
    /// Resampled axes as `(output_dim, tap_dim, rational)` tuples (free of source extents).
    /// Arrival Usage.
    pub axes: Vec<(Dimension, Dimension, ResampleRational)>,
    /// Whether the gathered input tile is staged in shared memory before contraction.
    pub stage_input: bool,
    /// Power-of-two vector width the shared-memory stage pads each channel run to when the tensor
    /// binding cannot vectorize as wide as the unit's channel block (for example `C = 3` padded to
    /// `4`).
    pub padded_width_count: Option<usize>,
}

/// Output buffer ordering for fused in-register NVFP4 quantization epilogues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Nvfp4OutputLayoutKind {
    /// Row-major packed `u32` words and block-scale words.
    Rows,
    /// Row-by-row tile order with `tile_k_count` columns and `tile_row_count` rows per tile.
    TileOrder {
        /// Number of columns per stored tile (a positive multiple of 64).
        tile_k_count: usize,
        /// Number of rows per stored tile strip.
        tile_row_count: usize,
    },
}

/// Compile-time epilogue applied to each cube's drained shared-memory contraction region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionEpilogue {
    /// Evaluates a float [`CubeRegionMapMicrokernel`] into the destination tile, optionally
    /// recording finite `amax` into `RawOutputs::atomic_u32`.
    Float {
        /// Resolved cube region map microkernel.
        map: CubeRegionMapMicrokernel,
        /// Whether to reduce finite magnitudes into the atomic `u32` `amax` slot.
        with_amax: bool,
    },
    /// Evaluates a fused [`CubeRegionNvfp4MapMicrokernel`] directly into packed NVFP4 words,
    /// block-scale words, and per-tensor scale via `RawOutputs`.
    Nvfp4 {
        /// Resolved cube region NVFP4 map microkernel.
        map: CubeRegionNvfp4MapMicrokernel,
        /// Output memory layout for packed words and block scales.
        layout: Nvfp4OutputLayoutKind,
    },
}

/// Underlying cube-scope contraction walk feeding a [`CubeRegionContractNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CubeRegionContractKind {
    /// Cube-scope staged contraction draining each cube's box whole into shared memory.
    Staged(Box<CubeStagedMatmulResolved>),
    /// Cube-scope shuffle contraction draining each cube's box whole into shared memory.
    Shuffle {
        /// Resolved cube-shuffle contraction microkernel.
        microkernel: CubeShuffleMatmulResolved,
        /// Per-operand read mode applied during the walk.
        reads: MatmulOperands<MatmulRead>,
        /// Whether cubes iterate over a persistent portion of output boxes.
        persistent: bool,
    },
}

/// Cube-scope contraction draining each cube's region whole into shared memory and applying a
/// fused [`RegionEpilogue`] before writing global outputs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeRegionContractNode {
    /// Underlying cube contraction walk (staged or shuffle).
    pub contract: CubeRegionContractKind,
    /// Fused epilogue applied to each drained shared-memory region.
    pub epilogue: RegionEpilogue,
    /// Number of logical output rows covered by one cube's region box.
    pub box_row_count: usize,
    /// Number of logical output columns (per role) covered by one cube's region box.
    pub box_col_count: usize,
}

/// Hypercube-scope shuffle contraction payload merged across cubes via last arrival.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HypercubeShuffleContractNode {
    /// Resolved cube-shuffle microkernel run over each cube's portion of `K`.
    pub microkernel: CubeShuffleMatmulResolved,
    /// Per-operand read mode applied during the walk.
    pub reads: MatmulOperands<MatmulRead>,
}

/// Unit-scope forward dual-contraction payload carrying its resolved microkernel and band
/// visibility.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitDualContractNode {
    /// Resolved unit dual-contraction microkernel.
    pub microkernel: UnitDualContractMicrokernel,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
}

/// Cube-scope forward dual-contraction algorithm variant.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CubeDualContractKind {
    /// Staged cube dual contraction with plane fragments reading shared-memory stages.
    Staged(Box<CubeStagedDualContractMicrokernel>),
    /// Unstaged cube dual contraction with plane shuffles reading steps directly.
    Unstaged {
        /// Resolved cube unstaged dual-contraction microkernel.
        microkernel: CubeUnstagedDualContractMicrokernel,
        /// Value feature dimension extent in elements.
        value_dim_count: usize,
    },
}

/// Cube-scope forward dual-contraction payload carrying its algorithm kind, band visibility, and
/// ragged-query compact routing flag.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeDualContractNode {
    /// Staged or unstaged cube dual-contraction walk.
    pub kind: CubeDualContractKind,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
    /// Whether cubes index compacted `(batch, row_block)` tiles routed via `ends`.
    pub compact: bool,
}

/// Hypercube-scope forward dual-contraction algorithm variant.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum HypercubeDualContractKind {
    /// Unstaged hypercube dual contraction merged in one launch on the last arriving cube.
    LastArrivalUnstaged {
        /// Resolved hypercube unstaged dual-contraction microkernel.
        microkernel: HypercubeUnstagedDualContractMicrokernel,
        /// Resolved hypercube online-softmax merge microkernel.
        merge: HypercubeOnlineSoftmaxMergeMicrokernel,
        /// Whether steps are decoded from a codebook-packed cache.
        packed: bool,
    },
    /// Unstaged hypercube dual contraction writing partial slots for a separate merge launch.
    PartialUnstaged {
        /// Resolved hypercube unstaged dual-contraction microkernel.
        microkernel: HypercubeUnstagedDualContractMicrokernel,
        /// Number of cubes splitting each row box along the step axis.
        cube_count: usize,
        /// Value feature dimension extent in elements.
        value_dim_count: usize,
        /// Whether steps are decoded from a codebook-packed cache.
        packed: bool,
    },
    /// Staged hypercube dual contraction writing partial slots for a separate merge launch.
    PartialStaged {
        /// Resolved hypercube staged dual-contraction microkernel.
        microkernel: HypercubeStagedDualContractMicrokernel,
        /// Number of cubes splitting each row box along the step axis.
        cube_count: usize,
    },
    /// Staged hypercube dual contraction merged in one launch on the last arriving cube.
    LastArrivalStaged {
        /// Resolved hypercube staged dual-contraction microkernel.
        microkernel: HypercubeStagedDualContractMicrokernel,
        /// Number of cubes splitting each row box along the step axis.
        cube_count: usize,
    },
    /// Streaming staged hypercube dual contraction sharing all boxes' step runs across cubes.
    StreamStaged {
        /// Resolved hypercube staged dual-contraction microkernel.
        microkernel: HypercubeStagedDualContractMicrokernel,
        /// Maximum number of runs sharing one row box's slots.
        split_count: usize,
    },
}

/// Hypercube-scope forward dual-contraction payload carrying its algorithm kind and band
/// visibility.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HypercubeDualContractNode {
    /// Selected hypercube dual-contraction algorithm variant.
    pub kind: HypercubeDualContractKind,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
}

impl HypercubeDualContractNode {
    /// Returns whether this hypercube dual-contraction variant synchronizes via atomic arrival
    /// counters inside its own launch.
    pub const fn needs_arrivals(&self) -> bool {
        matches!(
            self.kind,
            HypercubeDualContractKind::LastArrivalUnstaged { .. }
                | HypercubeDualContractKind::LastArrivalStaged { .. }
                | HypercubeDualContractKind::StreamStaged { .. }
        )
    }
}

/// Unit-scope adjoint dual-contraction walk direction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnitDualContractGradKind {
    /// Row-owned gradient walk (`dLhs` and fused `row_dot`).
    RowGrad(UnitRowGradMicrokernel),
    /// Column-owned gradient walk (`dRhs0` and `dRhs1`).
    ColGrad(UnitColGradMicrokernel),
}

/// Unit-scope recomputed-probability adjoint dual-contraction payload.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitDualContractGradNode {
    /// Row- or column-owned unit gradient microkernel.
    pub kind: UnitDualContractGradKind,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
}

/// Plane-scope adjoint dual-contraction walk direction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PlaneDualContractGradKind {
    /// Row-owned fragment gradient walk (`dLhs` and fused `row_dot`).
    RowGrad(Box<PlaneRowGradMicrokernel>),
    /// Column-owned fragment gradient walk (`dRhs0` and `dRhs1`).
    ColGrad(Box<PlaneColGradMicrokernel>),
}

/// Plane-scope recomputed-probability adjoint dual-contraction payload.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneDualContractGradNode {
    /// Row- or column-owned plane fragment gradient microkernel.
    pub kind: PlaneDualContractGradKind,
    /// Stage pipelining schedule per plane.
    pub pipelining: Pipelining,
    /// Number of planes grouped into each cube.
    pub plane_count: usize,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
}

/// Cube-scope adjoint dual-contraction walk direction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CubeDualContractGradKind {
    /// Row-owned staged gradient walk (`dLhs` and fused `row_dot`).
    RowGrad(Box<CubeRowGradMicrokernel>),
    /// Column-owned staged gradient walk (`dRhs0` and `dRhs1`), direct or atomic-summed.
    ColGrad {
        /// Resolved cube column-gradient microkernel.
        microkernel: Box<CubeColGradMicrokernel>,
        /// Whether column gradients accumulate atomically in `f32`.
        atomic_sum: bool,
    },
}

/// Cube-scope recomputed-probability adjoint dual-contraction payload.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeDualContractGradNode {
    /// Row- or column-owned cube staged gradient microkernel.
    pub kind: CubeDualContractGradKind,
    /// Shared-memory stage pipelining schedule.
    pub pipelining: Pipelining,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
}

/// Hypercube-scope joint recomputed-probability adjoint dual-contraction payload.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HypercubeDualContractGradNode {
    /// Resolved hypercube column/row joint gradient microkernel.
    pub microkernel: HypercubeColGradMicrokernel,
    /// Shared-memory stage pipelining schedule.
    pub pipelining: Pipelining,
    /// Which steps along the step axis each row sees.
    pub visibility: BandVisibility,
    /// Whether column gradients also accumulate atomically in `f32` (group heads split apart).
    pub atomic_kv: bool,
}

/// Resolved contraction microkernel selected during launch preparation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ContractMicrokernel {
    /// Unit-scope tiled-row contraction with each unit owning a register block.
    UnitRegisters(UnitRegistersMatmulMicrokernel),
    /// Unit-scope whole-row contraction with each unit walking the full reduction axis alone.
    UnitWholeK(UnitRegistersMatmulMicrokernel),
    /// Plane-scope whole-row contraction reducing across the plane via shuffles.
    PlaneShuffle(Box<PlaneShuffleMatmulMicrokernel>),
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
    CubeStaged(Box<CubeStagedMatmulResolved>),
    /// Cube-scope staged contraction carrying a fused post-contraction epilogue.
    CubeStagedEpilogue(Box<CubeStagedContractNode>),
    /// Cube-scope contraction draining a whole shared-memory region into a fused region epilogue.
    CubeRegionContract(Box<CubeRegionContractNode>),
    /// Plane-scope windowed contraction over gathered operands with optional bias epilogue.
    PlaneWindow(Box<PlaneWindowContractNode>),
    /// Cube-scope windowed contraction over procedural separable weights and gathered samples.
    CubeWindow(Box<CubeWindowContractNode>),
    /// Hypercube-scope staged contraction merged across cubes via last arrival.
    HypercubeStaged(Box<HypercubeStagedMatmulResolved>),
    /// Hypercube-scope shuffle contraction merged across cubes via last arrival.
    HypercubeShuffle(Box<HypercubeShuffleContractNode>),
    /// Unit-scope streaming forward dual contraction.
    UnitDual(Box<UnitDualContractNode>),
    /// Cube-scope streaming forward dual contraction (staged or unstaged).
    CubeDual(Box<CubeDualContractNode>),
    /// Hypercube-scope split-step forward dual contraction (partial, last-arrival, or stream).
    HypercubeDual(Box<HypercubeDualContractNode>),
    /// Unit-scope recomputed-probability adjoint dual contraction (`RowGrad` or `ColGrad`).
    UnitDualGrad(Box<UnitDualContractGradNode>),
    /// Plane-scope recomputed-probability adjoint dual contraction (`RowGrad` or `ColGrad`).
    PlaneDualGrad(Box<PlaneDualContractGradNode>),
    /// Cube-scope recomputed-probability adjoint dual contraction (`RowGrad` or `ColGrad`).
    CubeDualGrad(Box<CubeDualContractGradNode>),
    /// Hypercube-scope joint recomputed-probability adjoint dual contraction.
    HypercubeDualGrad(Box<HypercubeDualContractGradNode>),
}

/// Resolved reduction microkernel selected during launch preparation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ReduceMicrokernel {
    /// Unit-scope direct reduction where each unit reduces its assigned rows alone.
    UnitDirect(UnitDirectReduceMicrokernel),
    /// Plane-scope shuffle reduction combining lanes across a plane.
    PlaneShuffle(PlaneShuffleReduceMicrokernel),
    /// Plane-scope fused `Map -> Reduce -> Map` row reduction where each plane owns one whole row.
    PlaneRow(Box<PlaneRowReduceMicrokernel>),
    /// Cube-scope staged reduction combining planes through shared memory.
    CubeStaged(CubeStagedReduceMicrokernel),
    /// Cube-scope fused `Map -> Reduce -> Map` row reduction where each cube splits one row across
    /// its planes.
    CubeRow {
        /// Resolved cube row-reduce microkernel carrying its compile-time program.
        microkernel: Box<CubeRowReduceMicrokernel>,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
    /// Cube-scope fused `Map -> Reduce -> Map` row reduction where each unit group owns one row.
    CubeGroupsRow {
        /// Resolved cube-groups row-reduce microkernel carrying its compile-time program.
        microkernel: Box<CubeGroupsRowReduceMicrokernel>,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
    /// Hypercube-scope split reduction merged across cubes by the last-arriving cube.
    HypercubeLastArrival(HypercubeLastArrivalReduceMicrokernel),
    /// Hypercube-scope split sum reduction accumulated directly into the output via atomics.
    HypercubeAtomic(HypercubeAtomicReduceMicrokernel),
    /// Cube-scope 2-D windowed reduction across gathered window taps under a compile-time monoid.
    CubeWindow(CubeWindowReduceMicrokernel),
    /// Cube-scope 256-bin shared-memory radix-histogram top-`k` selection (supports runtime `k`).
    CubeRadixTopK(Box<CubeRadixTopKMicrokernel>),
    /// Hypercube-scope multi-cube split radix-histogram top-`k` selection merged by last arrival.
    HypercubeRadixTopK(Box<HypercubeRadixTopKMicrokernel>),
    /// Plane-scope online-softmax merge of split partial states into final outputs.
    PlaneOnlineSoftmaxMerge(Box<PlaneOnlineSoftmaxMergeMicrokernel>),
    /// Plane-scope unit-per-row 2-input dot-product reduction (`sum_d(a * b)`).
    PlaneRowDot(PlaneRowDotMicrokernel),
}

impl ReduceMicrokernel {
    /// Returns the storage element written for reduction indices, or `None` when no indices are
    /// written.
    pub fn index_output_element(
        writes: ReduceWrites,
        out_elem: ElemType,
        indices_elem: Option<ElemType>,
    ) -> Option<ElemType> {
        match (indices_elem, writes) {
            (Some(elem), _) => Some(elem),
            (None, ReduceWrites::Indices) => Some(out_elem),
            (None, ReduceWrites::Values | ReduceWrites::Both) => None,
        }
    }

    /// Returns the maximum value representable by an integer [`ElemType`], or `None` for
    /// non-integer elements.
    pub fn integer_max_value(elem: ElemType) -> Option<u128> {
        match elem {
            ElemType::Int(IntKind::I8) => Some(i8::MAX as u128),
            ElemType::Int(IntKind::I16) => Some(i16::MAX as u128),
            ElemType::Int(IntKind::I32) => Some(i32::MAX as u128),
            ElemType::Int(IntKind::I64) => Some(i64::MAX as u128),
            ElemType::UInt(UIntKind::U8) => Some(u8::MAX as u128),
            ElemType::UInt(UIntKind::U16) => Some(u16::MAX as u128),
            ElemType::UInt(UIntKind::U32) => Some(u32::MAX as u128),
            ElemType::UInt(UIntKind::U64) => Some(u64::MAX as u128),
            _ => None,
        }
    }
}

/// Resolved pointwise map microkernel selected during launch preparation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MapMicrokernel {
    /// Unit-scope zero fill over each unit's assigned cells.
    UnitZero(UnitDirectZeroMicrokernel),
    /// Unit-scope coordinate-seeded generator or symmetric quantization codec.
    Unit(Box<UnitMapMicrokernel>),
    /// Feature-free plane-scope coalesced pseudorandom generator.
    Plane(Box<PlaneMapMicrokernel>),
    /// Plane-scope packed tile cast decoding each plane's packed box directly via
    /// `Tile::dequantize_from`.
    PlaneTileCast,
    /// Cube-scope generic pointwise map over row-wise runs.
    Cube {
        /// Resolved cube map microkernel carrying its compile-time bytecode program.
        microkernel: Box<CubeMapMicrokernel>,
        /// Row storage layout selecting direct writes or staged encoding.
        store: RowStore,
    },
    /// Cube-scope tile cast decoding scaled fields directly via `Tile::dequantize_from`.
    CubeTileCast(CubeTileCastMicrokernel),
    /// Unit-scope strided floating-point element cast into a contiguous destination.
    UnitStridedCast(UnitStridedCastMicrokernel),
    /// Unit-scope logical-to-physical page-index composition.
    UnitIndexCompose(UnitIndexComposeMicrokernel),
    /// Plane-scope 1- or 2-buffer floating-point tile copy-cast (omits any unused group axis).
    PlaneCopyCast(PlaneCopyCastMicrokernel),
}

/// Resolved forward attention, split-keys merge, or attention helper microkernel selected during
/// launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    clippy::large_enum_variant,
    reason = "compile-time IR stays Copy to avoid per-node heap allocations inside blueprints"
)]
pub enum AttentionMicrokernel {
    /// Unit-scope composition of listed block indices with a cache page table.
    UnitBlockPages,
    /// Unit-scope strided-to-contiguous query element conversion.
    UnitConvertQuery,
    /// Unit-scope attention where each unit owns whole query rows.
    Unit {
        /// Resolved unit attention microkernel.
        microkernel: UnitDualContractMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Cube-scope staged attention with plane fragments reading shared-memory stages.
    CubeStaged {
        /// Resolved cube staged attention microkernel.
        microkernel: CubeStagedDualContractMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether cubes index compacted `(sequence, q_block)` tiles routed via `query_ends`.
        compact: bool,
    },
    /// Cube-scope unstaged attention with planes of shuffles reading keys directly.
    CubeShuffle {
        /// Resolved cube unstaged attention microkernel.
        microkernel: CubeUnstagedDualContractMicrokernel,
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
        microkernel: HypercubeUnstagedDualContractMicrokernel,
        /// Resolved hypercube split-keys merge microkernel.
        merge: HypercubeOnlineSoftmaxMergeMicrokernel,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
        /// Whether keys and values are read from a packed codebook cache.
        packed: bool,
    },
    /// Hypercube-scope unstaged attention leaving partial outputs in slots for a merge pass.
    HypercubeShufflePartial {
        /// Resolved hypercube unstaged attention microkernel.
        microkernel: HypercubeUnstagedDualContractMicrokernel,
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
        microkernel: HypercubeStagedDualContractMicrokernel,
        /// Number of cubes splitting each box's keys.
        cube_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Hypercube-scope streaming staged attention sharing all boxes' key steps across cubes.
    HypercubeStreamFragment {
        /// Resolved hypercube staged attention microkernel.
        microkernel: HypercubeStagedDualContractMicrokernel,
        /// Maximum number of runs sharing one box's slots.
        split_count: usize,
        /// Which attended keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope merge of split-keys attention partials into the final output.
    PlaneSplitKeysMerge(PlaneOnlineSoftmaxMergeMicrokernel),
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
        microkernel: UnitRowGradMicrokernel,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Unit-scope key and value gradients.
    UnitKeyGradient {
        /// Resolved unit key-gradient microkernel.
        microkernel: UnitColGradMicrokernel,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Plane-scope fragment query gradient and `delta`.
    PlaneFragmentQueryGradient {
        /// Resolved plane query-gradient microkernel.
        microkernel: PlaneRowGradMicrokernel,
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
        microkernel: PlaneColGradMicrokernel,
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
        microkernel: CubeRowGradMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
    },
    /// Cube-scope staged key and value gradients (direct or atomic-summed across group heads).
    CubeStagedKeyGradient {
        /// Resolved cube key-gradient microkernel.
        microkernel: CubeColGradMicrokernel,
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
        microkernel: HypercubeColGradMicrokernel,
        /// Stage pipelining schedule.
        pipelining: Pipelining,
        /// Which keys each query sees.
        visibility: AttentionVisibility,
        /// Whether key and value gradients also accumulate into `f32` atomic outputs.
        atomic_kv: bool,
    },
}

/// Resolved domain-transform microkernel selected during launch preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DomainTransformMicrokernel {
    /// Cube-scope portable shared-memory radix-2 FFT stage.
    CubeFft(CubeFftMicrokernel),
    /// Unit-scope elementwise FFT stage (four-step transpose or packed-real pack/post/pre/unpack).
    UnitFft(UnitFftMicrokernel),
}

/// Closed compile-time step expanding directly into a microkernel invocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MicrokernelNode {
    /// Applies a pointwise map microkernel.
    Map(MapMicrokernel),
    /// Runs a resolved reduction microkernel.
    Reduce(ReduceMicrokernel),
    /// Runs a resolved contraction microkernel.
    Contract(ContractMicrokernel),
    /// Runs a resolved domain-transform microkernel.
    DomainTransform(Box<DomainTransformMicrokernel>),
    /// Runs a resolved forward attention or split-keys merge microkernel.
    Attention(Box<AttentionMicrokernel>),
    /// Runs a resolved attention backward-pass microkernel.
    AttentionBackward(Box<AttentionBackwardMicrokernel>),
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
