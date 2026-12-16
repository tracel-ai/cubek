//! Compile-time microkernel composition tree ([`MicrokernelComposition`]) carried inside a
//! [`KernelPlan`](crate::plan::KernelPlan).

use cubecl::tile::{Dimension, Semiring};
use cubek_microkernel::contract::CubeStagedContractMicrokernel;
use cubek_microkernel::reduce::CubeFlashAttentionMicrokernel;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::scope::Scope;

use crate::problem::ValueId;

/// Concrete contraction microkernel algorithm and instruction choice settled by Kernel Selection.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ContractMicrokernelKind {
    /// Unit-scope register contraction (optionally via `Tile::register_accumulator`).
    UnitRegisters { use_register_mma: bool },
    /// Flat plane/cube strided contraction.
    PlaneShuffle,
    /// `K`-walked `Tile::register_accumulator` GEMV with automatic `plane_sum` across `K`-lanes.
    PlaneShuffleWalked { multi_plane: bool },
    /// Single-plane hardware MMA contraction over already-staged tiles.
    PlaneFragment { use_hardware_mma: bool },
    /// Multi-plane `K`-walked staged contraction via `Stages::smem_factors` + `Pipelining` +
    /// hardware MMA (`Tile::accumulator`) or software register blocking (`Tile::register_accumulator`).
    CubeStaged(CubeStagedContractMicrokernel),
}

/// One standard elementary microkernel invocation from `cubek-microkernel`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StandardCall {
    Contract {
        variant: ContractMicrokernelKind,
        semiring: Semiring,
        /// Contracted dimensions shared by `lhs` and `rhs` (Arrival Usage).
        dims: Vec<Dimension>,
        lhs: ValueId,
        rhs: ValueId,
        out: ValueId,
    },
    /// Fused `KV`-streaming FlashAttention (`Q @ K^T [-> score_expr] -> OnlineSoftmaxProduct(KV, V)`
    /// with optional `lse` output) executed through `Stages::smem` + register `(m, l, O)`.
    StreamedAttention {
        q: ValueId,
        k: ValueId,
        v: ValueId,
        out: ValueId,
        lse_out: Option<ValueId>,
        config: CubeFlashAttentionMicrokernel,
    },
    Map {
        scope: Scope,
        /// Input values bound to `ExprInput` indices (Position Usage).
        inputs: Vec<ValueId>,
        expr: ExprTree,
        out: ValueId,
    },
    Reduce {
        scope: Scope,
        algebra: ReductionAlgebra,
        /// Reduced dimensions folded away (Arrival Usage).
        dims: Vec<Dimension>,
        input: ValueId,
        auxiliary: Option<ValueId>,
        out: ValueId,
    },
    Scan {
        scope: Scope,
        algebra: ReductionAlgebra,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
        out: ValueId,
    },
    Scatter {
        algebra: ReductionAlgebra,
        /// Positional input values carrying flat scatter indices (Position Usage).
        index_inputs: Vec<ValueId>,
        input: ValueId,
        out: ValueId,
    },
}

/// One microkernel invocation inside a [`MicrokernelComposition`]: either a standard elementary
/// call or a domain-specific extension call.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MicrokernelCall<E = ()> {
    Standard(StandardCall),
    Extension {
        scope: Scope,
        /// Input values read by `payload` (Position Usage).
        inputs: Vec<ValueId>,
        /// Output values written by `payload` (Position Usage).
        outputs: Vec<ValueId>,
        payload: E,
    },
}

impl<E> MicrokernelCall<E> {
    /// Extract the [`StandardCall`] when this call is not an `Extension`.
    pub fn into_standard(self) -> Option<StandardCall> {
        match self {
            Self::Standard(call) => Some(call),
            Self::Extension { .. } => None,
        }
    }
}

/// Compile-time tree of microkernel invocations executed over one active region.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MicrokernelComposition<E = ()> {
    /// Execute child compositions sequentially with a scope barrier between consecutive children
    /// (Arrival Usage).
    Sequence(Vec<MicrokernelComposition<E>>),
    /// Invoke one single-task microkernel on its tiles from `TileTable`.
    Call(MicrokernelCall<E>),
}
