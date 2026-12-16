//! Compile-time microkernel composition tree ([`MicrokernelComposition`]) carried inside a
//! [`Blueprint`](crate::plan::Blueprint).

use cubecl::tile::{Dimension, Semiring};
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::microkernel::Residency;
use cubek_std::scope::Scope;

use crate::problem::ValueId;

/// Selection of which single-task microkernel family implements one elementary node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MicrokernelCall<E = ()> {
    /// Bilinear contraction (`Contract`) via `UnitRegisters`, `PlaneShuffle`, or `PlaneFragment`.
    Contract {
        variant: ContractMicrokernelKind,
        semiring: Semiring,
        dims: Vec<Dimension>,
        lhs: ValueId,
        rhs: ValueId,
        out: ValueId,
    },
    /// Pointwise expression map (`Map`) at `scope`.
    Map {
        scope: Scope,
        inputs: Vec<ValueId>,
        expr: ExprTree,
        out: ValueId,
    },
    /// Associative reduction (`Reduce`) at `scope` under `algebra`.
    Reduce {
        scope: Scope,
        algebra: ReductionAlgebra,
        dims: Vec<Dimension>,
        input: ValueId,
        auxiliary: Option<ValueId>,
        out: ValueId,
    },
    /// Prefix scan (`Scan`) at `scope` under `algebra`.
    Scan {
        scope: Scope,
        algebra: ReductionAlgebra,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
        out: ValueId,
    },
    /// Indexed push-combine (`Scatter`) at `scope` under `algebra`.
    Scatter {
        scope: Scope,
        algebra: ReductionAlgebra,
        index: ExprTree,
        index_inputs: Vec<ValueId>,
        input: ValueId,
        out: ValueId,
    },
    /// Domain-specific transform delegated to a custom `MicrokernelSet`.
    Extension {
        scope: Scope,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        payload: E,
    },
}

/// Concrete contraction microkernel algorithm in `cubek-microkernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContractMicrokernelKind {
    UnitRegisters,
    PlaneShuffle,
    PlaneFragment,
}

/// Compile-time tree of microkernel invocations and the tiles passed between them.
///
/// Kept intentionally minimal to three structural variants so device expansion stays flat and
/// compiles with zero runtime dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MicrokernelComposition<E = ()> {
    /// Walk `dim` region-by-region, executing `body` on each region.
    Walk {
        dim: Dimension,
        body: Box<MicrokernelComposition<E>>,
    },
    /// Execute child compositions sequentially with optional edge residency transitions.
    Sequence {
        children: Vec<MicrokernelComposition<E>>,
        edge_residencies: Vec<(ValueId, Residency)>,
    },
    /// Invoke one single-task microkernel on its tiles from `TileTable`.
    Call(MicrokernelCall<E>),
}
