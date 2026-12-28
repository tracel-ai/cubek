//! Unified pure stage-binding metadata ([`StageBindMeta`], [`DualContractBindMeta`],
//! [`DualContractOperandBinding`], [`DualContractGradBindMeta`],
//! [`OnlineSoftmaxMergeBindMeta`]) carried on prepared stages and queried through
//! [`PreparedLaunch`](crate::launch::PreparedLaunch) with zero allocation on cache hit.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::kind::Field;
use cubek_microkernel::dual_contract::{CacheOrder, DualContractOperand, DualContractOperands};
use cubek_microkernel::dual_contract_grad::DualContractGradOperands;

use crate::launch::contract_meta::ContractBindMeta;

/// How a dual-contraction operand's buffer is bound for a launch: directly at the element its
/// microkernel reads, as packed `u32` words decoded on stage fill, or as a left-hand operand
/// pre-cast into the caller's workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractOperandBinding {
    /// Bound directly at the element its microkernel reads.
    Plain(ElemType),
    /// Bound as `u32` words holding packed floats of `FloatKind`, decoded as its stage fills.
    PackedWords(FloatKind),
    /// Narrower left-hand operand converted ahead into workspace storage at the served element.
    ConvertedLhs(ElemType),
}

impl DualContractOperandBinding {
    /// Classifies how `operand`, stored in `stored` and read by its microkernel in `served`, is
    /// bound for a launch.
    pub fn of(operand: DualContractOperand, stored: ElemType, served: ElemType) -> Self {
        match (operand, stored) {
            (DualContractOperand::Out, _) => Self::Plain(stored),
            (_, elem) if elem == served => Self::Plain(served),
            (DualContractOperand::Lhs, ElemType::Float(kind))
                if stored.size() == size_of::<u32>() =>
            {
                Self::PackedWords(kind)
            }
            (DualContractOperand::Lhs, _) => Self::ConvertedLhs(served),
            (_, ElemType::Float(kind)) => Self::PackedWords(kind),
            _ => Self::Plain(served),
        }
    }

    /// Returns the number of stored float elements packed into each `u32` word when this operand
    /// binds as [`PackedWords`](Self::PackedWords), or `None` otherwise.
    pub fn packed_word_element_count(self) -> Option<usize> {
        match self {
            Self::PackedWords(
                kind @ (FloatKind::E4M3
                | FloatKind::E5M2
                | FloatKind::UE8M0
                | FloatKind::F16
                | FloatKind::BF16
                | FloatKind::F32),
            ) => Some(Field::of_float(kind).per_word()),
            _ => None,
        }
    }
}

impl DualContractOperandBinding {
    /// Returns the target element type when this operand binds as
    /// [`ConvertedLhs`](Self::ConvertedLhs), or `None` otherwise.
    pub(crate) const fn converted_elem(self) -> Option<ElemType> {
        match self {
            Self::ConvertedLhs(elem) => Some(elem),
            Self::Plain(_) | Self::PackedWords(_) => None,
        }
    }
}

/// Pure binding and scratch metadata settled during preparation of a forward dual-contraction
/// stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractBindMeta {
    /// Settled vector widths (in elements) for `[lhs, rhs0, rhs1, out]`.
    pub widths: DualContractOperands<usize>,
    /// Physical binding classification for each operand (`Plain`, `PackedWords`, or
    /// `ConvertedLhs`).
    pub bindings: DualContractOperands<DualContractOperandBinding>,
    /// Effective element read/written by the microkernel for each operand.
    pub served_elements: DualContractOperands<ElemType>,
    /// Kernel element types `[EA, EL, ER, E]` crossed into `LaunchOperands::elements`.
    pub kernel_elements: [ElemType; 4],
    /// Memory layout order in which `rhs0` and `rhs1` are bound (`AsStored` or `AlongSteps`).
    pub cache_order: CacheOrder,
    /// Whether ragged `(batch, row_block)` tiles are compacted onto a single grid axis routed via
    /// cumulative run ends.
    pub compact_packed_queries: bool,
    /// Number of rows covered by one cube's box (`seq_q` of the microkernel).
    pub box_row_count: usize,
    /// Number of partial-state slots per row (`1` for unit/cube, split count for hypercube).
    pub split_count: usize,
    /// Vector width (in sum scalars) at which partial-output slots are read and written.
    pub slot_width_scalars: usize,
    /// Whether this stage writes partial slots requiring a follow-up `OnlineSoftmaxMerge` launch.
    pub needs_second_launch_merge: bool,
    /// Whether this stage requires zero-initialized `u32` atomic arrival counters.
    pub needs_arrivals: bool,
    /// Byte offsets `[out_start, max_start, sum_start, end]` carving partial regions inside the
    /// caller's partials buffer (`[0; 4]` when no partial slots are used).
    pub partial_starts_bytes: [u64; 4],
    /// Required arrival-counter buffer size in bytes (`0` when `!needs_arrivals`).
    pub arrivals_bytes: u64,
    /// Target element type when `bindings.lhs` is [`DualContractOperandBinding::ConvertedLhs`].
    pub converted_lhs_elem: Option<ElemType>,
}

/// Pure binding metadata settled during preparation of a recomputed-probability adjoint
/// dual-contraction stage (`RowGrad`, `ColGrad`, or `JointGrad`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractGradBindMeta {
    /// Settled vector widths (in elements) for every adjoint operand, with atomic-accumulated
    /// outputs already capped to the `f32` vector ceiling.
    pub widths: DualContractGradOperands<usize>,
    /// Kernel element types `[EA, EL, ER, E]` crossed into `LaunchOperands::elements`.
    pub kernel_elements: [ElemType; 4],
    /// Whether `dRhs0` and `dRhs1` accumulate into `f32` atomic outputs (group heads split apart).
    pub atomic_kv: bool,
    /// Whether `dLhs` accumulates into an `f32` atomic output (hypercube joint gradient).
    pub atomic_q: bool,
    /// Row-axis tile extent covered by one owner (used to size downstream copy-cast stages).
    pub row_block_count: usize,
    /// Step-axis tile extent covered by one owner (used to size downstream copy-cast stages).
    pub step_block_count: usize,
}

/// Pure binding metadata settled during preparation of a plane-scope online-softmax partial-state
/// merge stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OnlineSoftmaxMergeBindMeta {
    /// Settled vector width (in sum scalars) for reading `slot_out`.
    pub slot_width_scalars: usize,
    /// Settled vector width (in output elements) for writing `out`.
    pub out_width_scalars: usize,
    /// Number of split slots merged per row.
    pub split_count: usize,
    /// Kernel element types `[EA, EL, ER, E]` crossed into `LaunchOperands::elements`.
    pub kernel_elements: [ElemType; 4],
}

/// Unified per-stage runtime binding metadata carried on a prepared launch and queried via
/// [`PreparedLaunch`](crate::launch::PreparedLaunch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageBindMeta {
    /// Settled metadata for a tiled matrix-multiplication contraction stage.
    Contract(Box<ContractBindMeta>),
    /// Settled metadata for a forward streaming dual-contraction stage.
    DualContract(Box<DualContractBindMeta>),
    /// Settled metadata for an adjoint dual-contraction gradient stage.
    DualContractGrad(Box<DualContractGradBindMeta>),
    /// Settled metadata for a plane-scope online-softmax partial-state merge stage.
    OnlineSoftmaxMerge(OnlineSoftmaxMergeBindMeta),
}
