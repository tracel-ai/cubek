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
    /// Settled vector widths (in elements) for `[lhs, rhs0, rhs1, out]`: of a codebook-packed
    /// `rhs0` and `rhs1`, the values one load of their words holds.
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

#[cfg(test)]
mod tests {
    use super::DualContractOperandBinding;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubecl::tile::{Semiring, Space};
    use cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings;
    use cubek_microkernel::dual_contract::{B, D, DV, DualContractOperand, G, KV, Q, S};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::tensor::Placement;

    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, CubeDualContractSettings, DualContractRowOrder, ScopeSettings,
    };

    /// `DualContractOperandBinding::of` separates direct bindings, `u32` word-packed cache sides
    /// and word-sized queries, and workspace-converted narrow queries.
    #[test]
    fn operand_binding_kind_classifies_plain_packed_and_converted() {
        let f16 = ElemType::Float(FloatKind::F16);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32 = ElemType::Float(FloatKind::F32);
        let tf32 = ElemType::Float(FloatKind::TF32);

        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Out, f16, bf16),
            DualContractOperandBinding::Plain(f16)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Rhs0, bf16, bf16),
            DualContractOperandBinding::Plain(bf16)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Lhs, f16, e4m3),
            DualContractOperandBinding::ConvertedLhs(e4m3)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Lhs, f32, tf32),
            DualContractOperandBinding::PackedWords(FloatKind::F32)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Rhs0, e4m3, bf16),
            DualContractOperandBinding::PackedWords(FloatKind::E4M3)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Rhs1, e4m3, bf16)
                .packed_word_element_count(),
            Some(4)
        );
        assert_eq!(
            DualContractOperandBinding::of(DualContractOperand::Rhs0, f32, tf32)
                .packed_word_element_count(),
            Some(1)
        );
        assert_eq!(
            DualContractOperandBinding::Plain(bf16).packed_word_element_count(),
            None
        );
        assert_eq!(
            DualContractOperandBinding::PackedWords(FloatKind::F64).packed_word_element_count(),
            None
        );
        assert_eq!(
            DualContractOperandBinding::PackedWords(FloatKind::TF32).packed_word_element_count(),
            None
        );
        assert_eq!(
            DualContractOperandBinding::ConvertedLhs(e4m3).packed_word_element_count(),
            None
        );
    }

    /// When a routine widens `f16` queries ahead to `f32`, the query's line width stays within
    /// `f32`'s vector ceiling rather than `f16`'s wider one.
    #[test]
    fn a_widened_query_stays_within_the_served_elements_ceiling() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: f32,
                b_type: f32,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 4),
            (Q, 32),
            (S, 64),
            (D, 128),
            (DV, 128),
        ]));
        let q = pc.input(&[B, KV, G, Q, D]);
        let k = pc.input(&[B, KV, S, D]);
        let v = pc.input(&[B, KV, S, DV]);
        let scale = pc.scalar();
        let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = pc.map(MapOp::Mul, &[raw_scores, scale]);
        let probs = pc.reduce_into(
            scaled,
            Algebra::OnlineSoftmax,
            &[S],
            &[B, KV, G, Q, S],
            None,
        );
        let out = pc.contract(probs, v, Semiring::SumProd, &[S]);
        pc.output(out);
        let place = Placement {
            elem_alignment: ElemAlignment::dense_rows(128),
            start_bytes: 0,
        };
        let bindings = [
            OperandBindingSpec::plain(q, f16)
                .with_inner_dim(D)
                .with_placement(place),
            OperandBindingSpec::plain(k, f32)
                .with_inner_dim(D)
                .with_placement(place),
            OperandBindingSpec::plain(v, f32)
                .with_inner_dim(DV)
                .with_placement(place),
            OperandBindingSpec::plain(out, f16)
                .with_inner_dim(DV)
                .with_placement(place),
        ];
        let stage = ExecutionPlan::plan(&hw, pc, &bindings)
            .expect("plan compiles")
            .stages()[0]
            .clone();
        let settings = CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            }),
            ..CubeCompositionSettings::DEFAULT
        };
        let prepared = StagePreparer::new()
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Cube(settings),
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("f32 cmma should serve an f16 query converted to f32");
        let launch = PreparedLaunch::from_stage(prepared);
        let meta = launch.dual_contract_meta().expect("dual contract meta");
        assert_eq!(meta.converted_lhs_elem, Some(f32));
        assert!(meta.widths.lhs <= hw.vector_ceiling(f32));
    }
}
