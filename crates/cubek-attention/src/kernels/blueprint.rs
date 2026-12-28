//! An attention launch's compile-time decisions.

use crate::kernels::AttentionPartitioning;
use crate::kernels::AttentionRoutineProblem;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{MaskedExtent, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::dual_contract::DualContractMicrokernel;
use cubek_microkernel::dual_contract::{CacheLines, DualContractOperand, DualContractOperands, S};
use cubek_std::Hardware;

/// How an attention operand's buffer is bound for a launch: at the element it is read in, as `u32`
/// words of packed float fields decoded on stage fill, or as a query converted ahead into the
/// workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandBinding {
    /// Bound directly at the element its microkernel reads.
    Plain(ElemType),
    /// Bound as `u32` words holding packed floats of `FloatKind`, decoded as its stage fills.
    PackedWords(FloatKind),
    /// A narrower query converted ahead into the workspace at the served element.
    ConvertedQuery(ElemType),
}

impl OperandBinding {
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
            (DualContractOperand::Lhs, _) => Self::ConvertedQuery(served),
            (_, ElemType::Float(kind)) => Self::PackedWords(kind),
            _ => Self::Plain(served),
        }
    }

    /// The number of stored float elements packed into each `u32` word when this operand binds as
    /// [`PackedWords`](Self::PackedWords), or `None` otherwise (including float kinds that
    /// [`Field::of_float`] cannot pack into a `u32`).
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

/// What a launch of this kind compiles: the microkernel, the partitioning that places its work
/// items, the width each operand binds at, and how the routine lays out shared memory.
///
/// One type for every routine of this kind, named per routine by an alias: what differs between
/// them is the microkernel, and the shared memory only the routine that walks at that level
/// decides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBlueprint<M, SM = ()> {
    pub microkernel: M,
    pub partitioning: AttentionPartitioning,
    pub widths: DualContractOperands<usize>,
    /// How the routine lays out the shared memory its walk holds; `()` for one that holds none.
    pub shared_memory: SM,
    /// Whether packed-query `(B, Q)` tiles are collapsed onto a compact tile axis with in-kernel
    /// routing.
    pub compact_packed_queries: bool,
    /// Vector width (in sum scalars) at which split-keys partial slots are written and read.
    pub slot_width_scalars: usize,
}

impl<M: DualContractMicrokernel, SM> AttentionBlueprint<M, SM> {
    /// `microkernel` placed by `partitioning`, shared memory laid out as `shared_memory`: the
    /// blueprint once its widths are settled.
    ///
    /// To the requirements the routine and its microkernel enqueued in `vectorization`, the binding
    /// adds its own: each operand's buffer alignment, where its view starts, and the masking of an
    /// operand whose innermost bound dimension the tiles overhang. The keys and values are read no
    /// further than the attended keys, a length only the kernel knows, so an operand lined along
    /// `S` is read one element at a time. Each operand then binds at the widest width this device
    /// reads its element in that they admit.
    pub fn new(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        microkernel: M,
        partitioning: AttentionPartitioning,
        mut vectorization: Vectorization<DualContractOperand>,
        shared_memory: SM,
    ) -> Self {
        let order = microkernel.cache_order();
        for operand in DualContractOperand::ALL {
            let alignment = match operand.lines(order) {
                // Bound along `S`, a side is a stride over its buffer.
                CacheLines::AlongSteps => ElemAlignment::ONE,
                CacheLines::AsStored => problem.elem_alignments.get(operand),
            };
            vectorization.require(VectorRequirement::Aligned { operand, alignment });
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::at_start(
                    problem.start_bytes.get(operand),
                    problem.elements.get(operand).size(),
                ),
            });
            let innermost = operand.innermost(order);
            let edge = match (innermost == S, partitioning.overhangs(innermost)) {
                // The keys are read up to the attended length, known only at run time.
                (true, _) => Some(VectorRequirement::Masked {
                    operand,
                    extent: MaskedExtent::Unknown,
                }),
                (false, true) => Some(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    innermost,
                )),
                (false, false) => None,
            };
            if let Some(edge) = edge {
                vectorization.require(edge);
            }
        }
        // An operand lined with others takes the narrowest width any of them reads at, each at
        // its own element: `e4m3` keys lined with `f16` values bind at the values' width. When a
        // query is converted ahead into the workspace, its buffer holds the served element, so
        // that element's ceiling bounds its width.
        let served = microkernel.served(&problem.work_item()).elements;
        let widths = problem.elements.map(|operand, _| {
            vectorization.width(operand, |member| {
                let stored = problem.elements.get(member);
                let element = match OperandBinding::of(member, stored, served.get(member)) {
                    OperandBinding::ConvertedQuery(target) => target,
                    OperandBinding::Plain(_) | OperandBinding::PackedWords(_) => stored,
                };
                hw.vector_ceiling(element)
            })
        });
        Self {
            microkernel,
            partitioning,
            widths,
            shared_memory,
            compact_packed_queries: false,
            slot_width_scalars: 1,
        }
    }

    /// This blueprint with its split-keys partial slots accessed at `slot_width_scalars` sum
    /// scalars per vector.
    ///
    /// # Assumptions
    ///
    /// - `slot_width_scalars` is a power of two that divides the per-plane value dimension and
    ///   does not exceed the device's vector ceiling for the sum element.
    ///
    /// # Guarantees
    ///
    /// - Returns this blueprint with `slot_width_scalars` updated and all other fields unchanged.
    pub fn with_slot_width(self, slot_width_scalars: usize) -> Self {
        Self {
            slot_width_scalars,
            ..self
        }
    }

    /// Whether every word-packed float operand of `problem` settled on a positive vector width
    /// covering a whole number of 32-bit words.
    pub fn admits_word_bindings(&self, problem: &AttentionRoutineProblem) -> bool {
        let served = self.microkernel.served(&problem.work_item()).elements;
        DualContractOperand::ALL.into_iter().all(|operand| {
            let kind =
                OperandBinding::of(operand, problem.elements.get(operand), served.get(operand));
            let width = self.widths.get(operand);
            match kind {
                OperandBinding::PackedWords(_) => kind
                    .packed_word_element_count()
                    .is_some_and(|per_word| width >= per_word && width.is_multiple_of(per_word)),
                OperandBinding::Plain(_) | OperandBinding::ConvertedQuery(_) => true,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::{
        AttentionRoutineProblem, CubeStagedAttentionRoutine, CubeStagedAttentionRoutineSettings,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::routine::Routine;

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
        let mut problem = AttentionRoutineProblem::dense((1, 4, 1), (32, 64), (128, 128), f16);
        problem.elements.rhs0 = f32;
        problem.elements.rhs1 = f32;
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(
            &hw,
            &problem,
            &CubeStagedAttentionRoutineSettings::DEFAULT,
        )
        .expect("f32 cmma should serve an f16 query converted to f32");
        assert!(blueprint.widths.lhs <= hw.vector_ceiling(f32));
    }

    /// `OperandBinding::of` separates direct bindings, `u32` word-packed cache sides and
    /// word-sized queries, and workspace-converted narrow queries.
    #[test]
    fn operand_binding_kind_classifies_plain_packed_and_converted() {
        use super::OperandBinding;
        use cubek_microkernel::dual_contract::DualContractOperand;

        let f16 = ElemType::Float(FloatKind::F16);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32 = ElemType::Float(FloatKind::F32);
        let tf32 = ElemType::Float(FloatKind::TF32);

        assert_eq!(
            OperandBinding::of(DualContractOperand::Out, f16, bf16),
            OperandBinding::Plain(f16)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Rhs0, bf16, bf16),
            OperandBinding::Plain(bf16)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Lhs, f16, e4m3),
            OperandBinding::ConvertedQuery(e4m3)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Lhs, f32, tf32),
            OperandBinding::PackedWords(FloatKind::F32)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Rhs0, e4m3, bf16),
            OperandBinding::PackedWords(FloatKind::E4M3)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Rhs1, e4m3, bf16).packed_word_element_count(),
            Some(4)
        );
        assert_eq!(
            OperandBinding::of(DualContractOperand::Rhs0, f32, tf32).packed_word_element_count(),
            Some(1)
        );
        assert_eq!(
            OperandBinding::Plain(bf16).packed_word_element_count(),
            None
        );
        assert_eq!(
            OperandBinding::PackedWords(FloatKind::F64).packed_word_element_count(),
            None
        );
        assert_eq!(
            OperandBinding::PackedWords(FloatKind::TF32).packed_word_element_count(),
            None
        );
        assert_eq!(
            OperandBinding::ConvertedQuery(e4m3).packed_word_element_count(),
            None
        );
    }
}
