//! An attention launch's compile-time decisions.

use crate::kernels::AttentionPartitioning;
use crate::kernels::AttentionRoutineProblem;
use cubecl::tile::launch::{MaskedExtent, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::attention::AttentionMicrokernel;
use cubek_microkernel::attention::{AttentionOperand, AttentionOperands, CacheLines, S};
use cubek_std::Hardware;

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
    pub widths: AttentionOperands<usize>,
    /// How the routine lays out the shared memory its walk holds; `()` for one that holds none.
    pub shared_memory: SM,
    /// Whether packed-query `(B, Q)` tiles are collapsed onto a compact tile axis with in-kernel
    /// routing.
    pub compact_packed_queries: bool,
    /// Vector width (in sum scalars) at which split-keys partial slots are written and read.
    pub slot_width_scalars: usize,
}

impl<M: AttentionMicrokernel, SM> AttentionBlueprint<M, SM> {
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
        mut vectorization: Vectorization<AttentionOperand>,
        shared_memory: SM,
    ) -> Self {
        let order = microkernel.cache_order();
        for operand in AttentionOperand::ALL {
            let alignment = match operand.lines(order) {
                // Bound along `S`, a side is a stride over its buffer.
                CacheLines::AlongKeys => ElemAlignment::ONE,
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
        // query is converted ahead into the workspace (any element change not reading 32-bit words
        // as-is), its buffer holds the served element, so that element's ceiling bounds its width.
        let served_query = microkernel.served(&problem.work_item()).elements.query;
        let query_bound = match served_query != problem.elements.query
            && problem.elements.query.size() != size_of::<u32>()
        {
            true => served_query,
            false => problem.elements.query,
        };
        let widths = problem.elements.map(|operand, _| {
            vectorization.width(operand, |member| {
                let element = match member {
                    AttentionOperand::Query => query_bound,
                    _ => problem.elements.get(member),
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
            devices::h100(),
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
        problem.elements.key = f32;
        problem.elements.value = f32;
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(
            &hw,
            &problem,
            &CubeStagedAttentionRoutineSettings::DEFAULT,
        )
        .expect("f32 cmma should serve an f16 query converted to f32");
        assert!(blueprint.widths.query <= hw.vector_ceiling(f32));
    }
}
