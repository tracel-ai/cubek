//! An attention launch's compile-time decisions.

use crate::kernels::AttentionPartitioning;
use crate::kernels::AttentionRoutineProblem;
use cubecl::tile::launch::{MaskedExtent, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::attention::AttentionMicrokernel;
use cubek_microkernel::attention::{AttentionOperand, AttentionOperands, CacheLines, S};
use cubek_std::Hardware;

/// What a plane shuffle rests on: it lines every operand alike, at the query's width.
pub(crate) const PLANE_SHUFFLE_ONE_WIDTH: &str =
    "the plane shuffle's operands should share one width";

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
    /// Whether packed-query `(B, Q)` tiles are collapsed onto `CUBE_POS_X` with in-kernel routing.
    pub compact_packed_queries: bool,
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
            if innermost == S {
                // The keys are read up to the attended length, known only at run time.
                vectorization.require(VectorRequirement::Masked {
                    operand,
                    extent: MaskedExtent::Unknown,
                });
            } else if partitioning.overhangs(innermost) {
                vectorization.require(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    innermost,
                ));
            }
        }
        // An operand lined with others takes the narrowest width any of them reads at, each at
        // its own element: `e4m3` keys lined with `f16` values bind at the values' width.
        let widths = problem.elements.map(|operand, _| {
            vectorization.width(operand, |member| {
                hw.vector_ceiling(problem.elements.get(member))
            })
        });
        Self {
            microkernel,
            partitioning,
            widths,
            shared_memory,
            compact_packed_queries: false,
        }
    }

    /// Marks whether this launch uses the compact packed-query cube grid.
    pub fn with_compact_packed_queries(mut self, compact: bool) -> Self {
        self.compact_packed_queries = compact;
        self
    }
}
