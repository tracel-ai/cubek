use crate::kernels::MatmulPartitioning;
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulOperands,
};
use cubek_std::Hardware;

use crate::kernels::MatmulRoutineProblem;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::layout::stored::{OuterScale, Packing};
use cubek_std::matmul_dimensions::{K, N};

/// What a routine's launch compiles: the microkernel, the partitioning that places its
/// work items, the width each operand binds at, and how the routine lays out shared memory.
///
/// One type for every routine, named per routine by an alias
/// ([`UnitRegistersMatmulRoutineBlueprint`](crate::kernels::UnitRegistersMatmulRoutineBlueprint),
/// [`PlaneShuffleMatmulRoutineBlueprint`](crate::kernels::PlaneShuffleMatmulRoutineBlueprint) and
/// their siblings): what differs between them is the microkernel, and the shared memory only the
/// routine that walks at that level decides. The order each operand binds in is the microkernel's
/// ([`MatmulMicrokernel::orders`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulBlueprint<M, SM = ()> {
    pub microkernel: M,
    pub partitioning: MatmulPartitioning,
    pub widths: MatmulOperands<usize>,
    /// Where each input's outer scales are multiplied in, as `prepare` picked them
    /// ([`MatmulRoutineProblem::outer_scales`]): the binding binds each input so.
    pub outer_scales: MatmulOperands<OuterScale>,
    /// How the routine lays out the shared memory its walk holds; `()` for one that holds none.
    pub shared_memory: SM,
}

impl<M: MatmulMicrokernel, SM> MatmulBlueprint<M, SM> {
    /// `microkernel` placed by `partitioning`, shared memory laid out as `shared_memory`: the
    /// blueprint once its widths are settled.
    ///
    /// To the requirements the routine and its microkernel enqueued in `vectorization`, the binding
    /// adds its own: each operand's buffer alignment in the order the microkernel binds the rhs in,
    /// and the masking of an operand whose innermost bound dimension the tiles overhang. Each
    /// operand then binds at the widest width this device reads its element in that they admit.
    ///
    /// # Errors
    ///
    /// As [`MatmulRoutineProblem::outer_scales`].
    pub fn new(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel: M,
        partitioning: MatmulPartitioning,
        mut vectorization: Vectorization<MatmulOperand>,
        shared_memory: SM,
    ) -> Result<Self, Decline> {
        let outer_scales = problem.outer_scales(microkernel.outer_scale())?;
        let orders = microkernel.orders();
        problem.require_reads(orders, &mut vectorization);
        for operand in MatmulOperand::ALL {
            let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
            if partitioning.overhangs(innermost) {
                vectorization.require(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    innermost,
                ));
            }
        }
        let widths = orders.map(|operand, _| {
            vectorization.width(operand, |operand| {
                hw.vector_ceiling(problem.elements.get(operand))
            })
        });
        Ok(Self {
            microkernel,
            partitioning,
            widths,
            outer_scales,
            shared_memory,
        })
    }
}

impl<M: MatmulMicrokernel> MatmulBlueprint<M> {
    /// `microkernel` placed by `partitioning` for a product against an rhs packed as `rhs` says,
    /// each operand bound at the width the packing reads it at: a vector count of a float element
    /// means nothing for words. In values: the rhs's a whole read, every dimension it spans, the
    /// lhs and the output that read's run along the dimension they share with it, one value across
    /// it. A packed lhs is contracted in those runs too, whole words of it
    /// ([`MatmulView::check_reads`](crate::kernels::MatmulView::check_reads)).
    ///
    /// # Errors
    ///
    /// As [`MatmulRoutineProblem::outer_scales`].
    pub fn packed(
        problem: &MatmulRoutineProblem,
        rhs: &Packing,
        microkernel: M,
        partitioning: MatmulPartitioning,
    ) -> Result<Self, Decline> {
        let outer_scales = problem.outer_scales(microkernel.outer_scale())?;
        let operand = &rhs.operand;
        let lined = operand.lined();
        let along = |dimension| match lined == dimension {
            true => operand.read(dimension),
            false => 1,
        };
        Ok(Self {
            microkernel,
            partitioning,
            widths: MatmulOperands {
                lhs: along(K),
                rhs: operand.read_values(),
                out: along(N),
            },
            outer_scales,
            shared_memory: (),
        })
    }
}
