use super::{ConvPartitioning, ConvProblem, ConvRoles, ConvStaging};
use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, MaskedExtent, VectorRequirement, Vectorization};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};

/// What every launch of a convolution compiles besides its microkernel: the partitioning that
/// places it, the width each operand binds at and the dimensions and elements its kernel takes as
/// comptime arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvPlacement {
    pub partitioning: ConvPartitioning,
    pub widths: MatmulOperands<usize>,
    /// Whether the output is masked whatever its extent ([`ConvStaging::Masked`]).
    pub masks_out: bool,
    /// Whether both inputs are bound as the words a stage's fill converts them from.
    pub converts_inputs: bool,
    /// The dimensions the bias is bound by ([`ConvRoles::bias_dimensions`]), read by position in
    /// the kernel's order.
    pub bias: Vec<Dimension>,
    /// The sum, the input and the output element ([`ConvProblem::kernel_elements`]).
    pub elements: [ElemType; 3],
}

impl ConvPlacement {
    /// `partitioning` over `problem`, whose roles are `roles`, and the grid that spawns it with the
    /// resources `cube` asks of each cube. Each operand `staging` names binds at the widest width
    /// this device reads its element in that `vectorization` admits.
    ///
    /// # Errors
    ///
    /// A cube or a grid the device does not spawn, or one holding more shared memory than it gives.
    pub fn new(
        hw: &Hardware,
        problem: &ConvProblem,
        roles: &ConvRoles,
        partitioning: ConvPartitioning,
        vectorization: Vectorization<MatmulOperand>,
        staging: ConvStaging,
        cube: CubeResources,
    ) -> Result<(Self, Grid), Decline> {
        let widths = Self::widths(
            hw,
            problem,
            roles,
            &partitioning,
            vectorization,
            staging.operands(),
        );
        let grid = Grid::new(hw, partitioning.tile_partitioning(), cube)?;
        let placement = Self {
            partitioning,
            widths,
            masks_out: staging.masks_out(),
            converts_inputs: problem.converted.is_some() && staging != ConvStaging::Direct,
            bias: roles.bias_dimensions(),
            elements: problem.kernel_elements(),
        };
        Ok((placement, grid))
    }
}

impl ConvPlacement {
    /// To the requirements the routine enqueued in `vectorization`, the binding adds its own for
    /// each of `operands`: its buffer's alignment and where its view starts, and the masking of an
    /// innermost run the tiles overhang. Each then binds at the widest width this device reads its
    /// element in that they admit; an operand not listed binds one element wide.
    fn widths(
        hw: &Hardware,
        problem: &ConvProblem,
        roles: &ConvRoles,
        partitioning: &ConvPartitioning,
        mut vectorization: Vectorization<MatmulOperand>,
        operands: &[MatmulOperand],
    ) -> MatmulOperands<usize> {
        for &operand in operands {
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: problem.alignments.get(operand),
            });
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: problem.start_alignment(operand),
            });
            let innermost = roles.inner.get(operand);
            if partitioning.overhangs(innermost) {
                vectorization.require(Self::masked(problem, partitioning, operand, innermost));
            }
        }
        let ceiling = |operand| hw.vector_ceiling(problem.elements.get(operand));
        let width = |operand| match operands.contains(&operand) {
            true => vectorization.width(operand, |_| ceiling(operand)),
            false => 1,
        };
        MatmulOperands {
            lhs: width(MatmulOperand::Lhs),
            rhs: width(MatmulOperand::Rhs),
            out: width(MatmulOperand::Out),
        }
    }

    /// Where a read can fall before the gathered operand's start (padding, or the data backward's
    /// taps), its vectors cannot be tested a vector at a time at an edge a tile overhangs: it is
    /// read one element wide there.
    fn masked(
        problem: &ConvProblem,
        partitioning: &ConvPartitioning,
        operand: MatmulOperand,
        innermost: Dimension,
    ) -> VectorRequirement<MatmulOperand> {
        use MatmulOperand::{Lhs, Out, Rhs};
        let space = partitioning.space();
        match (operand, problem.underflows()) {
            (Lhs, true) => VectorRequirement::Masked {
                operand,
                extent: MaskedExtent::Unknown,
            },
            (Lhs, false) | (Rhs | Out, _) => VectorRequirement::masked(operand, space, innermost),
        }
    }
}
