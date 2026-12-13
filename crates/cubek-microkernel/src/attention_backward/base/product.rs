use super::AttentionBackwardOperand;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{MatmulDim, MatmulOperand, MatmulWorkItem};
use cubecl::cmma::MatrixLayout;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::microkernel::{ArithmeticInstruction, Microkernel, UnitWork};

/// One of a backward microkernel's multiplications as its pass binds it, which restates what its
/// shared microkernel asks of its operands on the operands it binds: the shared microkernel that
/// runs it, and the operand its lhs, its rhs and its product are, `None` for one the walk keeps
/// in registers or a window instead of binding.
#[derive(Debug, Clone)]
pub struct ProductBinder<M> {
    microkernel: M,
    lhs: Option<AttentionBackwardOperand>,
    rhs: Option<AttentionBackwardOperand>,
    out: Option<AttentionBackwardOperand>,
}

impl<M: Microkernel<Operand = MatmulOperand, CubeSpace = ()>> ProductBinder<M> {
    /// `microkernel`'s product, binding `lhs`, `rhs` and `out`.
    pub const fn new(
        microkernel: M,
        lhs: Option<AttentionBackwardOperand>,
        rhs: Option<AttentionBackwardOperand>,
        out: Option<AttentionBackwardOperand>,
    ) -> Self {
        Self {
            microkernel,
            lhs,
            rhs,
            out,
        }
    }

    /// The three multiplications of a walk owned by queries, each bound as it binds them: the
    /// score reads the query and the keys, the gradient against the probabilities the output's
    /// gradient and the values, and the query's gradient the keys, writing the query's gradient.
    pub fn owned_by_queries(score: M, score_gradient: M, query_gradient: M) -> [Self; 3] {
        use AttentionBackwardOperand as Operand;
        [
            Self::new(score, Some(Operand::Query), Some(Operand::Key), None),
            Self::new(
                score_gradient,
                Some(Operand::OutGradient),
                Some(Operand::Value),
                None,
            ),
            Self::new(
                query_gradient,
                None,
                Some(Operand::Key),
                Some(Operand::QueryGradient),
            ),
        ]
    }

    /// The four multiplications of a walk owned by keys, each bound as it binds them: the score
    /// reads the keys and the query, the gradient against the probabilities the values and the
    /// output's gradient, the values' gradient the output's gradient, writing the values'
    /// gradient, and the keys' gradient the query, writing the keys' gradient.
    pub fn owned_by_keys(
        score: M,
        score_gradient: M,
        value_gradient: M,
        key_gradient: M,
    ) -> [Self; 4] {
        use AttentionBackwardOperand as Operand;
        [
            Self::new(score, Some(Operand::Key), Some(Operand::Query), None),
            Self::new(
                score_gradient,
                Some(Operand::Value),
                Some(Operand::OutGradient),
                None,
            ),
            Self::new(
                value_gradient,
                None,
                Some(Operand::OutGradient),
                Some(Operand::ValueGradient),
            ),
            Self::new(
                key_gradient,
                None,
                Some(Operand::Query),
                Some(Operand::KeyGradient),
            ),
        ]
    }

    /// Its shared microkernel's requirements, restated into `vectorization` on the operands the
    /// product binds.
    pub fn bind(&self, vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        let mut shared = Vectorization::new();
        self.microkernel.vectorize(&(), &mut shared);
        vectorization.restate(shared, |operand| self.bound(operand));
    }
}

impl ProductBinder<PlaneFragmentMatmulMicrokernel> {
    /// What draining the product's sum into the operand it binds as its product asks, added to
    /// `vectorization`: the leaf a unit writes along the columns at a time, in the lines the tile
    /// writes it in along the gradient's rows. Nothing for a product it binds no product of.
    pub fn bind_drain(&self, vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        if let Some(operand) = self.out {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: self.microkernel.leaf_extent(MatmulDim::N),
            });
            vectorization.require(
                self.microkernel
                    .cost()
                    .line_requirement(operand, MatrixLayout::RowMajor),
            );
        }
    }
}

impl<M> ProductBinder<M> {
    /// The operand the product binds as its `operand`, if it binds one.
    fn bound(&self, operand: MatmulOperand) -> Option<AttentionBackwardOperand> {
        match operand {
            MatmulOperand::Lhs => self.lhs,
            MatmulOperand::Rhs => self.rhs,
            MatmulOperand::Out => self.out,
        }
    }
}

/// One of the multiplications a backward microkernel's units hold at once: the shared
/// microkernel that runs it and the work item it runs on.
#[derive(Debug, Clone)]
pub struct HeldProduct<M> {
    pub microkernel: M,
    pub item: MatmulWorkItem,
}

impl HeldProduct<UnitRegistersMatmulMicrokernel> {
    /// The work of a unit holding every product's block at once, on the device's vector
    /// arithmetic: their registers added. `None` for no product.
    pub fn unit_work(products: &[Self]) -> Option<UnitWork> {
        products
            .iter()
            .map(|product| UnitWork {
                instruction: ArithmeticInstruction::Vector,
                registers: product.microkernel.registers_per_unit(&product.item),
            })
            .reduce(UnitWork::beside)
    }
}

impl HeldProduct<PlaneFragmentMatmulMicrokernel> {
    /// The work of a unit of a plane `plane_width` units wide holding every product's fragments at
    /// once, on their instruction: their registers added. `None` for no product.
    pub fn plane_work(products: &[Self], plane_width: usize) -> Option<UnitWork> {
        products
            .iter()
            .map(|product| UnitWork {
                instruction: product.microkernel.instruction().arithmetic(),
                registers: product
                    .microkernel
                    .registers_per_unit(&product.item, plane_width),
            })
            .reduce(UnitWork::beside)
    }
}
