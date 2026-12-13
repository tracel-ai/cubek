use super::AttentionBackwardOperand;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{MatmulDim, MatmulOperand, MatmulWorkItem};
use cubecl::cmma::MatrixLayout;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::microkernel::{ArithmeticInstruction, Microkernel, UnitWork};

/// One of a backward microkernel's multiplications as its pass binds it: the shared microkernel
/// that runs it, and the operand its lhs, its rhs and its product are, `None` for one the walk
/// keeps in registers or a window instead of binding.
#[derive(Debug, Clone)]
pub struct BoundProduct<M> {
    pub microkernel: M,
    pub lhs: Option<AttentionBackwardOperand>,
    pub rhs: Option<AttentionBackwardOperand>,
    pub out: Option<AttentionBackwardOperand>,
}

impl<M: Microkernel<Operand = MatmulOperand, CubeSpace = ()>> BoundProduct<M> {
    /// Every product's shared microkernel's requirements, each restated on the operands its
    /// product binds.
    pub fn requirements(products: &[Self]) -> Vectorization<AttentionBackwardOperand> {
        let mut restated = Vectorization::new();
        for product in products {
            let mut shared = Vectorization::new();
            product.microkernel.vectorize(&(), &mut shared);
            restated.restate(shared, |operand| product.bound(operand));
        }
        restated
    }

    /// The operand the product binds as its `operand`, if it binds one.
    pub fn bound(&self, operand: MatmulOperand) -> Option<AttentionBackwardOperand> {
        match operand {
            MatmulOperand::Lhs => self.lhs,
            MatmulOperand::Rhs => self.rhs,
            MatmulOperand::Out => self.out,
        }
    }
}

impl BoundProduct<PlaneFragmentMatmulMicrokernel> {
    /// What draining the product's sum into the operand it binds as its product asks: the leaf a
    /// unit writes along the columns at a time, in the lines the tile writes it in along the
    /// gradient's rows. Nothing for a product it binds no product of.
    pub fn drain_requirements(&self) -> Vectorization<AttentionBackwardOperand> {
        let mut drain = Vectorization::new();
        if let Some(operand) = self.out {
            drain.require(VectorRequirement::Access {
                operand,
                elements: self.microkernel.leaf_extent(MatmulDim::N),
            });
            drain.require(
                self.microkernel
                    .cost()
                    .line_requirement(operand, MatrixLayout::RowMajor),
            );
        }
        drain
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
