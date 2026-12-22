use super::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::attention::{Q, S};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{MatmulDim, MatmulOperand, MatmulWorkItem};
use cubecl::cmma::MatrixLayout;
use cubecl::ir::ElemType;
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
        let Some(operand) = self.out else {
            return;
        };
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

impl<M> HeldProduct<M> {
    /// The three multiplications of a walk owned by queries on `item`, the query's gradient
    /// summed at `written`: the score, the gradient against the probabilities and the query's
    /// gradient.
    pub fn owned_by_queries(
        item: &AttentionBackwardWorkItem,
        written: ElemType,
        score: M,
        score_gradient: M,
        query_gradient: M,
    ) -> [Self; 3] {
        [
            (score, item.score(Q)),
            (score_gradient, item.score_gradient(Q)),
            (query_gradient, item.query_gradient(written)),
        ]
        .map(|(microkernel, item)| Self { microkernel, item })
    }

    /// The four multiplications of a walk owned by keys on `item`, the values' and the keys'
    /// gradients summed at `written`: the score, the gradient against the probabilities, the
    /// values' gradient and the keys' gradient.
    pub fn owned_by_keys(
        item: &AttentionBackwardWorkItem,
        written: ElemType,
        score: M,
        score_gradient: M,
        value_gradient: M,
        key_gradient: M,
    ) -> [Self; 4] {
        [
            (score, item.score(S)),
            (score_gradient, item.score_gradient(S)),
            (value_gradient, item.value_gradient(written)),
            (key_gradient, item.key_gradient(written)),
        ]
        .map(|(microkernel, item)| Self { microkernel, item })
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::plane::ScoreHolder;
    use crate::matmul::plane::{PlaneFragmentGrid, PlaneFragmentMatmulMicrokernelSettings};
    use AttentionBackwardOperand as Operand;
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// The widest line any operand is asked at.
    const WIDEST: usize = 64;

    /// The query's gradient's plane on an H100 offering the fragment API's `f16` `16 × 16 × 16`,
    /// summed in `f32`, over a head dim of 16.
    fn query_gradient() -> PlaneFragmentMatmulMicrokernel {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        };
        let hw = devices::offering_cmma(devices::bare_h100(), [shape]);
        let item = AttentionBackwardWorkItem {
            element: F16,
            sum: F32,
            group: 1,
            head_dim: 16,
            val_dim: 16,
        }
        .score(Q);
        let grid = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let [queries, keys] = PlaneFragmentGrid::from(grid)
            .unit_tile(&hw, &item)
            .expect("NVIDIA tiles the product");
        ScoreHolder::Window
            .sum_plane(&hw, &item, grid, [queries, keys, 16])
            .expect("NVIDIA runs the product's plane")
    }

    /// A product binding no operand as its product asks nothing of its drain.
    #[test]
    fn a_product_binding_no_product_drains_nothing() {
        let binder = ProductBinder::new(
            query_gradient(),
            Some(Operand::Query),
            Some(Operand::Key),
            None,
        );
        let mut vectorization = Vectorization::new();
        binder.bind_drain(&mut vectorization);
        assert_eq!(vectorization, Vectorization::new());
    }

    /// A product binding the query's gradient drains a whole count of its lines into each leaf a
    /// unit writes, and asks nothing of the operands it reads.
    #[test]
    fn a_bound_product_drains_whole_lines_of_its_leaf() {
        let product = query_gradient();
        let binder = ProductBinder::new(
            product,
            None,
            Some(Operand::Key),
            Some(Operand::QueryGradient),
        );
        let mut vectorization = Vectorization::new();
        binder.bind_drain(&mut vectorization);
        let written = vectorization.width(Operand::QueryGradient, |_| WIDEST);
        assert!(product.leaf_extent(MatmulDim::N).is_multiple_of(written));
        assert!(written < WIDEST);
        assert_eq!(vectorization.width(Operand::Key, |_| WIDEST), WIDEST);
    }
}
