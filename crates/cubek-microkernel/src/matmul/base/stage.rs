use crate::matmul::{
    MatmulDim, MatmulDimensions, MatmulOperand, MatmulOperands, MatmulRead, MatmulWorkItem,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::QuantValue;
use cubecl::tile::launch::{CopyEngine, MoveFill, VectorRequirement};
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{Dimension, Space, StageStorage};
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;

use cubek_std::matmul_dimensions::{K, M, N, S, blocked};
use cubek_std::microkernel::StagedOperand;
use cubek_std::{Hardware, value_element};

/// The box one step of a walk through `K` stages of its operands: a cube's, or a plane's own.
///
/// # Assumptions
///
/// - `space` holds every dimension `dimensions` names, and so does every cube's space its
///   functions take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulStage {
    /// The box, over the dimensions the product's dimensions lie along and those beside them.
    pub space: Space,
    /// The dimensions the product's dimensions lie along in `space`.
    pub dimensions: MatmulDimensions,
}

impl MatmulStage {
    /// Whether `packing`'s raw codes match `stage` (an 8-bit float format), so the fill stages
    /// raw codes unscaled beside the block scales and contraction applies each block's scale to
    /// its partial sum instead of rounding the staged codes.
    pub(crate) fn scales_in_contraction(packing: Packing, stage: ElemType) -> bool {
        matches!(
            (packing.scheme.value, stage),
            (QuantValue::E4M3, ElemType::Float(FloatKind::E4M3))
                | (QuantValue::E5M2, ElemType::Float(FloatKind::E5M2))
        )
    }

    /// The box `space`, the product's dimensions along `dimensions`.
    pub fn new(space: Space, dimensions: MatmulDimensions) -> Self {
        Self { space, dimensions }
    }

    /// The box as a space, for what the tile engine reads of it.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// The box's extent along `dimension`.
    ///
    /// # Panics
    ///
    /// On a dimension the box does not hold.
    pub fn extent(&self, dimension: Dimension) -> usize {
        self.space.extent(dimension)
    }

    /// The part of the box `operand` stages, its dimensions in the order `orders` binds it in.
    ///
    /// # Panics
    ///
    /// On a box missing a dimension the product names along `dimensions`.
    pub fn operand_space(
        &self,
        operand: MatmulOperand,
        orders: MatmulOperands<BindingOrder>,
    ) -> Space {
        let [outer, inner] = operand.dims();
        let dims = match orders.get(operand) {
            BindingOrder::Stated => [outer, inner],
            BindingOrder::InBufferOrder => [inner, outer],
        };
        self.space
            .subspace(&dims.map(|dim| self.dimensions.of(dim)))
    }

    /// Elements of `operand` a stage holds consecutively, bound in the order `orders` says: the
    /// stage's extent along the dimension the operand is bound innermost along.
    ///
    /// # Panics
    ///
    /// On a box missing a dimension the product names along `dimensions`.
    pub fn run(&self, operand: MatmulOperand, orders: MatmulOperands<BindingOrder>) -> usize {
        self.extent(self.dimensions.of(orders.innermost(operand)))
    }

    /// The reads a ring makes of the tiles of the operands it stages, `staged`, a stage at a
    /// time, bound in the order `orders` says.
    ///
    /// # Guarantees
    ///
    /// - One access per staged operand, a stretch of the stage's extent along the operand's
    ///   contiguous dimension.
    pub fn runs(
        &self,
        staged: StagedOperands,
        orders: MatmulOperands<BindingOrder>,
    ) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> + '_ {
        MatmulOperand::staged(staged).map(move |operand| VectorRequirement::Access {
            operand,
            elements: self.run(operand, orders),
        })
    }

    /// Elements of `operand` a plane reads contiguously over a cube's whole walk of the space
    /// `cube_space`, bound in the order `orders` says: the whole of `K` a cube walks for an operand
    /// bound innermost along it, whose stages continue each other's rows, and one stage's extent
    /// otherwise, each across every block a block split cuts it into.
    ///
    /// # Panics
    ///
    /// On a space missing a dimension the product names along `dimensions`.
    pub fn walk_run(
        &self,
        cube_space: &Space,
        operand: MatmulOperand,
        orders: MatmulOperands<BindingOrder>,
    ) -> usize {
        match orders.innermost(operand) {
            MatmulDim::K => Self::spanned(cube_space, self.dimensions.k),
            dim => Self::spanned(&self.space, self.dimensions.of(dim)),
        }
    }

    /// The boxes of one stage of the operands `staged` names, each stored in its own element of
    /// `elements` and bound in the order `orders` says, for a fill that reads them as `reads` say.
    /// An operand it reads at another element is decoded on its way into the stage where `packings`
    /// says it is a packed input, its block scales bound as words or a scale alone, which the tile
    /// DSL's register fetch holds either way, a word each; one that is not packed (rounded to tf32,
    /// read at another float) is converted.
    pub fn operands(
        &self,
        staged: StagedOperands,
        elements: MatmulOperands<ElemType>,
        orders: MatmulOperands<BindingOrder>,
        reads: MatmulOperands<MatmulRead>,
        packings: MatmulOperands<Option<Packing>>,
    ) -> Vec<StagedOperand> {
        let held = MatmulOperand::staged(staged).map(|operand| {
            let space = self
                .space
                .subspace(&operand.dims().map(|dim| self.dimensions.of(dim)));
            let innermost = self.dimensions.of(orders.innermost(operand));
            match (reads.get(operand).staged(), packings.get(operand)) {
                (Some(decoded), Some(packing)) if Self::scales_in_contraction(packing, decoded) => {
                    Self::decoded(
                        StagedOperand::new(elements.get(operand), space, innermost),
                        packing,
                    )
                    .without_register_fetch()
                }
                (Some(_), Some(packing)) => Self::decoded(
                    StagedOperand::new(elements.get(operand), space, innermost),
                    packing,
                ),
                (Some(_), None) => {
                    StagedOperand::new(elements.get(operand), space, innermost).converted_by_fill()
                }
                (None, Some(packing)) => StagedOperand::new(
                    value_element(packing.scheme.value).unwrap_or(elements.get(operand)),
                    space,
                    innermost,
                )
                .with_scales_beside(),
                (None, None) => StagedOperand::new(elements.get(operand), space, innermost),
            }
        });
        held.collect()
    }

    /// Bytes one stage holds of the operands `staged` names of `item` on `hw`, laid out as
    /// `storage`, bound in the order `orders` says, read as `reads` says over `packings`, and
    /// moved in by `engine_of`: every block it holds, each laid out as the tile lays each factor
    /// for the fragments that read it.
    #[allow(clippy::too_many_arguments)]
    pub fn bytes(
        &self,
        hw: &Hardware,
        staged: StagedOperands,
        item: &MatmulWorkItem,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
        reads: MatmulOperands<MatmulRead>,
        packings: MatmulOperands<Option<Packing>>,
        engine_of: impl Fn(MoveFill) -> CopyEngine,
    ) -> usize {
        let operands = self.operands(staged, item.elements, orders, reads, packings);
        let block: usize = (MatmulOperand::staged(staged).zip(operands))
            .map(|(operand, staged)| {
                let engine = engine_of(staged.fill);
                staged
                    .contracted_along(self.dimensions.k)
                    .filled_by(engine)
                    .bytes(hw, item.sources.get(operand), storage)
                    * self.roles_of(operand)
            })
            .sum();
        block * self.blocks()
    }

    /// Blocks the stage holds: its extent along every dimension it lies [`beside`](Self::beside)
    /// but the roles, which only the operands with columns hold ([`roles_of`](Self::roles_of)).
    pub fn blocks(&self) -> usize {
        self.beside()
            .filter(|&dimension| dimension != S)
            .map(|dimension| self.space.extent(dimension))
            .product()
    }

    /// The roles of a weight whose columns hold several matrices that the stage holds of
    /// `operand`: its extent along [`S`] where `operand` has columns, the rhs's and the output's,
    /// and one where it has none or the stage holds no roles.
    pub fn roles_of(&self, operand: MatmulOperand) -> usize {
        match operand.dims().contains(&MatmulDim::N) {
            true => Self::held_roles(&self.space),
            false => 1,
        }
    }

    /// The dimensions of the box the stage does not lie along: a batch's, or a block-split space's
    /// blocks, each laid out one deep.
    pub fn beside(&self) -> impl Iterator<Item = Dimension> + '_ {
        let inside = [self.dimensions.m, self.dimensions.n, self.dimensions.k];
        self.space
            .dimensions()
            .filter(move |dimension| !inside.contains(dimension))
    }

    /// The dimensions the stage lies along.
    pub fn dimensions(&self) -> MatmulDimensions {
        self.dimensions
    }

    /// Cells of the output the box holds: its extent along every dimension of the output, the
    /// roles of a weight whose columns hold two matrices ([`S`]) among them.
    pub fn output_cells(&self) -> usize {
        self.extent(self.dimensions.m)
            * Self::held_roles(&self.space)
            * self.extent(self.dimensions.n)
    }

    /// The box `operand`'s stage lands over `dimensions`, bound in the order `orders` says: its
    /// part's extent along each dimension it names, the whole box's along one it lies beside (a
    /// block-split space's blocks of `K`), and one along a dimension the box does not hold. What
    /// one bulk copy moves of the operand a stage.
    ///
    /// # Panics
    ///
    /// On a box missing a dimension the product names along `dimensions`.
    pub fn landed_space(
        &self,
        operand: MatmulOperand,
        orders: MatmulOperands<BindingOrder>,
        dimensions: &[Dimension],
    ) -> Space {
        let own = self.operand_space(operand, orders);
        let extents: Vec<_> = dimensions
            .iter()
            .map(|&dimension| {
                let extent = match (own.contains(dimension), self.space.contains(dimension)) {
                    (true, _) => own.extent(dimension),
                    (false, true) => self.space.extent(dimension),
                    (false, false) => 1,
                };
                (dimension, extent)
            })
            .collect();
        Space::new(&extents)
    }
}

impl MatmulStage {
    /// The extent of `space` along `dimension`, a product dimension or the inside of one a block
    /// split cuts: the blocks' extent times the inside's where blocks split it.
    ///
    /// # Panics
    ///
    /// On a space naming neither `dimension`, nor the blocks or the inside a split cuts it into.
    pub(crate) fn spanned(space: &Space, dimension: Dimension) -> usize {
        let product = [M, N, K]
            .into_iter()
            .find(|&product| product == dimension || blocked(product).1 == dimension);
        let (blocks, inside) = product.map(blocked).unzip();
        [Some(product.unwrap_or(dimension)), blocks, inside]
            .into_iter()
            .flatten()
            .filter(|&dim| space.contains(dim))
            .map(|dim| space.extent(dim))
            .reduce(|extent, inside| extent * inside)
            .unwrap_or_else(|| panic!("{dimension:?} is none of the space's dimensions"))
    }

    /// `staged` decoded on its way in from `packing`'s codes, its scales fetched into registers
    /// as stored where they can be, a word each.
    fn decoded(staged: StagedOperand, packing: Packing) -> StagedOperand {
        let staged = staged.decoded_by_fill(packing.value_bits());
        match packing.scales_fetchable_as_stored() {
            true => staged,
            false => staged.without_register_fetch(),
        }
    }

    /// The roles of a weight whose columns hold several matrices that `space` holds whole: its
    /// extent along [`S`], or one where it holds no roles.
    pub(crate) fn held_roles(space: &Space) -> usize {
        match space.contains(S) {
            true => space.extent(S),
            false => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulLayout, MatmulReading, MatmulRows};
    use cubecl::cmma::MatrixLayout;
    use cubecl::ir::{FloatKind, StridedRunRead};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, ScaleDtype};
    use cubecl::tile::StageOrder;
    use cubecl::tile::stage::RowChunks;
    use cubek_std::devices;
    use cubek_std::layout::stored::Operand;
    use cubek_std::microkernel::OperandSource;
    use std::sync::Arc;

    /// The units fill a stage with the codes of a packed operand, on a device whose copy engine
    /// moves a plain operand of the same element: the copy engine unpacks no words.
    #[test]
    fn units_stage_packed_codes_where_the_copy_engine_moves_plain_ones() {
        let hw = devices::rtx_pro_6000();
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let MatmulDimensions { m, n, k, .. } = MatmulDimensions::MNK;
        let stage = MatmulStage::new(
            Space::new(&[(m, 16), (n, 16), (k, 32)]),
            MatmulDimensions::MNK,
        );
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0));
        let packing = Packing {
            operand: Operand::packed(K, scheme.num_quants(), K, 32, 1),
            scheme,
        };
        let engine = |reads, rhs| {
            stage
                .operands(
                    StagedOperands::Rhs,
                    MatmulOperands::all(e4m3),
                    MatmulOperands::all(BindingOrder::Stated),
                    reads,
                    MatmulOperands {
                        rhs,
                        ..MatmulOperands::all(None)
                    },
                )
                .remove(0)
                .moved_on(&hw)
                .engine
        };
        assert_eq!(
            engine(MatmulOperands::AS_BOUND, None),
            CopyEngine::AsyncCopy
        );
        assert_eq!(
            engine(MatmulOperands::inputs_at(e4m3), Some(packing)),
            CopyEngine::Units
        );
    }

    /// Where fragments read a strided run slowly, the tile lays a direct input along the
    /// contraction and a gathered one as its source steps, so in padded rows a gathered input of
    /// shorter rows holds more.
    #[test]
    fn a_gathered_input_is_sized_in_its_source_order() {
        let mut hw = devices::strix_halo();
        let mut target = (*hw.target).clone();
        target.mma.strided_run_read = StridedRunRead::ElementWise;
        target.mma.register_layout_a = MatrixLayout::RowMajor;
        target.mma.register_layout_b = MatrixLayout::ColMajor;
        hw.target = Arc::new(target);
        let MatmulDimensions { m, n, k, .. } = MatmulDimensions::MNK;
        let block = vec![(m, 16), (n, 16), (k, 32)];
        let stage = MatmulStage::new(Space::new(&block), MatmulDimensions::MNK);
        let storage = StageStorage::Tiled {
            block,
            chunks: RowChunks::Padded,
            order: StageOrder::AsSource,
        };
        let orders = MatmulOperands {
            lhs: BindingOrder::InBufferOrder,
            ..MatmulOperands::all(BindingOrder::Stated)
        };
        let f16 = ElemType::Float(FloatKind::F16);
        let bytes = |sources: MatmulOperands<OperandSource>| {
            let item = MatmulWorkItem {
                elements: MatmulOperands::all(f16),
                sum: f16,
                layouts: MatmulOperands::all(MatmulLayout::Row),
                blocks: None,
                rows: MatmulRows::Tiled,
                destination: MatmulDestination::Buffer,
                dimensions: MatmulDimensions::MNK,
                reading: MatmulReading::AsStored,
                sources,
            };
            stage.bytes(
                &hw,
                StagedOperands::Both,
                &item,
                &storage,
                orders,
                MatmulOperands::AS_BOUND,
                MatmulOperands::all(None),
                |_| CopyEngine::Units,
            )
        };
        let (rows_of_k, rows_of_m) = (16 * (64 + 16), 32 * (32 + 16));
        assert_eq!(
            bytes(MatmulOperands::all(OperandSource::Direct)),
            2 * rows_of_k
        );
        let gathered = MatmulOperands {
            lhs: OperandSource::Gathered,
            ..MatmulOperands::all(OperandSource::Direct)
        };
        assert_eq!(bytes(gathered), rows_of_m + rows_of_k);
    }

    /// A ring reads each operand it stages once a stage, a stretch of the stage's extent along
    /// the dimension the operand is bound innermost along, and nothing of an operand it does not.
    #[test]
    fn runs_require_one_access_per_staged_operand() {
        let MatmulDimensions { m, n, k, .. } = MatmulDimensions::MNK;
        let stage = MatmulStage::new(
            Space::new(&[(m, 16), (n, 32), (k, 64)]),
            MatmulDimensions::MNK,
        );
        let col_rhs = MatmulOperands {
            rhs: BindingOrder::InBufferOrder,
            ..MatmulOperands::all(BindingOrder::Stated)
        };
        let access = |operand, elements| VectorRequirement::Access { operand, elements };
        let runs = |staged| stage.runs(staged, col_rhs).collect::<Vec<_>>();
        assert_eq!(
            runs(StagedOperands::Both),
            [
                access(MatmulOperand::Lhs, 64),
                access(MatmulOperand::Rhs, 64)
            ]
        );
        assert_eq!(runs(StagedOperands::Rhs), [access(MatmulOperand::Rhs, 64)]);
        assert_eq!(
            stage
                .runs(
                    StagedOperands::Lhs,
                    MatmulOperands::all(BindingOrder::Stated)
                )
                .collect::<Vec<_>>(),
            [access(MatmulOperand::Lhs, 64)]
        );
        assert_eq!(
            stage
                .runs(
                    StagedOperands::Rhs,
                    MatmulOperands::all(BindingOrder::Stated)
                )
                .collect::<Vec<_>>(),
            [access(MatmulOperand::Rhs, 32)]
        );
    }
}
