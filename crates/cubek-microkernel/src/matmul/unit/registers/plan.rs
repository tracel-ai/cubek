use crate::matmul::unit::UnitRegistersBlock;
use crate::matmul::{
    MatmulDim, MatmulDimensions, MatmulOperand, MatmulOperands, MatmulStatement, MatmulWorkItem,
};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::{Levels, Space};
use cubek_std::layout::BindingOrder;

/// What a unit's block resolves to: the block, the order each operand is read in and the
/// caller's dimensions, from which its levels, its registers and its width requirements follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersPlan {
    /// The block it owns: the settings' rows, or every row of a work item that holds them whole.
    pub block: UnitRegistersBlock,
    /// The order each operand is read in.
    pub orders: MatmulOperands<BindingOrder>,
    /// The caller's dimensions its levels are stated along.
    pub dimensions: MatmulDimensions,
}

impl UnitRegistersPlan {
    /// 32-bit registers one unit keeps its block in: its accumulator, and one step's rows of the
    /// lhs and columns of the rhs.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        let [rows, columns, depth] = self.extents();
        let bytes = rows * columns * item.sum.size()
            + rows * depth * item.elements.lhs.size()
            + depth * columns * item.elements.rhs.size();
        bytes.div_ceil(4) as u32
    }

    /// The block alone, `rows × columns` of the output with every contracted axis left whole.
    pub fn block_tiling(&self) -> Levels {
        let [rows, columns, _] = self.extents();
        let MatmulDimensions { m, n, .. } = self.dimensions;
        Levels::leaf(&[(m, rows), (n, columns)])
    }

    /// What it asks of its reads whatever its block: a col rhs is lined with the lhs, any other
    /// with the output.
    pub fn lined(&self) -> VectorRequirement<MatmulOperand> {
        let with = match self.orders.rhs {
            BindingOrder::InBufferOrder => MatmulOperand::Lhs,
            BindingOrder::Stated => MatmulOperand::Out,
        };
        VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with,
        }
    }

    /// The region of its block along the caller's dimensions.
    pub fn region(&self) -> Space {
        let [rows, columns, depth] = self.extents();
        let MatmulDimensions { m, n, k } = self.dimensions;
        Space::new(&[(m, rows), (n, columns), (k, depth)])
    }

    /// The width requirements of its reads: the lhs's step is the block's depth down `K`, and the
    /// rhs's its extent along its own contiguous dimension. A col rhs's step is contracted with
    /// the lhs's, a line of each summed into a cell one value wide, so the output is written a
    /// value at a time; a row rhs's lands in the output's cells, lined with them, and the output
    /// is written the block's columns at a time.
    pub fn requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let out = match self.orders.rhs {
            BindingOrder::InBufferOrder => 1,
            BindingOrder::Stated => self.extent(MatmulDim::N),
        };
        [
            (MatmulOperand::Lhs, self.extent(MatmulDim::K)),
            (
                MatmulOperand::Rhs,
                self.extent(self.orders.innermost(MatmulOperand::Rhs)),
            ),
            (MatmulOperand::Out, out),
        ]
        .map(|(operand, elements)| VectorRequirement::Access { operand, elements })
        .into_iter()
        .chain([self.lined()])
    }

    /// Its statement: one step of the block, walked through all of `K`.
    pub fn statement(&self) -> MatmulStatement {
        let [rows, columns, depth] = self.extents();
        let MatmulDimensions { m, n, k } = self.dimensions;
        MatmulStatement::new(
            Levels::leaf(&[(m, rows), (n, columns), (k, depth)]).walk_every(&[k]),
            self.orders,
        )
    }
}

impl UnitRegistersPlan {
    /// The extent along `dim` of one step of the block.
    fn extent(&self, dim: MatmulDim) -> usize {
        let [rows, columns, depth] = self.extents();
        match dim {
            MatmulDim::M => rows,
            MatmulDim::N => columns,
            MatmulDim::K => depth,
        }
    }

    /// The block's `rows × columns`, and the `depth` one step reads.
    fn extents(&self) -> [usize; 3] {
        let UnitRegistersBlock {
            rows,
            columns,
            depth,
        } = self.block;
        [rows.get(), columns.get(), depth.get()]
    }
}

/// Its block, and the order it reads the rhs in.
impl core::fmt::Display for UnitRegistersPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let [rows, columns, depth] = self.extents();
        write!(f, "block={rows}x{columns}x{depth} rhs={}", self.orders.rhs)
    }
}
