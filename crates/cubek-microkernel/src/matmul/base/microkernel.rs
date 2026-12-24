use crate::matmul::{
    MatmulBlocks, MatmulLayout, MatmulLines, MatmulOperand, MatmulOperands, MatmulWorkItem,
};
use cubecl::ir::ElemType;
use cubecl::tile::Levels;
use cubecl::tile::launch::CopyEngine;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{BlockScales, OuterScale};
use cubek_std::microkernel::Microkernel;

/// A microkernel of every matmul product: handed a [`MatmulWorkItem`], and read by a routine for
/// what it states of the launch ([`MatmulStatement`]) and how the launch writes the output. A cube
/// microkernel that stages is handed the space its cube covers
/// ([`MatmulCubeSpace`](crate::matmul::cube::MatmulCubeSpace)); a cube shuffle, a plane or a unit
/// one reads only its own tiling, so its `CubeSpace` is `()`.
///
/// # Assumptions
///
/// - Its routine binds and partitions the launch as its [`statement`](Self::statement) says.
///
/// # Guarantees
///
/// - Its [`statement`](Self::statement) and [`output_write`](Self::output_write) depend only on
///   its own resolved values, never on the device it runs on.
pub trait MatmulMicrokernel:
    Microkernel<WorkItem = MatmulWorkItem, Operand = MatmulOperand> + core::fmt::Display + 'static
{
    /// What it states to the routine that runs it: its tiling, the orders and engines the launch
    /// binds its operands with, and how it reads a packed input.
    fn statement(&self) -> MatmulStatement;

    /// How the launch writes an output laid as `out` says: [`Masked`](MatmulOutputWrite::Masked)
    /// for a microkernel whose store would otherwise write cells the layout places elsewhere.
    fn output_write(&self, _out: MatmulLayout) -> MatmulOutputWrite {
        MatmulOutputWrite::Direct
    }
}

/// What a matmul microkernel states to the routine that runs it, which the routine lays its
/// partitioning around and binds the launch's operands for.
#[derive(Debug, Clone)]
pub struct MatmulStatement {
    /// The levels inside one owner, which its routine lays the rest of the partitioning around.
    pub tiling: Levels,
    /// The order it reads each operand's tiles in, which the launch binds the operand in.
    pub orders: MatmulOperands<BindingOrder>,
    /// What one line of each input holds, which the launch binds its buffer to serve.
    pub lines: MatmulOperands<MatmulLines>,
    /// The engine that fills its stages: [`Tma`](CopyEngine::Tma) where its routine binds tensor
    /// maps in place of the operands the launcher binds.
    pub fill_engine: CopyEngine,
    /// How it reads a packed input's block scales, which the launch binds them as.
    pub block_scales: BlockScales,
    /// Where the scale a whole packed input shares is multiplied in, which the launch binds the
    /// input for.
    pub outer_scale: OuterScale,
    /// The block-split space it planned on, every packed input at the reads it takes, where it
    /// re-read them from those its work item stated: its routine plans and binds the inputs so.
    /// `None` for one that reads them as stated.
    pub planned_space: Option<MatmulBlocks>,
    /// The element its fill decodes its inputs into, where its stages hold another than they are
    /// stored in: a float input read so, an `f32` one read at tf32, is bound as its words, which
    /// the fill decodes. `None` for one that stages its inputs as they lie.
    pub decoded_stage: Option<ElemType>,
}

impl MatmulStatement {
    /// The statement of a microkernel that tiles as `tiling` says and binds its operands in
    /// `orders`, its units filling what it stages, decoding a packed input's block scales as
    /// fields, multiplying a whole input's scale after the sum, reading its inputs as stated in
    /// lines of what they are stored as, and staging them as they lie.
    ///
    /// # Assumptions
    ///
    /// - `tiling` states its levels over the dimensions the microkernel's operands are read along
    ///   in `orders`.
    pub fn new(tiling: Levels, orders: MatmulOperands<BindingOrder>) -> Self {
        Self {
            tiling,
            orders,
            lines: MatmulOperands::all(MatmulLines::AsStored),
            fill_engine: CopyEngine::Units,
            block_scales: BlockScales::Fields,
            outer_scale: OuterScale::Factored,
            planned_space: None,
            decoded_stage: None,
        }
    }
}

/// How a launch writes a matmul's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulOutputWrite {
    /// Every cell its store writes is one the output's layout places there.
    Direct,
    /// Under a mask: its store would otherwise write cells the layout places elsewhere.
    Masked,
}
