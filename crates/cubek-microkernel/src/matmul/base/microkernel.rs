use crate::matmul::{MatmulBlocks, MatmulLayout, MatmulOperand, MatmulOperands, MatmulWorkItem};
use cubecl::ir::ElemType;
use cubecl::tile::Levels;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{BlockScales, OuterScale};
use cubek_std::microkernel::Microkernel;

/// A microkernel of every matmul product: handed a [`MatmulWorkItem`], and read by a routine for
/// the order it binds each operand in and whether it binds tensor maps for the TMA engine. A cube microkernel that stages
/// is handed the space its cube covers ([`MatmulCubeSpace`](crate::matmul::cube::MatmulCubeSpace));
/// a cube shuffle, a plane or a unit one reads only its own tiling, so its
/// `CubeSpace` is `()`.
pub trait MatmulMicrokernel:
    Microkernel<WorkItem = MatmulWorkItem, Operand = MatmulOperand> + core::fmt::Display + 'static
{
    /// The levels inside one owner, which its routine lays the rest of the partitioning around.
    fn tiling(&self) -> Levels;

    /// The order it reads each operand's tiles in, which the launch binds the operand in.
    fn orders(&self) -> MatmulOperands<BindingOrder>;

    /// Whether the launch masks the writes of an output laid as `out` says, for a microkernel
    /// whose store would otherwise write cells the layout places elsewhere.
    fn masks_output(&self, _out: MatmulLayout) -> bool {
        false
    }

    /// Whether the TMA engine fills its stages, from descriptors its routine binds in place of the
    /// operands the launcher binds: false for one whose units move them.
    fn fills_by_tma(&self) -> bool {
        false
    }

    /// How it reads a packed input's block scales, which the launch binds them as:
    /// [`Fields`](BlockScales::Fields) for one that decodes them.
    fn block_scales(&self) -> BlockScales {
        BlockScales::Fields
    }

    /// Where the scale a whole packed input shares is multiplied in, which the launch binds the
    /// input for: into the sum for one that sums in its units' own registers.
    fn outer_scale(&self) -> OuterScale {
        OuterScale::Factored
    }

    /// Whether each unit decodes the packed rhs one of its rows at a time, which a scale of one
    /// row multiplied into the values as they are read ([`OuterScale::Kept`]) needs: a unit that
    /// decodes several rows together reads such a scale at its first row alone.
    fn decodes_a_row_at_a_time(&self) -> bool {
        true
    }

    /// The block-split space it planned on, every packed input at the reads it takes, where it
    /// re-read them from those its work item stated: its routine plans and binds the inputs so.
    /// `None` for one that reads them as stated.
    fn planned_space(&self) -> Option<MatmulBlocks> {
        None
    }

    /// The element its fill decodes its inputs into, where its stages hold another than they are
    /// stored in: a float input read so, an `f32` one read at tf32, is bound as its words, which
    /// the fill decodes. `None` for one that stages its inputs as they lie.
    fn decoded_stage(&self) -> Option<ElemType> {
        None
    }
}
