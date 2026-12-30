//! The random-generation problem description ([`RandomProblem`]) and its composable graph
//! lowering.

use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_std::operand::PrngDistribution;
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// The values of the output, whatever its layout: a draw's answer does not depend on where a value
/// lies, so the space is one dimension and every dim of the output projects onto it.
pub const VALUES: Dimension = Dimension(0);

/// An output filled with draws from a [`PrngDistribution`], as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RandomProblem {
    /// The values the output holds.
    pub values: usize,
    /// The element the output is stored in.
    pub element: ElemType,
    /// Probability distribution sampled per draw.
    pub distribution: PrngDistribution,
    /// The alignment of the output's buffer in elements.
    pub alignment: ElemAlignment,
    /// Bytes the output view starts past its backing buffer's start.
    pub start_bytes: u64,
}

impl Composable for RandomProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(VALUES, self.values)]);
        let out = recorder.map_into(MapOp::Generate(self.distribution), &[], &[VALUES]);
        recorder.output(out).dynamic(&[VALUES]);
        recorder.bind_placed(
            out,
            self.element,
            Placement {
                elem_alignment: self.alignment,
                start_bytes: self.start_bytes,
            },
        );
    }
}

impl EstimatedProblem for RandomProblem {
    /// A fill only ever stores: no read, and the arithmetic of a draw is not what bounds it.
    fn demand(&self) -> Work {
        Work {
            compute_ops: 0,
            bytes: self.values * self.element.size(),
        }
    }
}
