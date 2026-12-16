//! [`Relayout`] expressed as a 1-node identity `Pointwise Map` [`ProblemComposition`].

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubek_std::Hardware;
use cubek_std::expr::ExprTree;
use cubek_std::tensor::PlainTensor;

use crate::execute::{ComposedOp, GraphInputs};
use crate::plan::Strategy;
use crate::problem::{ProblemComposition, ValueSpec};

/// Standalone relayout / cast / copy operation expressed as a 1-node `Pointwise Map` with
/// [`ExprTree::identity`].
pub struct Relayout;

impl Relayout {
    /// Build the 1-node `Pointwise Map` [`ProblemComposition`] copying `shape` from `src_elem`
    /// into `dst_elem`.
    pub fn problem(shape: &[usize], src_elem: ElemType, dst_elem: ElemType) -> ProblemComposition {
        let dims: Vec<Dimension> = (0..shape.len()).map(|i| Dimension(i as u8)).collect();
        let pairs: Vec<(Dimension, usize)> = dims.iter().copied().zip(shape.iter().copied()).collect();
        let mut comp = ProblemComposition::new(Space::new(&pairs));
        let src = comp.add_input(ValueSpec::input(dims.clone(), src_elem));
        let dst = comp.map(
            vec![src],
            ExprTree::identity(),
            ValueSpec::intermediate(dims, dst_elem),
        );
        comp.mark_output(dst);
        comp
    }

    /// Execute a relayout/cast from `src` into `dst` on `client` over `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the shapes mismatch or planning/launch fails.
    pub fn run(
        client: &Client,
        hw: &Hardware,
        src: PlainTensor,
        dst: PlainTensor,
        strategy: &Strategy,
    ) -> Result<(), Decline> {
        if src.shape() != dst.shape() {
            return Err(Decline::Unserved {
                why: "Relayout requires source and destination tensors with identical shape",
            });
        }
        let problem = Self::problem(src.shape().as_slice(), src.elem(), dst.elem());
        let op = ComposedOp::<()>::new(problem).map_err(|_| Decline::Broken {
            condition: "Relayout 1-node Map composition should always be valid",
            cause: None,
        })?;
        let inputs = GraphInputs::new(vec![src], vec![dst]);
        op.launch(client, hw, strategy, &inputs)
    }
}
