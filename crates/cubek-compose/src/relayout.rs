//! Tensor relayout, untile, contiguous copy, and element cast expressed as a single-node
//! `Map(identity)` composition.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubek_std::Hardware;
use cubek_std::expr::ExprTree;
use cubek_std::tensor::PlainTensor;

use crate::execute::{ComposedOp, GraphInputs};
use crate::plan::Strategy;
use crate::problem::ProblemComposition;

/// Declined when `src` and `dst` have different logical shapes.
pub const RELAYOUT_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "relayout source and destination must have identical logical shapes",
};

/// Operation copying, transposing, untiling, or casting `src` into `dst` via `ComposedOp`.
///
/// # Assumptions
///
/// `src` and `dst` reside on `client`'s device and do not alias in memory.
///
/// # Guarantees
///
/// Writes every logical cell of `src` into `dst`'s layout, casting from `src.elem()` to
/// `dst.elem()`, or declines when shapes differ or no launch is admitted.
#[derive(Debug, Clone, Default)]
pub struct Relayout {
    strategy: Strategy,
}

impl Relayout {
    /// Construct a [`Relayout`] operation using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Build the 1-node `Map(identity)` [`ProblemComposition`] copying `shape` from `src_elem`
    /// to `dst_elem`.
    pub fn problem(
        shape: &[usize],
        src_elem: ElemType,
        dst_elem: ElemType,
    ) -> ProblemComposition<()> {
        RelayoutExecutor::build_problem(shape, src_elem, dst_elem)
    }

    /// Execute relayout from `src` into `dst` on `client` using `self.strategy`.
    ///
    /// # Errors
    ///
    /// Returns [`RELAYOUT_SHAPE_MISMATCH`] if logical shapes differ, or [`Decline`] if planning
    /// or launch fails.
    pub fn execute(
        &self,
        client: &Client,
        src: PlainTensor,
        dst: PlainTensor,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        RelayoutExecutor::execute(client, &hw, &self.strategy, src, dst)
    }

    /// Convenience entrypoint executing relayout from `src` into `dst` with `strategy`.
    ///
    /// # Errors
    ///
    /// Returns [`RELAYOUT_SHAPE_MISMATCH`] if logical shapes differ, or [`Decline`] if planning
    /// or launch fails.
    pub fn run(
        client: &Client,
        hw: &Hardware,
        src: PlainTensor,
        dst: PlainTensor,
        strategy: &Strategy,
    ) -> Result<(), Decline> {
        RelayoutExecutor::execute(client, hw, strategy, src, dst)
    }
}

struct RelayoutExecutor;

impl RelayoutExecutor {
    fn build_problem(
        shape: &[usize],
        src_elem: ElemType,
        dst_elem: ElemType,
    ) -> ProblemComposition<()> {
        let dims: Vec<Dimension> = (0..shape.len()).map(|i| Dimension(i as u8)).collect();
        let pairs: Vec<(Dimension, usize)> = dims.iter().copied().zip(shape.iter().copied()).collect();
        let mut builder = ProblemComposition::<()>::builder(Space::new(&pairs));
        let x = builder.input(&dims, src_elem);
        let y = builder.map(&[x], ExprTree::identity(), &dims, dst_elem);
        builder.output(y);
        builder.build().expect("valid 1-node relayout composition")
    }

    fn execute(
        client: &Client,
        hw: &Hardware,
        strategy: &Strategy,
        src: PlainTensor,
        dst: PlainTensor,
    ) -> Result<(), Decline> {
        let src_shape = src.shape();
        if src_shape != dst.shape() {
            return Err(RELAYOUT_SHAPE_MISMATCH);
        }
        let problem = Self::build_problem(src_shape.as_slice(), src.elem(), dst.elem());
        let op = ComposedOp::<()>::new(problem).map_err(|_| Decline::Unserved {
            why: "invalid relayout problem shape",
        })?;
        op.launch(
            client,
            hw,
            strategy,
            &GraphInputs::new(vec![src], vec![dst]),
        )
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};

    use super::*;

    #[test]
    fn problem_builds_valid_identity_map() {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let f16_ty = ElemType::Float(FloatKind::F16);
        let comp = Relayout::problem(&[4, 8], f32_ty, f16_ty);
        assert!(comp.validate().is_ok());
        assert_eq!(comp.inputs().len(), 1);
        assert_eq!(comp.outputs().len(), 1);
        assert_eq!(comp.nodes.len(), 1);
    }
}
