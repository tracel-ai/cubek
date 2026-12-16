//! Fixed-point algebraic rewriter normalizing a [`ProblemComposition`].

use crate::problem::ProblemComposition;
use crate::rewrite::map_fusion::MapFuser;
use crate::rewrite::online_softmax::OnlineSoftmaxCoupler;

/// Maximum fixed-point iterations of algebraic rewriting.
const MAX_REWRITE_PASS_COUNT: usize = 8;

/// Applies exact algebraic rewrites (`MapFuser`, `OnlineSoftmaxCoupler`) to a fixed point.
pub struct Rewriter;

impl Rewriter {
    /// Normalize `problem` by iterating exact rewrites until convergence.
    pub fn rewrite<E: Clone + PartialEq>(problem: &ProblemComposition<E>) -> ProblemComposition<E> {
        let mut current = problem.clone();
        for _ in 0..MAX_REWRITE_PASS_COUNT {
            let after_maps = MapFuser::fuse(&current);
            let next = OnlineSoftmaxCoupler::couple(&after_maps);
            if next == current {
                return next;
            }
            current = next;
        }
        current
    }
}
