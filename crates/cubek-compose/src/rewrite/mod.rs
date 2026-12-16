//! Exact algebraic rewrites normalizing a [`ProblemComposition`](crate::problem::ProblemComposition)
//! prior to planning.

mod compact;
mod map_fusion;
mod online_softmax;
mod rewriter;

pub use rewriter::Rewriter;
