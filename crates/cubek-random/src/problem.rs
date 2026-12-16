//! Declarative [`ProblemComposition`] builder for stateless counter-based random draws.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::ProblemComposition;

/// Flat value axis of a random draw.
pub const VALUES: Dimension = Dimension(0);

/// Domain-transform payload naming the distribution drawn by `RandomMicrokernelSet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RandomTransform {
    /// Uniform draw on `[lower, upper)` where `scalars[2] = lower`, `scalars[3] = upper`.
    Uniform,
    /// Normal draw with `scalars[2] = mean`, `scalars[3] = std`.
    Normal,
    /// Bernoulli draw returning `1` with probability `scalars[2]` and `0` otherwise.
    Bernoulli,
}

/// Mathematical specification of a flat random tensor draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RandomProblem {
    pub len: usize,
    pub elem: ElemType,
    pub transform: RandomTransform,
}

impl RandomProblem {
    /// Build a pure-math 1-node [`ProblemComposition<RandomTransform>`] producing `len` elements.
    ///
    /// Runtime scalars are `[seed_s0, seed_s1, param0, param1]`.
    pub fn composition(&self) -> ProblemComposition<RandomTransform> {
        let mut pc = ProblemComposition::builder(Space::new(&[(VALUES, self.len)]));
        for _ in 0..4 {
            pc.scalar();
        }
        let outputs = pc.extension(&[], &[&[VALUES]], self.transform);
        pc.output(outputs[0]);
        pc.build().expect("valid random composition")
    }
}
