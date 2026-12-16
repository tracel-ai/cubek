//! Declarative [`ProblemComposition`] builder for stateless counter-based random draws.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ProblemComposition, ValueSpec};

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
    /// Build a 1-node [`ProblemComposition<RandomTransform>`] producing `len` elements of `elem`.
    ///
    /// Runtime scalars are `[seed_s0, seed_s1, param0, param1]`.
    pub fn composition(&self) -> ProblemComposition<RandomTransform> {
        let space = Space::new(&[(VALUES, self.len)]);
        let mut comp = ProblemComposition::new(space);
        comp.scalar_count = 4;
        let outputs = comp.extension(
            Vec::new(),
            vec![ValueSpec::intermediate(vec![VALUES], self.elem)],
            self.transform,
        );
        comp.mark_output(outputs[0]);
        comp
    }
}
