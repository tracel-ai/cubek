//! Strategy and kernel selection vocabulary for reductions.
//!
//! `Heuristic` selects a kernel by rule; `Specific` pins one named kernel. Neither measures:
//! callers that autotune race [`ReduceCandidate`](crate::ReduceCandidate) directly.

use serde::{Deserialize, Serialize};

/// How a reduction picks its kernel: by rule or by pinning one named kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceStrategy {
    /// Pick a routine by heuristic rule over the problem and device.
    #[default]
    Heuristic,
    /// Run exactly this kernel, for measuring it or holding it to a reference. A kernel that
    /// cannot run the problem returns its decline, never another kernel's result.
    Specific(ReduceKernel),
}

/// The kernels themselves, named for their scope and how their partial results meet: the
/// vocabulary a [`Specific`](ReduceStrategy::Specific) pin speaks. Each runs the first of its
/// routine's settings that serves the problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceKernel {
    /// Unit-scope reduction: one unit reads a whole row.
    Unit,
    /// Plane-scope reduction: one plane reads a row, merging lanes through plane shuffles.
    PlaneShuffle,
    /// Cube-scope reduction: one cube reads a row, merging planes through shared memory.
    CubeStaged,
    /// Multi-cube reduction: a row split across cubes, the last cube to arrive merging every part.
    HypercubeLastArrival,
    /// Multi-cube sum: a row split across cubes, each adding its part atomically into the zeroed
    /// output. Sums only.
    HypercubeAtomic,
}

impl ReduceStrategy {
    /// Every strategy: the heuristic policy, then a pin of every kernel.
    pub const ALL: [Self; 6] = [
        Self::Heuristic,
        Self::Specific(ReduceKernel::Unit),
        Self::Specific(ReduceKernel::PlaneShuffle),
        Self::Specific(ReduceKernel::CubeStaged),
        Self::Specific(ReduceKernel::HypercubeLastArrival),
        Self::Specific(ReduceKernel::HypercubeAtomic),
    ];

    /// Whether this strategy lets the heuristic pick the kernel, rather than naming one.
    pub fn is_policy(&self) -> bool {
        matches!(self, Self::Heuristic)
    }

    /// What a report calls this strategy, in kebab-case.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::Specific(kernel) => kernel.name(),
        }
    }
}

impl ReduceKernel {
    /// Every kernel a pin names.
    pub const ALL: [Self; 5] = [
        Self::Unit,
        Self::PlaneShuffle,
        Self::CubeStaged,
        Self::HypercubeLastArrival,
        Self::HypercubeAtomic,
    ];

    /// What a report calls this kernel, in kebab-case.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::PlaneShuffle => "plane-shuffle",
            Self::CubeStaged => "cube-staged",
            Self::HypercubeLastArrival => "hypercube-last-arrival",
            Self::HypercubeAtomic => "hypercube-atomic",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_heuristic() {
        assert_eq!(ReduceStrategy::default(), ReduceStrategy::Heuristic);
    }

    #[test]
    fn the_policy_comes_before_the_pins() {
        let policies = ReduceStrategy::ALL
            .iter()
            .take_while(|strategy| strategy.is_policy())
            .count();
        assert_eq!(policies, 1);
    }

    #[test]
    fn every_kernel_is_pinned() {
        let pins = ReduceStrategy::ALL
            .into_iter()
            .filter(|strategy| !strategy.is_policy())
            .count();
        assert_eq!(pins, ReduceKernel::ALL.len());
    }

    #[test]
    fn every_name_is_kebab_case() {
        let kebab = |name: &str| name.chars().all(|c| c.is_ascii_lowercase() || c == '-');
        assert!(
            ReduceStrategy::ALL
                .iter()
                .all(|strategy| kebab(strategy.name()))
        );
    }

    #[test]
    fn every_name_is_its_own() {
        let all = ReduceStrategy::ALL;
        let distinct: std::collections::HashSet<&str> =
            all.iter().map(ReduceStrategy::name).collect();
        assert_eq!(distinct.len(), all.len());
    }
}
