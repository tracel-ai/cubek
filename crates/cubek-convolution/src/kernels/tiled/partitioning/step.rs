use crate::kernels::tiled::{ConvProblem, ConvRoles};
use cubecl::tile::Dimension;

/// What one step of the contraction, the instruction's `k` cells, is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvStep {
    /// The contracted dimension alone: a whole step is `k` cells of it, the last one cut short.
    Alone { k: usize },
    /// A few cells of the contracted dimension, rounded up to a power of two, and as many of the
    /// second contracted dimension, `dimension`, as fill the rest of the step.
    Beside {
        dimension: Dimension,
        beside: usize,
        cells: usize,
    },
}

impl ConvStep {
    pub fn new(problem: &ConvProblem, k: usize) -> Self {
        let roles = problem.roles();
        let cells = problem.extent(roles.dimensions().k);
        match (
            roles.contracted.beside,
            (k / cells.next_power_of_two()).max(1),
        ) {
            (Some(dimension), beside) if beside > 1 => Self::Beside {
                dimension,
                beside,
                cells: k / beside,
            },
            _ => Self::Alone { k },
        }
    }
}

impl ConvStep {
    pub(super) fn beside(self) -> usize {
        match self {
            Self::Alone { .. } => 1,
            Self::Beside { beside, .. } => beside,
        }
    }

    pub(super) fn cells(self) -> usize {
        match self {
            Self::Alone { k } => k,
            Self::Beside { cells, .. } => cells,
        }
    }

    /// The dimension a stage walks and the steps along it: the contracted dimension alone, or the
    /// second one where it shares the step.
    pub(super) fn walk(self, roles: &ConvRoles, problem: &ConvProblem) -> (Dimension, usize) {
        let (dimension, step) = match self {
            Self::Alone { k } => (roles.dimensions().k, k),
            Self::Beside {
                dimension, beside, ..
            } => (dimension, beside),
        };
        (dimension, problem.extent(dimension).div_ceil(step))
    }
}
