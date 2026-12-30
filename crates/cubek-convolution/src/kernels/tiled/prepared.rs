use crate::kernels::tiled::{ConvCoverage, ConvProblem};
use cubecl::CubeDim;
use cubek_compose::{CompositionBlueprint, PreparedLaunch};

/// The launch a [`CubeStagedConvCandidate`](crate::kernels::tiled::CubeStagedConvCandidate)
/// prepares for a key: how its boxes lie over the problem, the cube it launches, and what it
/// compiles.
///
/// # Guarantees
///
/// Two launches prepared for one key are equal exactly where they compile one kernel and launch it
/// in one cube, however their boxes lie over the problem.
#[derive(Debug, Clone)]
pub struct CubeStagedConvPrepared {
    /// Compiled blueprint, settled operand vector widths, forced output-masking flag, and cube
    /// geometry.
    compiled: (CompositionBlueprint, Option<[usize; 3]>, bool, CubeDim),
    coverage: ConvCoverage,
}

impl CubeStagedConvPrepared {
    /// How the launch's boxes lie over the problem.
    pub fn coverage(&self) -> &ConvCoverage {
        &self.coverage
    }

    /// The units each cube of the launch spawns.
    pub fn cube_dim(&self) -> CubeDim {
        self.compiled.3
    }
}

impl CubeStagedConvPrepared {
    /// The launch of `prepared` over `problem`.
    pub(crate) fn new(problem: &ConvProblem, prepared: &PreparedLaunch) -> Self {
        Self {
            coverage: ConvCoverage::of(prepared, problem),
            compiled: (
                prepared.blueprint().clone(),
                prepared.operand_widths(),
                prepared.masks_out(),
                prepared.grid().launch.cube_dim,
            ),
        }
    }
}

/// Two launches compile alike where their blueprint, widths, masking, and cube do.
impl PartialEq for CubeStagedConvPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.compiled == other.compiled
    }
}
