//! The launch a [`ReduceCandidate`](crate::ReduceCandidate) prepares for a key
//! ([`ReducePrepared`]).

use cubek_compose::CompositionBlueprint;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::LaunchSettings;

/// The launch a [`ReduceCandidate`](crate::ReduceCandidate) prepares for a key: its launch grid,
/// its analytical performance estimate, and the [`CompositionBlueprint`] it compiles.
///
/// # Guarantees
///
/// - Two prepared launches compare equal if and only if they compile the same kernel: the same
///   [`CompositionBlueprint`] and the same `cube_dim`.
#[derive(Debug, Clone)]
pub struct ReducePrepared {
    blueprint: CompositionBlueprint,
    launch: LaunchSettings,
    estimate: KernelEstimate,
}

impl ReducePrepared {
    /// The cubes and units the launch spawns.
    pub fn launch(&self) -> &LaunchSettings {
        &self.launch
    }

    /// Analytical performance estimate of the prepared launch.
    pub fn estimate(&self) -> &KernelEstimate {
        &self.estimate
    }
}

impl ReducePrepared {
    /// Constructs a prepared reduction launch from a [`CompositionBlueprint`], [`LaunchSettings`],
    /// and populated [`KernelEstimate`].
    pub(crate) fn new(
        blueprint: CompositionBlueprint,
        launch: LaunchSettings,
        estimate: KernelEstimate,
    ) -> Self {
        Self {
            blueprint,
            launch,
            estimate,
        }
    }
}

impl PartialEq for ReducePrepared {
    fn eq(&self, other: &Self) -> bool {
        self.blueprint == other.blueprint && self.launch.cube_dim == other.launch.cube_dim
    }
}

impl Eq for ReducePrepared {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{ReduceCandidate, ReduceKey, ReduceRoutineProblem};
    use cubecl::CubeDim;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;

    #[test]
    fn prepared_launches_distinguish_cube_dim() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let key = ReduceKey::from(&problem);
        let a = ReduceCandidate::list(&hw)[0]
            .prepared(&key)
            .expect("setting 0 prepares");
        let mut launch_b = a.launch.clone();
        launch_b.cube_dim = CubeDim::new_2d(32, 2);
        let b = ReducePrepared::new(a.blueprint.clone(), launch_b, a.estimate.clone());
        assert_ne!(a, b);
    }

    #[test]
    fn prepared_launches_with_same_blueprint_and_cube_dim_are_equal() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let key = ReduceKey::from(&problem);
        let a = ReduceCandidate::list(&hw)[0]
            .prepared(&key)
            .expect("setting 0 prepares");
        let mut launch_b = a.launch.clone();
        launch_b.cube_count = cubecl::CubeCount::Static(99, 1, 1);
        let b = ReducePrepared::new(a.blueprint.clone(), launch_b, a.estimate.clone());
        assert_eq!(a, b);
    }
}
