//! Non-generic prepared launch facade ([`MatmulPrepared`]) routed through `cubek-compose`.

use crate::kernels::setting_launcher::MatmulSettingLauncher;
use crate::kernels::{CubeBlock, MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors};
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;

/// Non-generic prepared launch of any matmul routine configuration, backed by `cubek-compose`'s
/// [`PreparedLaunch`].
///
/// Two prepared launches compare equal (`PartialEq` / `Eq`) when they compile to the exact same
/// blueprint and cube dimensions, letting autotuners deduplicate distinct settings that resolve to
/// the same compiled kernel.
#[derive(Clone, Debug)]
pub struct MatmulPrepared {
    prepared: PreparedLaunch,
    hw: Hardware,
    settings: MatmulRoutineSettings,
}

impl PartialEq for MatmulPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.prepared.blueprint() == other.prepared.blueprint()
            && self.prepared.grid().launch.cube_dim == other.prepared.grid().launch.cube_dim
            && self.prepared.width() == other.prepared.width()
            && self.prepared.operand_widths() == other.prepared.operand_widths()
    }
}

impl Eq for MatmulPrepared {}

impl MatmulPrepared {
    /// Prepares `settings` on `hw` for `problem`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `settings` declines `problem` on `hw`.
    pub fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<Self, Decline> {
        MatmulSettingLauncher::prepare(hw, problem, settings)
    }

    /// Prepares `settings` on `hw` for `problem` with its analytical [`KernelEstimate`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `settings` declines `problem` on `hw`.
    pub fn prepare_estimated(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<Self, Decline> {
        MatmulSettingLauncher::prepare_estimated(hw, problem, settings)
    }

    /// Returns whether two handles share the exact same underlying cached [`PreparedLaunch`].
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.prepared.ptr_eq(&other.prepared)
    }

    /// Borrows the underlying [`PreparedLaunch`].
    pub fn prepared_launch(&self) -> &PreparedLaunch {
        &self.prepared
    }

    /// Output block and `k`-step covered by one cube of this prepared launch.
    pub fn cube_block(&self) -> CubeBlock {
        MatmulSettingLauncher::cube_block(&self.prepared)
    }

    /// Launch grid resolved by `prepare`.
    pub fn grid(&self) -> &Grid {
        self.prepared.grid()
    }

    /// Cost estimate of this prepared launch on `problem`.
    pub fn estimate(&self, problem: &MatmulRoutineProblem) -> KernelEstimate {
        MatmulSettingLauncher::estimate(&self.prepared, &self.hw, self.settings, problem)
    }

    /// Dispatches this prepared kernel onto `tensors`.
    ///
    /// # Assumptions
    ///
    /// - `tensors` describes the problem this launch was prepared on.
    ///
    /// # Guarantees
    ///
    /// - Launches the prepared kernel once without allocating temporary buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `tensors` cannot be viewed in the routine's row organization or
    /// fails descriptor binding.
    pub fn launch(self, tensors: &MatmulTensors) -> Result<(), Decline> {
        MatmulSettingLauncher::launch_prepared(&self.prepared, tensors)
    }
}

impl MatmulPrepared {
    pub(crate) fn new(
        prepared: PreparedLaunch,
        hw: Hardware,
        settings: MatmulRoutineSettings,
    ) -> Self {
        Self {
            prepared,
            hw,
            settings,
        }
    }
}
