//! Non-generic prepared launch ([`MatmulPrepared`]) and internal routine-settings launcher
//! ([`MatmulSettingLauncher`]) routed through `cubek-compose`.

use crate::kernels::{
    CubeBlock, MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors, MatmulWorkspaceCapacity,
};
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, StoredTileOperand, TmaStored};
use cubek_compose::{
    HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands, PreparedLaunch, WorkspaceBudget,
    WorkspacePolicy,
};
use cubek_microkernel::matmul::{MatmulDestination, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Breakable, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

const PREPARED_REQUIRES_CONTRACT_META: &str =
    "a prepared matmul launch carries tiled-contraction binding metadata";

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
        let meta = self
            .prepared
            .contract_meta()
            .expect(PREPARED_REQUIRES_CONTRACT_META);
        CubeBlock {
            m_count: meta.box_row_count,
            n_count: meta.box_col_count,
            k_count: meta.box_k_count,
        }
    }

    /// Launch grid resolved by `prepare`.
    pub fn grid(&self) -> &Grid {
        self.prepared.grid()
    }

    /// Cost estimate of this prepared launch on `problem`.
    pub fn estimate(&self, problem: &MatmulRoutineProblem) -> KernelEstimate {
        if let Some(estimate) = self.prepared.estimate() {
            return estimate.clone();
        }
        MatmulSettingLauncher::prepare_estimated(&self.hw, problem, self.settings)
            .ok()
            .and_then(|estimated| estimated.prepared.estimate().cloned())
            .unwrap_or_else(|| KernelEstimate::from(self.prepared.grid()))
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
        let Some(meta) = self.prepared.contract_meta() else {
            return Breakable::broken(PREPARED_REQUIRES_CONTRACT_META);
        };
        let tensors = tensors.as_rows_kind(meta.rows_kind)?;
        let elements = meta.kernel_elements;
        let output_width_count = self.prepared.width();
        if self.prepared.blueprint().scope() == Scope::Hypercube {
            let binding = tensors.bind_prepared(&self.prepared)?;
            let merge = tensors.bind_last_arrival_prepared(&self.prepared, &binding.launcher)?;
            let arrivals = merge.arrivals.into_zeroed_arg(tensors.client());
            return self
                .prepared
                .execute_hypercube::<Buffered, StoredTileOperand>(
                    tensors.client(),
                    LaunchOperands {
                        partitioning: binding.launcher.partitioning_arg(),
                        operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                        elements,
                        output_width_count,
                    },
                    None,
                    (binding.out, Write::Replace),
                    HypercubeMergeArgs {
                        aux_out0: None,
                        aux_out1: None,
                        slots: Some(merge.slots.arg()),
                        arrivals: Some(arrivals),
                    },
                    None,
                );
        }
        if self.prepared.uses_tma_store() {
            let binding = tensors.bind_tma_output_prepared(&self.prepared)?;
            return self.prepared.execute::<TmaStored>(
                tensors.client(),
                LaunchOperands {
                    partitioning: binding.launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                    elements,
                    output_width_count,
                },
                binding.out,
                None,
            );
        }
        let binding = tensors.bind_prepared(&self.prepared)?;
        self.prepared.execute::<Buffered>(
            tensors.client(),
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                elements,
                output_width_count,
            },
            (binding.out, Write::Replace),
            None,
        )
    }
}

/// Internal behavior struct that prepares and launches any [`MatmulRoutineSettings`] variant
/// through `cubek-compose`.
pub struct MatmulSettingLauncher;

impl MatmulSettingLauncher {
    /// Prepares `settings` on `hw` for `problem`.
    pub fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<MatmulPrepared, Decline> {
        let contract = sink_contract_for_problem(problem, settings);
        let prepared = PreparedLaunch::prepare_composable_with_contract(
            hw,
            problem,
            &settings.scope_settings(),
            workspace_policy_of(problem),
            contract.as_ref(),
        )?;
        Ok(MatmulPrepared {
            prepared,
            hw: hw.clone(),
            settings,
        })
    }

    /// Prepares `settings` on `hw` for `problem` with its analytical [`KernelEstimate`].
    pub fn prepare_estimated(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<MatmulPrepared, Decline> {
        let contract = sink_contract_for_problem(problem, settings);
        let prepared = PreparedLaunch::prepare_composable_estimated(
            hw,
            problem,
            &settings.scope_settings(),
            workspace_policy_of(problem),
            contract.as_ref(),
        )?;
        Ok(MatmulPrepared {
            prepared,
            hw: hw.clone(),
            settings,
        })
    }

    /// Prepares and launches `settings` on `hw` against `tensors`.
    pub fn launch(
        hw: &Hardware,
        tensors: &MatmulTensors,
        settings: MatmulRoutineSettings,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(Self::rows_kind(settings))?;
        let prepared = Self::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)
    }

    /// Rows organization required by `settings`.
    pub const fn rows_kind(settings: MatmulRoutineSettings) -> MatmulRowsKind {
        settings.rows_kind()
    }

    /// Wraps an already-prepared [`PreparedLaunch`] into [`MatmulPrepared`].
    pub(crate) fn wrap(
        hw: &Hardware,
        settings: MatmulRoutineSettings,
        prepared: PreparedLaunch,
    ) -> MatmulPrepared {
        MatmulPrepared {
            prepared,
            hw: hw.clone(),
            settings,
        }
    }
}

/// Translates `problem`'s optional [`MatmulWorkspaceCapacity`] into `cubek-compose`'s
/// [`WorkspacePolicy`].
pub(crate) fn workspace_policy_of(problem: &MatmulRoutineProblem) -> WorkspacePolicy {
    let Some(cap) = problem.workspace else {
        return WorkspacePolicy::Absent;
    };
    if cap == MatmulWorkspaceCapacity::UNBOUNDED {
        return WorkspacePolicy::Unbounded;
    }
    let sum_bytes = problem.sum().size().max(1) as u64;
    let value_count = (cap.partials_bytes / sum_bytes).min(usize::MAX as u64) as usize;
    let arrival_count =
        (cap.arrivals_bytes / size_of::<u32>() as u64).min(usize::MAX as u64) as usize;
    WorkspacePolicy::Bounded(WorkspaceBudget {
        value_count,
        index_count: 0,
        arrival_count,
        partials_start_bytes: cap.partials_start_bytes,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: cap.arrivals_start_bytes,
    })
}

/// Builds the default [`SinkContract`] for a matmul sink configuration.
pub(crate) fn sink_contract_for_settings(settings: MatmulRoutineSettings) -> SinkContract {
    let requires_whole_planes = !matches!(
        settings,
        MatmulRoutineSettings::UnitRegisters(_) | MatmulRoutineSettings::UnitWholeK(_)
    );
    SinkContract {
        requires_uniform_control_flow: true,
        single_write_per_cell: true,
        allow_plane_group_region: true,
        requires_whole_planes,
        ..SinkContract::default()
    }
}

fn sink_contract_for_problem(
    problem: &MatmulRoutineProblem,
    settings: MatmulRoutineSettings,
) -> Option<SinkContract> {
    (problem.destination == MatmulDestination::Sink).then(|| sink_contract_for_settings(settings))
}
