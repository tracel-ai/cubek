//! Composable reduction candidates ([`ReduceCandidate`]) enumerated across all four execution
//! scopes and backed by `cubek-compose`'s canonical scope routines.

use crate::kernels::{
    ReduceExecutor, ReduceKernel, ReduceKey, ReducePrepared, ReduceRoutineProblem, ReduceTensors,
    ReduceZeroProblem,
};
use cubecl::prelude::LaunchArg;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileOperand, Unbound};
use cubek_compose::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
    PlaneCompositionSettings, ScopeSettings, UnitCompositionSettings,
};
use cubek_compose::{PreparedLaunch, WorkspacePolicy};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::PlaneShuffleReduceMicrokernel;
use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, Microkernel};
use cubek_std::routine::{EstimatedProblem, ROUTINE_LISTS_NO_SETTING};

/// One reduction schedule across the four canonical `cubek-compose` scopes, exposed for external
/// autotuners and pinned execution.
///
/// # Assumptions
///
/// - Those of [`Reduce`](crate::Reduce), for the tensors it launches on.
#[derive(Debug, Clone)]
pub struct ReduceCandidate {
    hw: Hardware,
    settings: ScopeSettings,
    /// Stable routine prefix and setting description used as the tuning cache key.
    name: String,
}

impl ReduceCandidate {
    /// Every setting of every reduction kernel `hw` lists: unit, plane, cube, last-arrival
    /// hypercube, and atomic hypercube, each in schedule priority order.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        ReduceKernel::ALL
            .into_iter()
            .flat_map(|kernel| Self::list_for(hw, kernel))
            .collect()
    }

    /// The routine's prefix and its setting, which a tuning cache is keyed by.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this candidate reads and writes a [`ReduceWorkspace`]. It declines every problem
    /// given none, and every other candidate ignores one.
    ///
    /// [`ReduceWorkspace`]: crate::ReduceWorkspace
    pub fn takes_workspace(&self) -> bool {
        matches!(
            self.settings,
            ScopeSettings::Hypercube(HypercubeCompositionSettings {
                reduce_mode: HypercubeReduceMode::LastArrival,
                ..
            })
        )
    }

    /// `tensors` reduced at this candidate's setting.
    ///
    /// # Guarantees
    ///
    /// - The output is zeroed first where the schedule adds atomically into it.
    /// - Nothing is launched where the output is empty.
    ///
    /// # Errors
    ///
    /// Why the schedule (or prerequisite output zeroing) cannot run the problem on this device,
    /// or [`Decline::Broken`] if launch preconditions are violated.
    pub fn launch(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        let prepared = self.prepare(tensors.problem())?;
        ReduceExecutor::execute_dispatch(&self.hw, tensors, &prepared)
    }

    /// The launch and analytical estimate this candidate prepares for the problem `key` describes,
    /// or `None` when this setting declines it on the device it was listed for.
    pub fn prepared(&self, key: &ReduceKey) -> Option<ReducePrepared> {
        prepare_for_key(&self.hw, self.settings, key)
    }

    /// `tensors`, whose input the caller binds, reduced at this candidate's setting.
    ///
    /// # Guarantees
    ///
    /// - As [`launch`](Self::launch).
    ///
    /// # Errors
    ///
    /// Why the schedule (or prerequisite zeroing) cannot run the problem, cannot read the caller's
    /// input, or violates launch preconditions.
    pub fn launch_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        let prepared = self.prepare(tensors.problem())?;
        ReduceExecutor::execute_dispatch_unbound::<I>(&self.hw, tensors, &prepared, input)
    }
}

impl ReduceCandidate {
    /// Planes per cube listed for unit and plane reduction candidates, likeliest fastest first.
    pub(crate) const UNIT_AND_PLANE_COUNTS: [usize; 3] = [4, 1, 8];
    /// Planes per cube tried when zeroing an atomic reduction's output: four first, then one fallback.
    pub(crate) const ZERO_PLANE_COUNTS: [usize; 2] = [4, 1];
    /// Vector lines each unit reads per hypercube split part, longest parts first.
    pub(crate) const HYPERCUBE_UNIT_LINE_COUNTS: [usize; 3] = [32, 8, 2];

    /// Lists every candidate belonging to `kernel` on `hw`.
    pub(crate) fn list_for(hw: &Hardware, kernel: ReduceKernel) -> Vec<Self> {
        match kernel {
            ReduceKernel::Unit => list_unit_candidates(hw),
            ReduceKernel::PlaneShuffle => list_grid(
                hw,
                PlaneShuffleReduceMicrokernel::settings(hw),
                Self::UNIT_AND_PLANE_COUNTS,
                |mk, plane_count| {
                    (
                        ScopeSettings::Plane(PlaneCompositionSettings {
                            planes_per_cube_count: plane_count as u32,
                            ..PlaneCompositionSettings::DEFAULT
                        }),
                        format!("plane-shuffle-reduce {mk} planes={plane_count}"),
                    )
                },
            ),
            ReduceKernel::CubeStaged => CubeStagedReduceMicrokernel::settings(hw)
                .into_iter()
                .map(|mk| Self {
                    hw: hw.clone(),
                    settings: ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: mk.plane_count as u32,
                        ..CubeCompositionSettings::DEFAULT
                    }),
                    name: format!("cube-staged-reduce {mk}"),
                })
                .collect(),
            ReduceKernel::HypercubeLastArrival => list_grid(
                hw,
                HypercubeLastArrivalReduceMicrokernel::settings(hw),
                Self::HYPERCUBE_UNIT_LINE_COUNTS,
                |mk, unit_line_count| {
                    (
                        hypercube_settings(
                            mk.plane_count,
                            unit_line_count,
                            HypercubeReduceMode::LastArrival,
                        ),
                        format!("hypercube-last-arrival-reduce {mk} unit_lines={unit_line_count}"),
                    )
                },
            ),
            ReduceKernel::HypercubeAtomic => list_grid(
                hw,
                HypercubeAtomicReduceMicrokernel::settings(hw),
                Self::HYPERCUBE_UNIT_LINE_COUNTS,
                |mk, unit_line_count| {
                    (
                        hypercube_settings(
                            mk.plane_count,
                            unit_line_count,
                            HypercubeReduceMode::Atomic,
                        ),
                        format!("hypercube-atomic-reduce {mk} unit_lines={unit_line_count}"),
                    )
                },
            ),
        }
    }

    /// Lists only the [`ScopeSettings`] for `kernel` on `hw`, in priority order.
    pub(crate) fn settings_for(hw: &Hardware, kernel: ReduceKernel) -> Vec<ScopeSettings> {
        Self::list_for(hw, kernel)
            .into_iter()
            .map(|candidate| candidate.settings)
            .collect()
    }

    /// Prepares this candidate's setting for `problem` through the structural planner cache.
    pub(crate) fn prepare(
        &self,
        problem: &ReduceRoutineProblem,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable_with_workspace(
            &self.hw,
            problem,
            &self.settings,
            problem.workspace_policy(),
        )
    }

    /// Prepares the first setting of `kernel` that admits `problem` on `hw`, propagating
    /// [`Decline::Broken`] immediately.
    pub(crate) fn prepare_first_served(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        kernel: ReduceKernel,
    ) -> Result<PreparedLaunch, Decline> {
        first_prepared(Self::settings_for(hw, kernel), |settings| {
            PreparedLaunch::prepare_composable_with_workspace(
                hw,
                problem,
                &settings,
                problem.workspace_policy(),
            )
        })
    }

    /// Prepares the first unit-scope zero-fill setting that admits `problem`'s output on `hw`.
    pub(crate) fn prepare_zero(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
    ) -> Result<PreparedLaunch, Decline> {
        prepare_zero_with(hw, problem, false)
    }

    /// Prepares the first unit-scope zero-fill setting with its analytical estimate populated.
    pub(crate) fn prepare_zero_estimated(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
    ) -> Result<PreparedLaunch, Decline> {
        prepare_zero_with(hw, problem, true)
    }
}

/// The candidate's name: its routine's prefix and setting, which the tuning cache is keyed by.
impl core::fmt::Display for ReduceCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.name)
    }
}

fn prepare_for_key(
    hw: &Hardware,
    settings: ScopeSettings,
    key: &ReduceKey,
) -> Option<ReducePrepared> {
    let problem = ReduceRoutineProblem::from(key);
    let prepared = PreparedLaunch::prepare_composable_estimated(
        hw,
        &problem,
        &settings,
        problem.workspace_policy(),
        None,
    )
    .ok()?;
    let mut estimate = prepared.estimate().cloned()?;
    estimate.demand = Some(problem.demand());
    if ReduceExecutor::is_atomic_prepared(&prepared) {
        apply_atomic_zero_staging(hw, &problem, &prepared, &mut estimate)?;
    }
    Some(ReducePrepared::new(
        prepared.blueprint().clone(),
        prepared.grid().launch.clone(),
        estimate,
    ))
}

fn apply_atomic_zero_staging(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    prepared: &PreparedLaunch,
    estimate: &mut cubek_std::microkernel::KernelEstimate,
) -> Option<()> {
    let zero = ReduceCandidate::prepare_zero_estimated(hw, problem).ok()?;
    amortize_zero_writes(
        &mut estimate.staging,
        zero.estimate().and_then(|est| est.staging.clone()),
        zero.grid().cubes().unwrap_or(1),
        prepared.grid().cubes().unwrap_or(1),
    );
    Some(())
}

fn list_unit_candidates(hw: &Hardware) -> Vec<ReduceCandidate> {
    let plane_width = UnitCompositionSettings::clamped_dispatch_plane(hw);
    list_grid(
        hw,
        UnitDirectReduceMicrokernel::settings(hw),
        ReduceCandidate::UNIT_AND_PLANE_COUNTS,
        |mk, plane_count| {
            (
                ScopeSettings::Unit(UnitCompositionSettings {
                    units_per_cube_count: plane_width.saturating_mul(plane_count as u32),
                    ..UnitCompositionSettings::DEFAULT
                }),
                format!("unit-direct-reduce {mk} planes={plane_count}"),
            )
        },
    )
}

fn first_prepared<T>(
    candidates: impl IntoIterator<Item = T>,
    mut prepare: impl FnMut(T) -> Result<PreparedLaunch, Decline>,
) -> Result<PreparedLaunch, Decline> {
    let mut last_decline = ROUTINE_LISTS_NO_SETTING;
    for candidate in candidates {
        match prepare(candidate) {
            Ok(prepared) => return Ok(prepared),
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(decline) => last_decline = decline,
        }
    }
    Err(last_decline)
}

fn prepare_zero_with(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    include_estimate: bool,
) -> Result<PreparedLaunch, Decline> {
    let plane_width = UnitCompositionSettings::clamped_dispatch_plane(hw);
    let zero_problem = ReduceZeroProblem(problem);
    first_prepared(ReduceCandidate::ZERO_PLANE_COUNTS, |plane_count| {
        let settings = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: plane_width.saturating_mul(plane_count as u32),
            ..UnitCompositionSettings::DEFAULT
        });
        match include_estimate {
            true => PreparedLaunch::prepare_composable_estimated(
                hw,
                &zero_problem,
                &settings,
                WorkspacePolicy::Absent,
                None,
            ),
            false => PreparedLaunch::prepare_composable(hw, &zero_problem, &settings),
        }
    })
}

fn hypercube_settings(
    plane_count: usize,
    unit_line_count: usize,
    reduce_mode: HypercubeReduceMode,
) -> ScopeSettings {
    ScopeSettings::Hypercube(HypercubeCompositionSettings {
        planes_per_cube_count: plane_count as u32,
        unit_line_count,
        reduce_mode,
        ..HypercubeCompositionSettings::DEFAULT
    })
}

fn list_grid<M: Copy, S: Copy>(
    hw: &Hardware,
    microkernels: impl IntoIterator<Item = M>,
    secondary: impl IntoIterator<Item = S> + Copy,
    make: impl Fn(M, S) -> (ScopeSettings, String) + Copy,
) -> Vec<ReduceCandidate> {
    microkernels
        .into_iter()
        .flat_map(|mk| {
            secondary.into_iter().map(move |sec| {
                let (settings, name) = make(mk, sec);
                ReduceCandidate {
                    hw: hw.clone(),
                    settings,
                    name,
                }
            })
        })
        .collect()
}

/// Scales the prerequisite zeroing launch's per-cube writes into the atomic hypercube's per-cube
/// staging frame so total estimated write bytes equal `zero_cubes * zero_cube_bytes`.
fn amortize_zero_writes(
    plan_staging: &mut Option<CubeStaging>,
    zero_staging: Option<CubeStaging>,
    zero_cube_count: u64,
    atomic_cube_count: u64,
) {
    let (Some(staging), Some(zero_staging)) = (plan_staging, zero_staging) else {
        return;
    };
    let atomic_cubes = u128::from(atomic_cube_count.max(1));
    let zero_cubes = u128::from(zero_cube_count);
    for mut stream in zero_staging.writes {
        stream.bytes = ((u128::from(stream.bytes) * zero_cubes) / atomic_cubes).max(1) as u64;
        staging.writes.push(stream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{
        ReduceScopeChecker, Reduction, bound_back, sum_of_long_rows, swept_problems,
        unbound_tensors,
    };
    use crate::kernels::{ReduceIndices, ReduceOperandLayout, ReduceWorkspaceCapacity};
    use cubecl::client::Client;
    use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
    use cubecl::prelude::TensorBinding;
    use cubecl::tile::launch::StoredTileOperand;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;
    use std::sync::Arc;

    const SHAPE: [usize; 2] = [4, 8];
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn lacking_every_feature() -> Hardware {
        devices::lacking_every_feature(devices::m2_pro())
    }

    #[test]
    fn every_routines_candidate_keeps_its_expected_name() {
        let hw = devices::m2_pro();
        assert_eq!(
            ReduceCandidate::list_for(&hw, ReduceKernel::Unit)[0].name(),
            "unit-direct-reduce default planes=4"
        );
        assert_eq!(
            ReduceCandidate::list_for(&hw, ReduceKernel::PlaneShuffle)[0].name(),
            "plane-shuffle-reduce default planes=4"
        );
        assert_eq!(
            ReduceCandidate::list_for(&hw, ReduceKernel::CubeStaged)[0].name(),
            "cube-staged-reduce planes=4"
        );
        assert_eq!(
            ReduceCandidate::list_for(&hw, ReduceKernel::HypercubeLastArrival)[0].name(),
            "hypercube-last-arrival-reduce planes=4 unit_lines=32"
        );
        assert_eq!(
            ReduceCandidate::list_for(&hw, ReduceKernel::HypercubeAtomic)[0].name(),
            "hypercube-atomic-reduce planes=4 unit_lines=32"
        );
    }

    #[test]
    fn prepared_returns_launch_and_estimate_for_served_key() {
        let hw = devices::m2_pro();
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 64],
            1,
            ReduceOperation::Sum,
        ));
        let candidate = ReduceCandidate::list(&hw).remove(0);
        let prepared = candidate.prepared(&key).expect("unit serves key");
        assert!(prepared.estimate().demand.is_some());
        assert!(prepared.estimate().staging.is_some());
        assert!(prepared.estimate().work.is_some());
        assert!(prepared.launch().units_per_cube() > 0);
    }

    #[test]
    fn an_atomic_plan_amortizes_zeroing_writes_across_atomic_cubes() {
        let hw = devices::m2_pro();
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[512, 16384],
            1,
            ReduceOperation::Sum,
        ));
        let candidate = ReduceCandidate::list_for(&hw, ReduceKernel::HypercubeAtomic).remove(0);
        let prepared = candidate
            .prepared(&key)
            .expect("atomic serves f32 sum on m2 pro");
        let staging = prepared
            .estimate()
            .staging
            .as_ref()
            .expect("staging populated");
        assert!(staging.writes.len() >= 2);
        let zero_write = staging.writes.last().expect("zeroing write stream present");
        let total_output_bytes = (key.row_count * size_of::<f32>()) as u64;
        let atomic_cubes = match prepared.launch().cube_count {
            cubecl::CubeCount::Static(x, y, z) => u64::from(x) * u64::from(y) * u64::from(z),
            _ => 1,
        }
        .max(1);
        assert!(
            zero_write.bytes <= total_output_bytes / atomic_cubes + 1,
            "zero_write={} total_output_bytes={} atomic_cubes={}",
            zero_write.bytes,
            total_output_bytes,
            atomic_cubes
        );
    }

    #[test]
    fn only_a_candidate_that_takes_a_workspace_needs_one_to_prepare() {
        let without = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[4, 1 << 20],
            1,
            ReduceOperation::Sum,
        ));
        let with = ReduceKey {
            has_workspace: true,
            ..without.clone()
        };
        let candidates = ReduceCandidate::list(&devices::m2_pro());
        assert!(candidates.iter().any(ReduceCandidate::takes_workspace));
        for candidate in candidates {
            let needs_one =
                candidate.prepared(&with).is_some() && candidate.prepared(&without).is_none();
            assert_eq!(candidate.takes_workspace(), needs_one, "{candidate}");
        }
    }

    #[test]
    fn prepared_returns_none_for_declined_key() {
        let hw = lacking_every_feature();
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 64],
            1,
            ReduceOperation::Sum,
        ));
        let candidate = ReduceCandidate::list_for(&hw, ReduceKernel::CubeStaged).remove(0);
        assert!(candidate.prepared(&key).is_none());
    }

    #[test]
    fn empty_tensors_launch_and_unbound_are_no_ops() {
        let hw = lacking_every_feature();
        let candidate = ReduceCandidate::list_for(&hw, ReduceKernel::CubeStaged).remove(0);
        let tensors = ReduceTensors::zeros(&[0, 8], 1, ReduceOperation::Sum);
        assert_eq!(candidate.launch(&tensors), Ok(()));
        let unbound = ReduceTensors::unbound_zeros(&[0, 8], 1, ReduceOperation::Sum);
        let result = candidate.launch_unbound::<StoredTileOperand>(&unbound, |_| {
            unreachable!("empty tensors skip binding")
        });
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn feature_gated_candidates_decline_an_unbound_input() {
        let hw = lacking_every_feature();
        for kernel in [
            ReduceKernel::PlaneShuffle,
            ReduceKernel::CubeStaged,
            ReduceKernel::HypercubeLastArrival,
            ReduceKernel::HypercubeAtomic,
        ] {
            let candidate = ReduceCandidate::list_for(&hw, kernel).remove(0);
            let tensors = ReduceTensors::unbound_zeros(&SHAPE, 1, ReduceOperation::Sum);
            let launched = candidate.launch_unbound::<StoredTileOperand>(&tensors, |_| {
                unreachable!("a declined candidate binds no input")
            });
            assert!(launched.is_err());
        }
    }

    #[test]
    fn every_kernel_declines_indices_beside_an_operation_that_keeps_none() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem {
            indices: Some(ReduceIndices {
                element: U32,
                layout: ReduceOperandLayout::dense_rows_of_value_count(1),
            }),
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(&[4, 64], 1, ReduceOperation::Sum)
        };
        for kernel in ReduceKernel::ALL {
            assert!(
                ReduceCandidate::prepare_first_served(&hw, &problem, kernel).is_err(),
                "{kernel:?} must decline indices beside Sum"
            );
        }
    }

    #[test]
    fn unit_and_zero_prepare_on_narrow_devices_and_decline_tiled_operands() {
        let mut narrow = devices::wgpu_no_subgroups();
        Arc::make_mut(&mut narrow.properties)
            .hardware
            .max_units_per_cube = 64;
        Arc::make_mut(&mut narrow.properties)
            .hardware
            .max_cube_dim
            .0 = 64;
        let problem = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        assert!(
            ReduceCandidate::prepare_first_served(&narrow, &problem, ReduceKernel::Unit).is_ok()
        );
        assert!(ReduceCandidate::prepare_zero(&narrow, &problem).is_ok());

        let m2 = devices::m2_pro();
        let mut tiled = problem.clone();
        tiled.out_layout.is_tiled = true;
        assert!(ReduceCandidate::prepare_first_served(&m2, &tiled, ReduceKernel::Unit).is_err());
        assert!(ReduceCandidate::prepare_zero(&m2, &tiled).is_err());
    }

    #[test]
    fn last_arrival_declines_without_atomics_or_device_scope_and_narrows_offset_partials() {
        let problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        let mut no_scope = devices::m2_pro();
        devices::features(&mut no_scope).device_memory_scope = false;
        assert!(
            ReduceCandidate::prepare_first_served(
                &no_scope,
                &problem,
                ReduceKernel::HypercubeLastArrival
            )
            .is_err()
        );
        assert!(
            ReduceCandidate::prepare_first_served(&no_scope, &problem, ReduceKernel::CubeStaged)
                .is_ok()
        );

        let mut no_u32_atomic = devices::m2_pro();
        devices::features(&mut no_u32_atomic)
            .types
            .atomic
            .remove(&Type::atomic(U32));
        assert!(
            ReduceCandidate::prepare_first_served(
                &no_u32_atomic,
                &problem,
                ReduceKernel::HypercubeLastArrival
            )
            .is_err()
        );

        let offset_partials = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity {
                partials_start_bytes: 4,
                ..ReduceWorkspaceCapacity::UNBOUNDED
            }),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        let prepared = ReduceCandidate::prepare_first_served(
            &devices::m2_pro(),
            &offset_partials,
            ReduceKernel::HypercubeLastArrival,
        )
        .expect("offset partials narrow lane count");
        assert_eq!(prepared.width(), 1);

        let misaligned = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity {
                arrivals_start_bytes: 2,
                ..ReduceWorkspaceCapacity::UNBOUNDED
            }),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        assert!(
            ReduceCandidate::prepare_first_served(
                &devices::m2_pro(),
                &misaligned,
                ReduceKernel::HypercubeLastArrival
            )
            .is_err()
        );
    }

    #[test]
    fn last_arrival_caps_lane_count_by_partials_accumulator_ceiling() {
        let hw = devices::strix_halo();
        let mut problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        problem.elements =
            crate::kernels::ReduceElements::for_operation(ReduceOperation::Sum, F16, None);
        let prepared = ReduceCandidate::prepare_first_served(
            &hw,
            &problem,
            ReduceKernel::HypercubeLastArrival,
        )
        .expect("strix halo serves f16 sum");
        assert!(prepared.width() <= hw.vector_ceiling(ElemType::Float(FloatKind::F32)));
    }

    fn prepares_every_problem_on_unit(hw: &Hardware) {
        for problem in swept_problems() {
            let prepared = ReduceCandidate::prepare_first_served(hw, &problem, ReduceKernel::Unit);
            assert!(prepared.is_ok(), "{problem:?}: {prepared:?}");
        }
    }

    on_each_device!(the_unit_routine, prepares_every_problem_on_unit);

    fn launch_unbound_candidate(
        kernel: ReduceKernel,
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        let tensors = unbound_tensors(kernel, client, &input, out, reduction)?;
        let candidate = ReduceCandidate::list_for(&hw, kernel).remove(0);
        candidate.launch_unbound::<StoredTileOperand>(&tensors, bound_back(input))
    }

    fn launch_candidate(
        kernel: ReduceKernel,
        hw: &Hardware,
        tensors: &ReduceTensors,
    ) -> Result<(), Decline> {
        ReduceCandidate::list_for(hw, kernel)
            .remove(0)
            .launch(tensors)
    }

    #[test]
    fn a_unit_candidate_reduces_buffers_and_unbound() {
        ReduceScopeChecker::buffers(|hw, t| launch_candidate(ReduceKernel::Unit, hw, t))
            .check([sum_of_long_rows()]);
        ReduceScopeChecker::unbound(|c, i, o, r| {
            launch_unbound_candidate(ReduceKernel::Unit, c, i, o, r)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_plane_candidate_reduces_buffers_and_unbound() {
        ReduceScopeChecker::buffers(|hw, t| launch_candidate(ReduceKernel::PlaneShuffle, hw, t))
            .check([sum_of_long_rows()]);
        ReduceScopeChecker::unbound(|c, i, o, r| {
            launch_unbound_candidate(ReduceKernel::PlaneShuffle, c, i, o, r)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_cube_candidate_reduces_buffers_and_unbound() {
        ReduceScopeChecker::buffers(|hw, t| launch_candidate(ReduceKernel::CubeStaged, hw, t))
            .check([sum_of_long_rows()]);
        ReduceScopeChecker::unbound(|c, i, o, r| {
            launch_unbound_candidate(ReduceKernel::CubeStaged, c, i, o, r)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_last_arrival_candidate_reduces_buffers_and_unbound() {
        ReduceScopeChecker::buffers(|hw, t| {
            launch_candidate(ReduceKernel::HypercubeLastArrival, hw, t)
        })
        .check([sum_of_long_rows()]);
        ReduceScopeChecker::unbound(|c, i, o, r| {
            launch_unbound_candidate(ReduceKernel::HypercubeLastArrival, c, i, o, r)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn an_atomic_candidate_reduces_buffers_and_unbound() {
        ReduceScopeChecker::buffers(|hw, t| launch_candidate(ReduceKernel::HypercubeAtomic, hw, t))
            .check([sum_of_long_rows()]);
        ReduceScopeChecker::unbound(|c, i, o, r| {
            launch_unbound_candidate(ReduceKernel::HypercubeAtomic, c, i, o, r)
        })
        .check([sum_of_long_rows()]);
    }
}
