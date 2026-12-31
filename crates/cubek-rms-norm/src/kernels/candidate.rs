//! Non-generic RMS-norm candidate ([`RmsNormCandidate`]) and settings ([`RmsNormSettings`])
//! backed by `cubek-compose`'s canonical scope routines.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Bound, Buffered, Decline, DestinationLaunch, SinkLaunchVisitor, StoredTileOperand,
};
use cubek_compose::settings::{
    CubeCompositionSettings, CubeRowReduceMode, PlaneCompositionSettings, ScopeSettings,
};
use cubek_compose::{
    ENCODED_STORE_NEEDS_CUBE, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    RawOutputsLaunch, WorkspacePolicy,
};
use cubek_matmul::kernels::tensor::{EncodedRows, PlainTensor, StoredRead, StoredTensor};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernelSettings, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_store::EncodedDestination;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

use crate::kernels::{
    RmsNormBinding, RmsNormCall, RmsNormKey, RmsNormPrepared, RmsNormRoutineProblem,
    RmsNormRowsOutput, RmsNormSinkLaunch, RmsNormTensors,
};

/// What a sink launch declines: zero rows, which no grid spawns and no sink takes.
pub const RMS_NORM_SINK_TAKES_NO_ROWS: Decline = Decline::Unserved {
    why: "a sink takes the norm of at least one row",
};

/// What a plane-scope launch declines when asked to write an encoded output store.
pub const ENCODED_STORE_NEEDS_A_CUBE: Decline = Decline::Unserved {
    why: ENCODED_STORE_NEEDS_CUBE,
};

/// Hardware-independent RMS-norm schedule setting identifying a scope configuration for tuning and
/// candidate selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmsNormSettings {
    /// Cube-scope unit groups (floor serving every float row on every device).
    CubeGroups {
        /// Target units per row group.
        unit_count: NonZeroUsize,
        /// Target groups per cube.
        group_count: NonZeroUsize,
    },
    /// Plane-scope row reduction (one plane per row).
    Plane {
        /// Planes per cube.
        plane_count: NonZeroUsize,
    },
    /// Cube-scope plane-split row reduction (one cube per row).
    Cube {
        /// Target planes splitting each row.
        plane_count: NonZeroUsize,
    },
}

impl RmsNormSettings {
    /// Default cube-groups floor setting (`256` units per group, `1` group per cube).
    pub const FLOOR: Self = Self::CubeGroups {
        unit_count: CubeGroupsRowReduceMicrokernelSettings::DEFAULT.unit_count,
        group_count: NonZeroUsize::MIN,
    };

    /// Converts this schedule setting into the canonical `cubek-compose` [`ScopeSettings`].
    pub fn scope_settings(self) -> ScopeSettings {
        match self {
            Self::CubeGroups {
                unit_count,
                group_count,
            } => ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count: saturate_u32(group_count),
                row_reduce: CubeRowReduceMode::Groups,
                units_per_group_count: Some(unit_count),
                ..CubeCompositionSettings::DEFAULT
            }),
            Self::Plane { plane_count } => ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count: saturate_u32(plane_count),
                ..PlaneCompositionSettings::DEFAULT
            }),
            Self::Cube { plane_count } => ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count: saturate_u32(plane_count),
                row_reduce: CubeRowReduceMode::Plane,
                ..CubeCompositionSettings::DEFAULT
            }),
        }
    }
}

fn saturate_u32(count: NonZeroUsize) -> u32 {
    u32::try_from(count.get()).unwrap_or(u32::MAX)
}

const fn non_zero(count: usize) -> NonZeroUsize {
    NonZeroUsize::MIN.saturating_add(count - 1)
}

const CUBE_GROUP_SETTINGS: [RmsNormSettings; 5] = [
    RmsNormSettings::CubeGroups {
        unit_count: non_zero(256),
        group_count: non_zero(1),
    },
    RmsNormSettings::CubeGroups {
        unit_count: non_zero(64),
        group_count: non_zero(4),
    },
    RmsNormSettings::CubeGroups {
        unit_count: non_zero(16),
        group_count: non_zero(16),
    },
    RmsNormSettings::CubeGroups {
        unit_count: non_zero(1),
        group_count: non_zero(64),
    },
    RmsNormSettings::CubeGroups {
        unit_count: non_zero(1),
        group_count: non_zero(1),
    },
];

const PLANE_SETTINGS: [RmsNormSettings; 4] = [
    RmsNormSettings::Plane {
        plane_count: non_zero(4),
    },
    RmsNormSettings::Plane {
        plane_count: non_zero(1),
    },
    RmsNormSettings::Plane {
        plane_count: non_zero(2),
    },
    RmsNormSettings::Plane {
        plane_count: non_zero(8),
    },
];

impl core::fmt::Display for RmsNormSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeGroups {
                unit_count,
                group_count,
            } => write!(
                f,
                "cube-groups-rms-norm units={unit_count} groups={group_count}"
            ),
            Self::Plane { plane_count } => {
                write!(f, "plane-rms-norm default planes={plane_count}")
            }
            Self::Cube { plane_count } => write!(f, "cube-rms-norm planes={plane_count}"),
        }
    }
}

/// Composable RMS-norm candidate bound to target [`Hardware`] and an [`RmsNormSettings`] schedule.
///
/// Preparation and blueprint caching are served directly by `cubek-compose`'s zero-allocation
/// structural planner cache.
#[derive(Debug, Clone)]
pub struct RmsNormCandidate {
    hw: Hardware,
    settings: RmsNormSettings,
}

impl RmsNormCandidate {
    /// Creates a candidate for `settings` on `hw`.
    pub fn new(settings: RmsNormSettings, hw: &Hardware) -> Self {
        Self {
            hw: hw.clone(),
            settings,
        }
    }

    /// Returns the cube-groups floor candidate that serves every float row on every device.
    pub fn floor(hw: &Hardware) -> Self {
        Self::new(RmsNormSettings::FLOOR, hw)
    }

    /// Lists all cube-groups candidates (default floor first).
    pub fn list_cube_groups(hw: &Hardware) -> Vec<Self> {
        candidates_from(hw, CUBE_GROUP_SETTINGS)
    }

    /// Lists all plane-scope candidates.
    pub fn list_plane(hw: &Hardware) -> Vec<Self> {
        candidates_from(hw, PLANE_SETTINGS)
    }

    /// Lists all cube-plane candidates.
    pub fn list_cube(hw: &Hardware) -> Vec<Self> {
        candidates_from(
            hw,
            CubeRowReduceMicrokernelSettings::TARGETS.map(|mk| RmsNormSettings::Cube {
                plane_count: mk.plane_count,
            }),
        )
    }

    /// Lists every RMS-norm candidate across cube-groups, plane, and cube families.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let mut all = Self::list_cube_groups(hw);
        all.extend(Self::list_plane(hw));
        all.extend(Self::list_cube(hw));
        all
    }

    /// Returns the schedule setting represented by this candidate.
    pub fn settings(&self) -> RmsNormSettings {
        self.settings
    }

    /// Returns the canonical `cubek-compose` [`ScopeSettings`] for this candidate.
    pub fn scope_settings(&self) -> ScopeSettings {
        self.settings.scope_settings()
    }

    /// Purely prepares `problem` through `cubek-compose`'s cached structural planner.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this device cannot run `problem` at this candidate's setting.
    pub fn prepare(&self, problem: &RmsNormRoutineProblem) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(&self.hw, problem, &self.settings.scope_settings())
    }

    /// `input / sqrt(mean(input², last) + epsilon) · weight`, launched on `call.client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands are invalid or this setting cannot run on the device.
    pub fn launch(&self, call: &RmsNormCall) -> Result<TensorHandle, Decline> {
        let tensors = RmsNormTensors::new(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
        )?;
        self.launch_rows(call, tensors)
    }

    /// [`launch`](Self::launch) of `input + residual`, the sum written into `sum` where given.
    ///
    /// # Assumptions
    ///
    /// - `sum` shares no element with another operand.
    ///
    /// # Errors
    ///
    /// As [`launch`](Self::launch), and as [`RmsNormTensors::with_residual`].
    pub fn launch_residual(
        &self,
        call: &RmsNormCall,
        residual: PlainTensor,
        sum: Option<TensorHandle>,
    ) -> Result<TensorHandle, Decline> {
        let tensors = RmsNormTensors::new(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
        )?
        .with_residual(&self.hw, residual, sum)?;
        self.launch_rows(call, tensors)
    }

    /// Launches over tensors already staged, allocating none.
    ///
    /// # Assumptions
    ///
    /// - `tensors` live on this candidate's device.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this setting cannot run on the device.
    pub fn launch_staged<Out: RmsNormRowsOutput<Operand = Bound>>(
        &self,
        tensors: &RmsNormTensors<Out>,
        epsilon: f32,
    ) -> Result<(), Decline> {
        self.launch_buffered(epsilon, tensors, |prepared| tensors.bind_norm(prepared))
    }

    /// [`launch_staged`](Self::launch_staged) into an encoded output.
    ///
    /// # Assumptions
    ///
    /// - As [`launch_staged`](Self::launch_staged).
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this setting cannot encode on the device.
    pub fn launch_staged_encoded(
        &self,
        tensors: &RmsNormTensors<EncodedRows>,
        epsilon: f32,
    ) -> Result<(), Decline> {
        self.launch_on::<EncodedDestination, _>(epsilon, tensors, |prepared| {
            tensors.bind_norm(prepared)
        })
    }

    /// Launches into a caller-allocated contiguous output buffer `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting declines.
    pub fn launch_contiguous(
        &self,
        call: &RmsNormCall,
        out: TensorHandle,
    ) -> Result<TensorHandle, Decline> {
        let tensors = RmsNormTensors::contiguous(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
            out,
        )?;
        self.launch_rows(call, tensors)
    }

    /// Launches into a caller-allocated storage-tiled float output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting declines.
    pub fn launch_tiled(&self, call: &RmsNormCall, out: PlainTensor) -> Result<(), Decline> {
        let tensors = RmsNormTensors::tiled(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
            out,
        )?;
        self.launch_staged(&tensors, call.epsilon)
    }

    /// Launches and encodes into a quantized [`StoredTensor`] output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting cannot encode.
    pub fn launch_encoded(&self, call: &RmsNormCall, out: StoredTensor) -> Result<(), Decline> {
        let tensors = RmsNormTensors::encoded(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
            out,
        )?;
        self.launch_staged_encoded(&tensors, call.epsilon)
    }

    /// Dispatches to [`launch_tiled`](Self::launch_tiled) for floats and
    /// [`launch_encoded`](Self::launch_encoded) for quantized outputs.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] from the selected launch path.
    pub fn launch_into(&self, call: &RmsNormCall, out: StoredTensor) -> Result<(), Decline> {
        match out.read() {
            StoredRead::Float => self.launch_tiled(call, out.into_values()),
            StoredRead::Blocks(_) | StoredRead::ScalesAlong(_) => self.launch_encoded(call, out),
        }
    }

    /// Prepares an [`RmsNormSinkLaunch`] for a caller-supplied destination sink.
    ///
    /// # Errors
    ///
    /// Returns [`RMS_NORM_SINK_TAKES_NO_ROWS`] for empty inputs, or any operand/preparation
    /// decline.
    pub fn sink_launch(&self, call: &RmsNormCall) -> Result<RmsNormSinkLaunch, Decline> {
        let tensors = RmsNormTensors::sink(
            &call.client,
            &self.hw,
            call.input.clone(),
            call.weight.clone(),
        )?;
        if tensors.problem().is_empty() {
            return Err(RMS_NORM_SINK_TAKES_NO_ROWS);
        }
        let prepared = self.prepare(tensors.problem())?;
        let binding = tensors.bind(&prepared)?;
        Ok(RmsNormSinkLaunch::new(
            tensors,
            prepared,
            call.epsilon,
            binding,
        ))
    }

    /// Prepares a sink launch and passes it to `visitor`.
    pub fn visit_sink_launch<V: SinkLaunchVisitor>(
        &self,
        call: &RmsNormCall,
        visitor: V,
    ) -> V::Output {
        visitor.visit(self.sink_launch(call))
    }

    /// Returns the prepared launch metadata and analytical estimate for tuning `key`, or `None`
    /// if declined.
    pub fn prepared(&self, key: &RmsNormKey) -> Option<RmsNormPrepared> {
        let problem = RmsNormRoutineProblem::from(key);
        let prepared = PreparedLaunch::prepare_composable_estimated(
            &self.hw,
            &problem,
            &self.settings.scope_settings(),
            WorkspacePolicy::Absent,
            None,
        )
        .ok()?;
        let mut estimate = prepared.estimate().cloned()?;
        estimate.demand = Some(problem.demand());
        Some(RmsNormPrepared::new(prepared, estimate))
    }
}

impl RmsNormCandidate {
    pub(crate) fn dispatch_prepared<O: DestinationLaunch, Out>(
        tensors: &RmsNormTensors<Out>,
        binding: RmsNormBinding<O::Operand>,
        prepared: &PreparedLaunch,
        epsilon: f32,
    ) -> Result<(), Decline> {
        let elem = tensors.problem().element;
        let accum = ElemType::Float(FloatKind::F32);
        let (residual, sum) = tensors.bind_residual(&binding.launcher, prepared.width())?;
        prepared.execute_raw::<O, StoredTileOperand>(
            tensors.client(),
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::four_inputs_with_optional_f32_scalar(
                    Some(binding.input.arg()),
                    Some(binding.weight.arg()),
                    residual,
                    None,
                    Some(epsilon),
                ),
                elements: [accum, elem, elem, elem],
                output_width_count: prepared.width(),
            },
            None,
            binding.out,
            sum,
            tensors.amax_arg().map(RawOutputsLaunch::atomic_u32),
            None,
        )
    }

    fn prepare_staged<Out>(
        &self,
        tensors: &RmsNormTensors<Out>,
    ) -> Result<PreparedLaunch, Decline> {
        let settings = self.settings.scope_settings();
        match (tensors.amax_problem(), tensors.residual_problem()) {
            (Some(problem), _) => PreparedLaunch::prepare_composable(&self.hw, &problem, &settings),
            (None, Some(problem)) => {
                PreparedLaunch::prepare_composable(&self.hw, &problem, &settings)
            }
            (None, None) => self.prepare(tensors.problem()),
        }
    }

    fn launch_on<O: DestinationLaunch, Out>(
        &self,
        epsilon: f32,
        tensors: &RmsNormTensors<Out>,
        bind: impl FnOnce(&PreparedLaunch) -> Result<RmsNormBinding<O::Operand>, Decline>,
    ) -> Result<(), Decline> {
        if tensors.problem().is_empty() {
            return Ok(());
        }
        let prepared = self.prepare_staged(tensors)?;
        let binding = bind(&prepared)?;
        Self::dispatch_prepared::<O, _>(tensors, binding, &prepared, epsilon)
    }

    fn launch_buffered<Out>(
        &self,
        epsilon: f32,
        tensors: &RmsNormTensors<Out>,
        bind: impl FnOnce(&PreparedLaunch) -> Result<RmsNormBinding<Bound>, Decline>,
    ) -> Result<(), Decline> {
        self.launch_on::<Buffered, _>(epsilon, tensors, |prepared| {
            bind(prepared).map(|binding| binding.map_out(|out| (out, Write::Replace)))
        })
    }

    fn launch_rows(
        &self,
        call: &RmsNormCall,
        tensors: RmsNormTensors,
    ) -> Result<TensorHandle, Decline> {
        self.launch_staged(&tensors, call.epsilon)?;
        Ok(tensors.into_out())
    }
}

impl core::fmt::Display for RmsNormCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}

fn candidates_from<const N: usize>(
    hw: &Hardware,
    settings: [RmsNormSettings; N],
) -> Vec<RmsNormCandidate> {
    settings
        .into_iter()
        .map(|setting| RmsNormCandidate::new(setting, hw))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    use super::{RmsNormCandidate, RmsNormSettings};
    use crate::kernels::RmsNormKey;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    #[test]
    fn every_device_keeps_the_floor() {
        for key in [
            RmsNormKey::new(F16, 2560, 1),
            RmsNormKey::new(F16, 128, 512 * 24),
            RmsNormKey::new(F16, 8192, 1),
        ] {
            for hw in [
                devices::rdna_range(),
                devices::cdna_wave64(),
                devices::h100(),
                devices::wgpu_no_subgroups(),
                devices::cpu_12(),
            ] {
                for floor in RmsNormCandidate::list_cube_groups(&hw) {
                    assert!(floor.prepared(&key).is_some(), "{}", floor.settings());
                }
            }
        }
    }

    #[test]
    fn default_floor_leads_and_no_setting_repeats() {
        let candidates = RmsNormCandidate::list(&devices::strix_halo());
        assert_eq!(candidates[0].settings(), RmsNormSettings::FLOOR);
        let names: HashSet<_> = candidates.iter().map(ToString::to_string).collect();
        assert_eq!(names.len(), candidates.len());
    }

    #[test]
    fn settings_snapping_to_one_launch_prepare_one_launch() {
        fn distinct<P: PartialEq>(prepared: impl Iterator<Item = Option<P>>) -> (usize, usize) {
            let mut seen: Vec<P> = Vec::new();
            let mut listed = 0;
            for launch in prepared {
                listed += 1;
                let launch = launch.expect("the candidate prepares the row");
                if !seen.contains(&launch) {
                    seen.push(launch);
                }
            }
            (seen.len(), listed)
        }
        let hw = devices::h100();

        let key = RmsNormKey::new(F16, 512, 512);
        let (cubes, listed) = distinct(
            RmsNormCandidate::list_cube(&hw)
                .iter()
                .map(|candidate| candidate.prepared(&key)),
        );
        assert!(cubes < listed, "{cubes} launches of {listed} cube settings");

        let key = RmsNormKey::new(F16, 65536, 1);
        let (groups, listed) = distinct(
            RmsNormCandidate::list_cube_groups(&hw)
                .iter()
                .map(|candidate| candidate.prepared(&key)),
        );
        assert!(
            groups < listed,
            "{groups} launches of {listed} cube-groups settings"
        );
    }

    #[test]
    fn prepared_populates_estimate_with_demand_staging_and_work() {
        let hw = devices::h100();
        let key = RmsNormKey::new(F16, 4096, 512);
        let prepared = RmsNormCandidate::floor(&hw)
            .prepared(&key)
            .expect("floor prepares");
        assert!(prepared.estimate().demand.is_some());
        assert!(prepared.estimate().staging.is_some());
        assert!(prepared.estimate().work.is_some());
    }
}
