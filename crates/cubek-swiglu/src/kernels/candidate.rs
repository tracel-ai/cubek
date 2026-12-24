//! Non-generic standalone SwiGLU candidate ([`SwigluCandidate`]) and settings ([`SwigluSettings`])
//! backed by `cubek-compose`'s canonical cube routine.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, DestinationLaunch};
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings};
use cubek_compose::{KernelOperandsLaunch, LaunchOperands, PreparedLaunch, WorkspacePolicy};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use cubek_microkernel::map::cube::CubeMapMicrokernelSettings;
use cubek_microkernel::row_store::EncodedDestination;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

use crate::kernels::{
    SwigluBinding, SwigluCall, SwigluKey, SwigluPrepared, SwigluRoutineProblem, SwigluTensors,
};

/// Standalone SwiGLU schedule setting: unit-group size, per-unit line count, and groups per cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluSettings {
    /// Microkernel target group and line counts.
    pub microkernel: CubeMapMicrokernelSettings,
    /// Target groups per cube (one row per group).
    pub group_count: NonZeroUsize,
}

impl SwigluSettings {
    /// Default floor setting (`256` units, `4` lines per unit, `1` group per cube).
    pub const DEFAULT: Self = Self {
        microkernel: CubeMapMicrokernelSettings::DEFAULT,
        group_count: NonZeroUsize::MIN,
    };

    /// Constructs a setting with explicit `microkernel` targets and `group_count`.
    pub const fn new(microkernel: CubeMapMicrokernelSettings, group_count: NonZeroUsize) -> Self {
        Self {
            microkernel,
            group_count,
        }
    }

    /// Converts this schedule setting into the canonical `cubek-compose` [`ScopeSettings`].
    pub fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: u32::try_from(self.group_count.get()).unwrap_or(u32::MAX),
            units_per_group_count: Some(self.microkernel.unit_count),
            lines_per_unit_count: Some(self.microkernel.line_count),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for SwigluSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-swiglu {} groups={}",
            self.microkernel, self.group_count
        )
    }
}

/// Composable standalone SwiGLU candidate bound to target [`Hardware`] and a [`SwigluSettings`]
/// schedule.
#[derive(Debug, Clone)]
pub struct SwigluCandidate {
    hw: Hardware,
    settings: SwigluSettings,
}

impl SwigluCandidate {
    /// Creates a candidate for `settings` on `hw`.
    pub fn new(settings: SwigluSettings, hw: &Hardware) -> Self {
        Self {
            hw: hw.clone(),
            settings,
        }
    }

    /// Returns the floor candidate that gates every float row on every device.
    pub fn floor(hw: &Hardware) -> Self {
        Self::new(SwigluSettings::DEFAULT, hw)
    }

    /// Lists all standalone SwiGLU schedule candidates on `hw`, default floor first.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        const FOUR_GROUPS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(3);
        let on = |microkernel, groups| Self::new(SwigluSettings::new(microkernel, groups), hw);
        CubeMapMicrokernelSettings::TARGETS
            .into_iter()
            .map(|microkernel| on(microkernel, NonZeroUsize::MIN))
            .chain([
                on(CubeMapMicrokernelSettings::SHORT_RUNS, FOUR_GROUPS),
                on(CubeMapMicrokernelSettings::LONG_RUNS, FOUR_GROUPS),
            ])
            .collect()
    }

    /// Returns the schedule setting represented by this candidate.
    pub fn settings(&self) -> SwigluSettings {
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
    pub fn prepare(&self, problem: &SwigluRoutineProblem) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(&self.hw, problem, &self.settings.scope_settings())
    }

    /// `silu(gate) ⊙ up` over `call.both`, allocating the output buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands are invalid or this setting declines.
    pub fn launch(&self, call: &SwigluCall) -> Result<TensorHandle, Decline> {
        self.launch_rows(SwigluTensors::new(
            &call.client,
            &self.hw,
            call.both.clone(),
        )?)
    }

    /// Launches into a caller-allocated contiguous output buffer `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting declines.
    pub fn launch_contiguous(
        &self,
        call: &SwigluCall,
        out: TensorHandle,
    ) -> Result<TensorHandle, Decline> {
        self.launch_rows(SwigluTensors::contiguous(
            &call.client,
            &self.hw,
            call.both.clone(),
            out,
        )?)
    }

    /// Launches into a caller-allocated storage-tiled float output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting declines.
    pub fn launch_tiled(&self, call: &SwigluCall, out: PlainTensor) -> Result<(), Decline> {
        let tensors = SwigluTensors::tiled(&call.client, &self.hw, call.both.clone(), out)?;
        self.launch_on::<Buffered, _>(&tensors, |prepared| {
            tensors
                .bind(prepared)
                .map(|binding| binding.map_out(|out| (out, Write::Replace)))
        })
    }

    /// Launches and encodes into a quantized [`StoredTensor`] output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operands or `out` are invalid or this setting cannot encode.
    pub fn launch_encoded(&self, call: &SwigluCall, out: StoredTensor) -> Result<(), Decline> {
        let tensors = SwigluTensors::encoded(&call.client, &self.hw, call.both.clone(), out)?;
        self.launch_on::<EncodedDestination, _>(&tensors, |prepared| tensors.bind(prepared))
    }

    /// Dispatches to [`launch_tiled`](Self::launch_tiled) for floats and
    /// [`launch_encoded`](Self::launch_encoded) for quantized outputs.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] from the selected launch path.
    pub fn launch_into(&self, call: &SwigluCall, out: StoredTensor) -> Result<(), Decline> {
        match out.read() {
            StoredRead::Float => self.launch_tiled(call, out.into_values()),
            StoredRead::Blocks(_) | StoredRead::ScalesAlong(_) => self.launch_encoded(call, out),
        }
    }

    /// Returns the prepared launch metadata and analytical estimate for tuning `key`, or `None`
    /// if declined.
    pub fn prepared(&self, key: &SwigluKey) -> Option<SwigluPrepared> {
        let problem = SwigluRoutineProblem::from(key);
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
        Some(SwigluPrepared::new(prepared, estimate))
    }
}

impl SwigluCandidate {
    fn launch_on<O: DestinationLaunch, Out>(
        &self,
        tensors: &SwigluTensors<Out>,
        bind: impl FnOnce(&PreparedLaunch) -> Result<SwigluBinding<O::Operand>, Decline>,
    ) -> Result<(), Decline> {
        if tensors.problem().is_empty() {
            return Ok(());
        }
        let prepared = self.prepare(tensors.problem())?;
        let binding = bind(&prepared)?;
        let elem = tensors.problem().element;
        let accum = ElemType::Float(FloatKind::F32);
        prepared.execute::<O>(
            tensors.client(),
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::one_input(binding.input.arg()),
                elements: [accum, elem, elem, elem],
                output_width_count: prepared.width(),
            },
            binding.out,
            None,
        )
    }

    fn launch_rows(&self, tensors: SwigluTensors) -> Result<TensorHandle, Decline> {
        self.launch_on::<Buffered, _>(&tensors, |prepared| {
            tensors
                .bind(prepared)
                .map(|binding| binding.map_out(|out| (out, Write::Replace)))
        })?;
        Ok(tensors.into_out())
    }
}

impl core::fmt::Display for SwigluCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    use super::SwigluCandidate;
    use crate::kernels::SwigluKey;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    #[test]
    fn every_device_prepares_every_setting() {
        for key in [
            SwigluKey::new(F16, 8192, 1),
            SwigluKey::new(F16, 2816, 512 * 4),
            SwigluKey::new(F16, 111, 3),
        ] {
            for hw in [
                devices::rdna_range(),
                devices::cdna_wave64(),
                devices::h100(),
                devices::wgpu_no_subgroups(),
                devices::cpu_12(),
            ] {
                for candidate in SwigluCandidate::list(&hw) {
                    assert!(candidate.prepared(&key).is_some(), "{candidate}");
                }
            }
        }
    }

    #[test]
    fn prepared_populates_estimate_with_demand_staging_and_work() {
        let hw = devices::h100();
        let key = SwigluKey::new(F16, 2816, 512);
        let prepared = SwigluCandidate::floor(&hw)
            .prepared(&key)
            .expect("floor prepares");
        assert!(prepared.estimate().demand.is_some());
        assert!(prepared.estimate().staging.is_some());
        assert!(prepared.estimate().work.is_some());
    }
}
