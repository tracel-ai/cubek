//! Block-scaled tensor-core setting enumeration, lazy first-served short-circuiting, and
//! register/shared-memory probing routed through `cubek-compose`.

use crate::kernels::{
    HypercubeLastArrivalMatmulRoutineSettings, MatmulRoutineProblem, MatmulWorkspaceCapacity,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{BaseRegion, BlockScaledOperands};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{BlockScaledStep, PreparedLaunch, WorkspacePolicy};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::{Hardware, UNIT_REGISTERS, block_scaled_mma};

/// Registers the compiler adds around a plane's lower bound for addressing, loop state, and scale
/// registers.
const ADDRESSING_REGISTERS: u32 = 64;

/// One staged box's shape counted in steps of the instruction's [`BaseRegion`]: a plane's steps of
/// `M`, `N` and `K`, a cube's planes along `M` and `N`, the planes splitting `K`, and the stages
/// in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedShape {
    pub steps: (usize, usize, usize),
    pub planes: (usize, usize),
    pub planes_along_k: usize,
    pub pipelining: Pipelining,
}

/// Enumerates and probes block-scaled tensor-core settings against device shared-memory and
/// register limits.
pub struct BlockScaledSettingProber;

impl BlockScaledSettingProber {
    /// Lists every block-scaled cube-staged setting of `shapes` that fits shared memory and
    /// register limits on `hw`.
    pub fn probe_cube_staged<S: PartialEq>(
        hw: &Hardware,
        shapes: &[StagedShape],
        settings: impl Fn(CubeStagedMatmulMicrokernelSettings) -> S,
        scope_settings: impl Fn(&S) -> ScopeSettings,
    ) -> Vec<S> {
        list_block_scaled_settings(
            hw,
            shapes,
            |microkernel| [settings(microkernel)],
            |setting, problem| probe_cube_staged_setting(hw, &scope_settings(setting), problem),
        )
    }

    /// Lazily evaluates block-scaled cube-staged settings in the exact order of
    /// [`probe_cube_staged`](Self::probe_cube_staged), short-circuiting on the first setting
    /// accepted by `try_prepare` (or on any [`Decline::Broken`]).
    pub fn probe_first_cube_staged<S: PartialEq, R>(
        hw: &Hardware,
        shapes: &[StagedShape],
        settings: impl Fn(CubeStagedMatmulMicrokernelSettings) -> S,
        scope_settings: impl Fn(&S) -> ScopeSettings,
        try_prepare: impl Fn(&S) -> Result<R, Decline>,
    ) -> Result<Option<R>, Decline> {
        first_served_in_block_scaled_settings(
            hw,
            shapes,
            |microkernel| [settings(microkernel)],
            |setting, problem| probe_cube_staged_setting(hw, &scope_settings(setting), problem),
            try_prepare,
        )
    }

    /// Lists every block-scaled hypercube last-arrival setting of `shapes` and `cubes_per_worker`
    /// that fits shared memory (including arrival slots) and register limits on `hw`.
    pub fn probe_hypercube(
        hw: &Hardware,
        shapes: &[StagedShape],
        cubes_per_worker: &[usize],
    ) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
        list_block_scaled_settings(
            hw,
            shapes,
            |cube| expand_hypercube_settings(cube, cubes_per_worker),
            |setting, problem| probe_hypercube_setting(hw, setting, problem),
        )
    }

    /// Lazily evaluates block-scaled hypercube settings in the exact order of
    /// [`probe_hypercube`](Self::probe_hypercube), stopping on the first setting accepted by
    /// `try_prepare`.
    pub fn probe_first_hypercube<R>(
        hw: &Hardware,
        shapes: &[StagedShape],
        cubes_per_worker: &[usize],
        try_prepare: impl Fn(&HypercubeLastArrivalMatmulRoutineSettings) -> Result<R, Decline>,
    ) -> Result<Option<R>, Decline> {
        first_served_in_block_scaled_settings(
            hw,
            shapes,
            |cube| expand_hypercube_settings(cube, cubes_per_worker),
            |setting, problem| probe_hypercube_setting(hw, setting, problem),
            try_prepare,
        )
    }
}

/// Both inputs packed in `form`, their words along `K`, as a block-scaled product of that form
/// reads them. `None` for a form no packed input stores.
fn block_scaled_inputs(form: &BlockScaledOperands) -> Option<MatmulOperands<Option<Packing>>> {
    let scales = match form.scales {
        FloatKind::E4M3 => ScaleDtype::UE4M3,
        FloatKind::UE8M0 => ScaleDtype::UE8M0,
        _ => return None,
    };
    let code = |kind: FloatKind| match kind {
        FloatKind::E2M1x2 => Some(QuantValue::E2M1),
        FloatKind::E4M3 => Some(QuantValue::E4M3),
        FloatKind::E5M2 => Some(QuantValue::E5M2),
        _ => None,
    };
    let block = u8::try_from(form.block_value_count).ok()?;
    let scheme = |value: QuantValue, dims: &[u8], store: QuantStore| {
        let scheme = QuantScheme::new(value, store);
        let blocks = BlockScale::per_block(dims, scales);
        match scales {
            ScaleDtype::UE4M3 => {
                scheme.with_levels([blocks, BlockScale::per_tensor(ScaleDtype::F32)])
            }
            _ => scheme.with_levels([blocks]),
        }
    };
    let packing = |input: MatmulOperand, scheme: QuantScheme| {
        Some(Packing {
            operand: Operand::of_scheme(&scheme, K, input.dimensions())?,
            scheme,
        })
    };
    Some(MatmulOperands {
        lhs: packing(
            MatmulOperand::Lhs,
            scheme(code(form.lhs)?, &[block], QuantStore::PackedU32(0)),
        ),
        rhs: packing(
            MatmulOperand::Rhs,
            scheme(code(form.rhs)?, &[block, 1], QuantStore::PackedU32(1)),
        ),
        out: None,
    })
}

fn probe_cube_staged_setting(
    hw: &Hardware,
    scope_settings: &ScopeSettings,
    problem: &MatmulRoutineProblem,
) -> Option<u32> {
    match PreparedLaunch::prepare_composable(hw, problem, scope_settings) {
        Ok(prepared) => prepared
            .contract_meta()
            .and_then(|meta| meta.registers_per_unit_count),
        Err(decline) if decline.is_broken() => {
            debug_assert!(
                !decline.is_broken(),
                "block_scaled_settings probe hit Broken decline: {decline:?}"
            );
            None
        }
        Err(
            Decline::SharedMemoryPastDevice { .. }
            | Decline::CubePastDevice { .. }
            | Decline::PlanesUnavailable,
        ) => None,
        Err(Decline::Unserved { .. }) => {
            PreparedLaunch::probe_cube_staged_registers(hw, problem, scope_settings)
        }
        Err(_) => None,
    }
}

fn expand_hypercube_settings(
    cube: CubeStagedMatmulMicrokernelSettings,
    cubes_per_worker: &[usize],
) -> impl Iterator<Item = HypercubeLastArrivalMatmulRoutineSettings> + '_ {
    cubes_per_worker
        .iter()
        .filter_map(move |&count| NonZeroUsize::new(count))
        .map(
            move |cubes_per_worker| HypercubeLastArrivalMatmulRoutineSettings {
                microkernel: HypercubeStagedMatmulMicrokernelSettings { cube },
                cubes_per_worker,
            },
        )
}

fn probe_hypercube_setting(
    hw: &Hardware,
    setting: &HypercubeLastArrivalMatmulRoutineSettings,
    problem: &MatmulRoutineProblem,
) -> Option<u32> {
    let probed = problem
        .clone()
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
    PreparedLaunch::prepare_composable_with_workspace(
        hw,
        &probed,
        &setting.scope_settings(),
        WorkspacePolicy::Unbounded,
    )
    .ok()
    .and_then(|prepared| {
        prepared
            .contract_meta()
            .and_then(|meta| meta.registers_per_unit_count)
    })
}

fn list_block_scaled_settings<S, I>(
    hw: &Hardware,
    shapes: &[StagedShape],
    expand: impl Fn(CubeStagedMatmulMicrokernelSettings) -> I,
    prepare: impl Fn(&S, &MatmulRoutineProblem) -> Option<u32>,
) -> Vec<S>
where
    S: PartialEq,
    I: IntoIterator<Item = S>,
{
    let mut listed: Vec<S> = Vec::new();
    for inputs in
        block_scaled_mma(hw).filter_map(|instruction| block_scaled_inputs(&instruction.form))
    {
        let Some(step) = BlockScaledStep::resolve(hw, &inputs) else {
            continue;
        };
        let region = step.region;
        for &shape in shapes {
            let microkernel = in_steps(&region, shape);
            for setting in expand(microkernel) {
                if !listed.contains(&setting)
                    && fits(&region, &inputs, &microkernel, |problem| {
                        prepare(&setting, problem)
                    })
                {
                    listed.push(setting);
                }
            }
        }
    }
    listed
}

fn first_served_in_block_scaled_settings<S, I, R>(
    hw: &Hardware,
    shapes: &[StagedShape],
    expand: impl Fn(CubeStagedMatmulMicrokernelSettings) -> I,
    prepare: impl Fn(&S, &MatmulRoutineProblem) -> Option<u32>,
    try_prepare: impl Fn(&S) -> Result<R, Decline>,
) -> Result<Option<R>, Decline>
where
    S: PartialEq,
    I: IntoIterator<Item = S>,
{
    let mut seen: Vec<S> = Vec::new();
    for inputs in
        block_scaled_mma(hw).filter_map(|instruction| block_scaled_inputs(&instruction.form))
    {
        let Some(step) = BlockScaledStep::resolve(hw, &inputs) else {
            continue;
        };
        let region = step.region;
        for &shape in shapes {
            let microkernel = in_steps(&region, shape);
            for setting in expand(microkernel) {
                if seen.contains(&setting) {
                    continue;
                }
                if !fits(&region, &inputs, &microkernel, |problem| {
                    prepare(&setting, problem)
                }) {
                    continue;
                }
                match try_prepare(&setting) {
                    Ok(found) => return Ok(Some(found)),
                    Err(broken) if broken.is_broken() => return Err(broken),
                    Err(_) => seen.push(setting),
                }
            }
        }
    }
    Ok(None)
}

fn block_scaled_problem(
    inputs: &MatmulOperands<Option<Packing>>,
    m: usize,
    n: usize,
    k: usize,
) -> MatmulRoutineProblem {
    MatmulRoutineProblem::packed(m, n, k, ElemType::Float(FloatKind::F16), *inputs)
}

fn in_steps(region: &BaseRegion, shape: StagedShape) -> CubeStagedMatmulMicrokernelSettings {
    let calls = |count: usize, dimension| {
        NonZeroUsize::new(count * region.instructions(dimension))
            .expect("a step is at least one call")
    };
    let (rows, columns, depth) = shape.steps;
    CubeStagedMatmulMicrokernelSettings {
        plane: PlaneFragmentMatmulMicrokernelSettings {
            along_m: calls(rows, M),
            along_n: calls(columns, N),
            depth: calls(depth, K),
            ..PlaneFragmentMatmulMicrokernelSettings::DEFAULT
        },
        planes: MatmulPlaneLayout::new(shape.planes.0, shape.planes.1),
        planes_along_k: NonZeroUsize::new(shape.planes_along_k).expect("at least one plane"),
        pipelining: shape.pipelining,
        ..CubeStagedMatmulMicrokernelSettings::DEFAULT
    }
}

fn fits(
    region: &BaseRegion,
    inputs: &MatmulOperands<Option<Packing>>,
    microkernel: &CubeStagedMatmulMicrokernelSettings,
    prepare: impl FnOnce(&MatmulRoutineProblem) -> Option<u32>,
) -> bool {
    let (plane, planes) = (&microkernel.plane, &microkernel.planes);
    let extent = |dimension, fragments: NonZeroUsize, count: NonZeroUsize| {
        fragments.get() * region.instruction().along(dimension) * count.get()
    };
    let problem = block_scaled_problem(
        inputs,
        extent(M, plane.along_m, planes.along_m),
        extent(N, plane.along_n, planes.along_n),
        2 * plane.depth.get() * region.instruction().along(K),
    );
    let Some(registers) = prepare(&problem) else {
        return false;
    };
    registers + ADDRESSING_REGISTERS <= UNIT_REGISTERS
}
