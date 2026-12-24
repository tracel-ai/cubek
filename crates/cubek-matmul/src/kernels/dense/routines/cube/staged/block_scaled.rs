//! The settings a block-scaled product read as stored races, counted in steps of the product.
//!
//! For a prompt's rows, filled by the TMA engine through the tile DSL's transport: four by eight
//! steps on four by two planes, the box a long rhs fills the device with; two by eight, the one a
//! narrower rhs at a prompt's chunk of rows leaves fewer cores idle with; two by four on two by
//! two planes, the small box the narrowest projections take; each two stages in flight. Then four
//! by four steps on two by four planes and two by eight on four by two, three stages in flight,
//! the `128 × 128` boxes that win every Devstral Small 2 projection but its qkv at 512 and 2048
//! rows once the scales reach the instruction a word at a time; its planes store their fragments
//! ([`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)).
//! Then four by four on two by four planes, and two by four on four by two or two by four planes,
//! three stages in flight and the box stored by the TMA engine in one bulk copy, which a
//! contraction of a few thousand finishes sooner with
//! ([`CubeStagedTmaStoredMatmulRoutine`](crate::kernels::CubeStagedTmaStoredMatmulRoutine)). A
//! stage one step deep is one tile of an input in [tile order](cubek_std::layout::tile_order),
//! which a box lands as it lands rows. Filled by the cube's units asynchronously: four by four on
//! two by four planes, three stages in flight, and two by four on four by two planes, two
//! ([`CubeStagedMatmulRoutine`](crate::kernels::CubeStagedMatmulRoutine)).
//!
//! For a decode's rows, one step of rows (the instruction's sixteen, every row a decode holds) by
//! one or two steps of columns, so an rhs of a few thousand columns is hundreds of boxes and every
//! core reads its share of it. Filled by the TMA engine, a stage one step deep, the most one box
//! lands, with three or four stages in flight to keep enough of the rhs in the air. Filled by the
//! units asynchronously, deeper stages: four steps on four planes side by side, or planes sharing
//! each step of `K`, which a projection with few columns and a long `K` keeps busy with, one step
//! deep on four planes where `K` divides no deeper stage.
//!
//! Every box is the one measured best for some Qwen3-4B projection on an RTX PRO 6000, the rhs
//! read back to back from memory as a model step reads it: the prompt's at 512 and 2048 rows, the
//! decode's at one and eight, in rows and in tile order.
//!
//! Apart from the float lists: a block-scaled step contracts four times the float one's `K` from
//! the same bytes, so the boxes that keep it fed are not the float product's, and the float tables
//! race none of them.

use super::base::{CubeStagedBoxTaker, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement};
use crate::kernels::{
    CubeStagedMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineSettings, MATMUL_SCALE_WORDS_IN_TILES, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulView, MatmulWorkspaceCapacity,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{BaseRegion, BlockScaledOperands, Space};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernelSettings, CubeStagedStore, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel,
    PlaneFragmentMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::Grid;
use cubek_std::{Hardware, UNIT_REGISTERS, block_scaled_for, block_scaled_mma};

/// What a cube staged launch reading two packed inputs as stored declines where its planes' step
/// is not whole steps of the block-scaled product
/// ([`block_scaled_step`](CubeStagedMatmulRoutine::block_scaled_step)): a stage would then end
/// inside a load of an input or inside a word of its scales, which the kernel reads whole, past
/// the stage.
pub const MATMUL_BLOCK_SCALED_STEP_UNWHOLE: Decline = Decline::Unserved {
    why: "a block-scaled product read as stored is staged in whole steps of its instruction's \
          region, a word of scales and a load of each input, and this plane's step is not",
};

/// The shape of a setting a block-scaled list races, counted in steps of the product
/// ([`block_scaled_step`](CubeStagedMatmulRoutine::block_scaled_step)): a plane's steps of `M`, `N`
/// and `K` (a stage's depth), the layout of its planes, the planes sharing each step of `K` and the
/// stages in flight.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedShape {
    pub(crate) steps: (usize, usize, usize),
    pub(crate) planes: (usize, usize),
    pub(crate) planes_along_k: usize,
    pub(crate) pipelining: Pipelining,
}

/// Registers the compiler adds around a plane's lower bound
/// ([`registers_per_unit`](cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel::registers_per_unit)):
/// addressing, loop state and the scale registers. A margin rather than a derivation, since the
/// compiler decides it: the four by eight box's bound of 160 compiled to 182 to 246 on `sm_120`.
const ADDRESSING_REGISTERS: u32 = 64;

/// The settings of `shapes` a routine races against a block-scaled product read as stored on `hw`,
/// each the microkernel's `in_steps` handed to `settings`: the lists of every block-scaled
/// instruction the device offers, each over inputs in its form
/// ([`block_scaled_inputs`](CubeStagedMatmulRoutine::block_scaled_inputs)), one after another, a
/// setting two instructions share listed once. A setting is counted in steps, and prepares only on
/// a product whose instruction's step it was counted in. Each is kept where it prepares on a
/// product of its own box, its stages within the device's shared memory and a unit's share of its
/// planes within [`UNIT_REGISTERS`], the compiler's addressing beside it. A device with no
/// block-scaled instruction has no step, and lists none.
///
/// Resource-limit declines (`SharedMemoryPastDevice`, `CubeUnitsPastDevice`, `PlanesUnavailable`)
/// and [`Decline::Broken`] are never bypassed by the unit-fill fallback: only engine-specific
/// `Decline::Unserved` refusals (from the synthetic probe problem lacking tile-order buffers)
/// fall back to sizing the same box and `store` under unit fills.
pub(crate) fn block_scaled_settings<S: PartialEq>(
    hw: &Hardware,
    shapes: &[StagedShape],
    fill: CubeStagedFill,
    store: CubeStagedStore,
    settings: impl Fn(CubeStagedMatmulMicrokernelSettings) -> S,
    prepare: impl Fn(
        &MatmulRoutineProblem,
        &S,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
) -> Vec<S> {
    list_block_scaled_settings(
        hw,
        shapes,
        |microkernel| [settings(microkernel)],
        |microkernel, setting, problem| {
            probe_cube_staged_setting(hw, fill, store, microkernel, setting, problem, &prepare)
        },
    )
}

/// Evaluates block-scaled settings in the exact same order as [`block_scaled_settings`],
/// short-circuiting on the first setting accepted by `try_prepare` (or on any [`Decline::Broken`])
/// so `prepare_first_served` avoids probing the remaining MMA instruction forms and shapes.
pub(crate) fn first_served_block_scaled_settings<S: PartialEq, B>(
    hw: &Hardware,
    shapes: &[StagedShape],
    fill: CubeStagedFill,
    store: CubeStagedStore,
    settings: impl Fn(CubeStagedMatmulMicrokernelSettings) -> S,
    probe_prepare: impl Fn(
        &MatmulRoutineProblem,
        &S,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
    try_prepare: impl Fn(&S) -> Result<(B, Grid), Decline>,
) -> Result<Option<(B, Grid)>, Decline> {
    first_served_in_block_scaled_settings(
        hw,
        shapes,
        |microkernel| [settings(microkernel)],
        |microkernel, setting, problem| {
            probe_cube_staged_setting(
                hw,
                fill,
                store,
                microkernel,
                setting,
                problem,
                &probe_prepare,
            )
        },
        try_prepare,
    )
}

fn probe_cube_staged_setting<S>(
    hw: &Hardware,
    fill: CubeStagedFill,
    store: CubeStagedStore,
    microkernel: &CubeStagedMatmulMicrokernelSettings,
    setting: &S,
    problem: &MatmulRoutineProblem,
    prepare: &impl Fn(
        &MatmulRoutineProblem,
        &S,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline>,
) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)> {
    match prepare(problem, setting) {
        Ok((blueprint, grid)) => {
            closing_k(&blueprint.partitioning, blueprint.microkernel.plane(), grid)
        }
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
            let (read, picked) =
                CubeStagedPlacement::planned(hw, problem, microkernel, fill, store).ok()?;
            let placement = CubeStagedPlacement::taken_by(
                hw,
                &read,
                microkernel,
                CubeOrder::RowMajor,
                fill,
                store,
                picked,
                CubeStagedBoxTaker::Destination,
            )
            .ok()?;
            let (blueprint, grid) = placement.prepare(hw).ok()?;
            closing_k(&blueprint.partitioning, blueprint.microkernel.plane(), grid)
        }
        Err(_) => None,
    }
}

/// The settings of `shapes` [`HypercubeLastArrivalMatmulRoutine`] races against a block-scaled
/// product read as stored on `hw`, each fitted directly through
/// [`HypercubeLastArrivalMatmulRoutine::prepare`] (preserving `cubes_per_worker`, arrival-slot
/// shared memory, and worker-count requirements).
pub(crate) fn block_scaled_hypercube_settings(
    hw: &Hardware,
    shapes: &[StagedShape],
    cubes_per_worker: &[usize],
) -> Vec<HypercubeLastArrivalMatmulRoutineSettings> {
    list_block_scaled_settings(
        hw,
        shapes,
        |cube| expand_hypercube_settings(cube, cubes_per_worker),
        |_, setting, problem| probe_hypercube_setting(hw, setting, problem),
    )
}

/// Lazily evaluates block-scaled hypercube settings in the exact order of
/// [`block_scaled_hypercube_settings`], stopping on the first setting accepted by `try_prepare`.
pub(crate) fn first_served_block_scaled_hypercube_settings<B>(
    hw: &Hardware,
    shapes: &[StagedShape],
    cubes_per_worker: &[usize],
    try_prepare: impl Fn(&HypercubeLastArrivalMatmulRoutineSettings) -> Result<(B, Grid), Decline>,
) -> Result<Option<(B, Grid)>, Decline> {
    first_served_in_block_scaled_settings(
        hw,
        shapes,
        |cube| expand_hypercube_settings(cube, cubes_per_worker),
        |_, setting, problem| probe_hypercube_setting(hw, setting, problem),
        try_prepare,
    )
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
                microkernel:
                    cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings {
                        cube,
                    },
                cubes_per_worker,
            },
        )
}

fn probe_hypercube_setting(
    hw: &Hardware,
    setting: &HypercubeLastArrivalMatmulRoutineSettings,
    problem: &MatmulRoutineProblem,
) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)> {
    use cubek_std::routine::Routine;
    let probed = problem
        .clone()
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
    HypercubeLastArrivalMatmulRoutine::prepare(hw, &probed, setting)
        .ok()
        .and_then(|(blueprint, grid)| {
            closing_k(
                &blueprint.partitioning,
                blueprint.microkernel.cube().plane(),
                grid,
            )
        })
}

/// The `plane` and `grid` a setting prepared its probe with, `None` where its stages reach past
/// the probe's `K`: a stage deeper than its own probe is no box a listing measured.
fn closing_k(
    partitioning: &MatmulPartitioning,
    plane: &PlaneFragmentMatmulMicrokernel,
    grid: Grid,
) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)> {
    (!partitioning.overhangs_blocked_k()).then_some((*plane, grid))
}

/// Shared block-scaled settings enumeration and register/shared-memory fitting across cube-staged
/// and hypercube-last-arrival routines.
fn list_block_scaled_settings<S, I>(
    hw: &Hardware,
    shapes: &[StagedShape],
    expand: impl Fn(CubeStagedMatmulMicrokernelSettings) -> I,
    prepare: impl Fn(
        &CubeStagedMatmulMicrokernelSettings,
        &S,
        &MatmulRoutineProblem,
    ) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)>,
) -> Vec<S>
where
    S: PartialEq,
    I: IntoIterator<Item = S>,
{
    let mut listed: Vec<S> = Vec::new();
    for inputs in block_scaled_mma(hw)
        .filter_map(|instruction| CubeStagedMatmulRoutine::block_scaled_inputs(&instruction.form))
    {
        let Some(region) = CubeStagedMatmulRoutine::block_scaled_step(hw, &inputs) else {
            continue;
        };
        for &shape in shapes {
            let microkernel = in_steps(&region, shape);
            for setting in expand(microkernel) {
                if !listed.contains(&setting)
                    && fits(&region, &inputs, &microkernel, |problem| {
                        prepare(&microkernel, &setting, problem)
                    })
                {
                    listed.push(setting);
                }
            }
        }
    }
    listed
}

fn first_served_in_block_scaled_settings<S, I, B>(
    hw: &Hardware,
    shapes: &[StagedShape],
    expand: impl Fn(CubeStagedMatmulMicrokernelSettings) -> I,
    prepare: impl Fn(
        &CubeStagedMatmulMicrokernelSettings,
        &S,
        &MatmulRoutineProblem,
    ) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)>,
    try_prepare: impl Fn(&S) -> Result<(B, Grid), Decline>,
) -> Result<Option<(B, Grid)>, Decline>
where
    S: PartialEq,
    I: IntoIterator<Item = S>,
{
    let mut seen: Vec<S> = Vec::new();
    for inputs in block_scaled_mma(hw)
        .filter_map(|instruction| CubeStagedMatmulRoutine::block_scaled_inputs(&instruction.form))
    {
        let Some(region) = CubeStagedMatmulRoutine::block_scaled_step(hw, &inputs) else {
            continue;
        };
        for &shape in shapes {
            let microkernel = in_steps(&region, shape);
            for setting in expand(microkernel) {
                if seen.contains(&setting) {
                    continue;
                }
                if !fits(&region, &inputs, &microkernel, |problem| {
                    prepare(&microkernel, &setting, problem)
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

impl CubeStagedMatmulRoutine {
    /// The region of a product of `inputs` on `hw` read as stored ([`BaseRegion`]): the least box
    /// every load of both inputs fills whole (a row of the TMA engine's box, a word of scales)
    /// under the device's largest block-scaled instruction over them. `None` on a device that
    /// offers none. An input in rows and one in [tile order](cubek_std::layout::tile_order) step
    /// alike, and a load on such a device stores in this step.
    pub fn block_scaled_step(
        hw: &Hardware,
        inputs: &MatmulOperands<Option<Packing>>,
    ) -> Option<BaseRegion> {
        let (lhs, rhs) = (inputs.lhs?, inputs.rhs?);
        let instruction = block_scaled_for(
            hw,
            (&lhs.scheme, lhs.operand.scale(K)?),
            (&rhs.scheme, rhs.operand.scale(K)?),
        )
        .next()?;
        let operands = inputs.map(|_, packing| packing.map_or(Operand::plain(), |p| p.operand));
        let elements = MatmulOperands {
            lhs: instruction.shape.a_type,
            rhs: instruction.shape.b_type,
            out: instruction.shape.a_type,
        };
        let shape = Space::new(&[
            (M, instruction.shape.m as usize),
            (N, instruction.shape.n as usize),
            (K, instruction.shape.k as usize),
        ]);
        Some(
            BaseRegion::new(&operands.vector_region(hw, &elements), shape)
                .divided_by(operands.rhs.tma_row(elements.rhs)),
        )
    }

    /// Whether `plane`, reading `inputs` as stored on `hw`, steps whole numbers of the product's
    /// step ([`block_scaled_step`](Self::block_scaled_step)) along `M`, `N` and `K`.
    ///
    /// # Errors
    ///
    /// [`MATMUL_BLOCK_SCALED_STEP_UNWHOLE`] where it does not, or where the device offers no
    /// block-scaled instruction over `inputs` to step in; [`MATMUL_SCALE_WORDS_IN_TILES`] off TMA
    /// when an instruction step reads fewer scales than one packed word and an input keeps its
    /// scales in tiles (whose non-TMA direct binding vectorizes by a full scale word).
    pub(crate) fn check_block_scaled_step(
        hw: &Hardware,
        inputs: &MatmulOperands<Option<Packing>>,
        plane: &PlaneFragmentMatmulMicrokernel,
        by_tma: bool,
    ) -> Result<(), Decline> {
        let region = Self::block_scaled_step(hw, inputs).ok_or(MATMUL_BLOCK_SCALED_STEP_UNWHOLE)?;
        let instruction = plane.instruction();
        let [(_, m), (_, n), (_, k)] = instruction.shape();
        if !by_tma
            && instruction
                .form()
                .is_some_and(|form| k < PlaneFragmentInstruction::scale_word_values(form))
            && MatmulOperand::INPUTS.into_iter().any(|which| {
                inputs
                    .get(which)
                    .as_ref()
                    .and_then(|packing| packing.operand.tile_order())
                    .is_some_and(TileOrder::scales_in_tiles)
            })
        {
            return Err(MATMUL_SCALE_WORDS_IN_TILES);
        }
        let grid = plane.grid();
        let step = [
            (M, grid.along_m.get() * m),
            (N, grid.along_n.get() * n),
            (K, grid.depth.get() * k),
        ];
        match step
            .into_iter()
            .all(|(dimension, extent)| extent % region.along(dimension) == 0)
        {
            true => Ok(()),
            false => Err(MATMUL_BLOCK_SCALED_STEP_UNWHOLE),
        }
    }

    /// Both inputs packed in `form`, their words along `K`, as a block-scaled product of that form
    /// reads them: the `[m, k]` one as a row-major quantizer writes it, the `[k, n]` one as a
    /// checkpoint packs it and as tile order stores it, each under a per-tensor `f32` above its
    /// block scales where the scales are a ratio (`ue4m3`'s) rather than a magnitude. `None` for a
    /// form no packed input stores: codes no scheme packs, or a scale type no scheme names.
    pub fn block_scaled_inputs(
        form: &BlockScaledOperands,
    ) -> Option<MatmulOperands<Option<Packing>>> {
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
}

/// `m` rows by `n` columns `k` deep of `inputs`, into an `f16` output: what
/// [`block_scaled_settings`] prepares its boxes on.
fn block_scaled_problem(
    inputs: &MatmulOperands<Option<Packing>>,
    m: usize,
    n: usize,
    k: usize,
) -> MatmulRoutineProblem {
    MatmulRoutineProblem::packed(m, n, k, ElemType::Float(FloatKind::F16), *inputs)
}

/// A setting of `shape`, its planes reaching their stages through the tile DSL's transport, which
/// reads the rows a box lands swizzled.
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

/// Whether `microkernel`'s settings, prepared by `prepare`, prepare a product of their own box,
/// two stages deep, and a unit's share of their planes fits its registers.
fn fits(
    region: &BaseRegion,
    inputs: &MatmulOperands<Option<Packing>>,
    microkernel: &CubeStagedMatmulMicrokernelSettings,
    prepare: impl FnOnce(&MatmulRoutineProblem) -> Option<(PlaneFragmentMatmulMicrokernel, Grid)>,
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
    let Some((plane_mk, grid)) = prepare(&problem) else {
        return false;
    };
    let item = MatmulView::new(&problem, CubeStagedMatmulRoutine::ROWS_KIND)
        .expect(MatmulView::PREPARED)
        .work_item()
        .as_stored()
        .expect("a block-scaled product is read as stored");
    let registers = plane_mk.registers_per_unit(&item, grid.planes().width);
    registers + ADDRESSING_REGISTERS <= UNIT_REGISTERS
}
