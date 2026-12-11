//! What every cube staged routine shares: its blueprint, how it places and resolves its
//! microkernel, its widths, its estimate and its launch. The routines differ only in who fills
//! the stages and who stores the box, which the microkernel carries, and in the problems those
//! engines refuse, which each routine checks between [`CubeStagedPlacement::new`] and
//! [`CubeStagedPlacement::prepare`].

use super::kernel::cube_staged_matmul_kernel;
use crate::kernels::dense::routines::hypercube::hypercube_last_arrival_matmul_kernel;
use crate::kernels::{
    CubeStagedMatmulRoutine, HypercubeLastArrivalMatmulRoutine, MATMUL_INDEX_UNREAD_BY_TMA,
    MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_TILE_LANDS_NO_TMA_BOX, MatmulBinding, MatmulBlueprint, MatmulLanding,
    MatmulLastArrivalBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors, MatmulView,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{
    CopyEngine, Decline, DestinationLaunch, MemoryKind, MoveDestination, MoveFill, MoveSource,
    TensorMapFacts, TmaStored, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::RowChunks;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedBoxDecline, CubeStagedFill, CubeStagedMicrokernel, CubeStagedMicrokernelSettings,
    CubeStagedNeighbours, CubeStagedResolved, CubeStagedStore, CubeStagedTmaDecline,
    CubeStagedTmaStoreDecline, CubeStagedWindowPlacement, MatmulCubeSpace, MatmulCubeWrite,
};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMicrokernel;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDim, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulWorkItem,
};
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{K, KB, KI, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};
use std::borrow::Cow;

/// The cube routines' blueprint: how a stage its microkernel walks holds its cells is the one
/// layout of shared memory that depends on the problem; the rest is the microkernel's.
pub type CubeStagedMatmulRoutineBlueprint = MatmulBlueprint<CubeStagedMicrokernel, StageStorage>;

/// The word of shared memory each cube's last arrival learns its count in, beside its
/// microkernel's ([`LastArrival::hand_on`](cubecl::tile::launch::LastArrival::hand_on)).
const ARRIVAL_SLOT_BYTES: usize = core::mem::size_of::<u32>();

/// What a split-K staged launch declines when asked for a layout or structure last-arrival
/// sharing does not serve.
const MATMUL_SPLIT_K_UNSUPPORTED: Decline = Decline::Unserved {
    why: "split-K staged matmul requires unindexed, ungrouped, single-role row-major boxes with \
          independent planes along K",
};

/// What the TMA engine and split-K last-arrival merge move for a cube staged kernel, bound beside
/// its operands: nothing where its units or the copy engine fill the stages, its fragments store
/// the box, and one cube owns each output box.
pub struct CubeStagedTmaBinding {
    /// The lhs's and the rhs's tensor maps the engine fills the stages from, read in place of the
    /// bound inputs, where it fills them.
    pub inputs: Option<(TileTensorLaunch, TileTensorLaunch)>,
    /// The output's tensor map the engine stores the box through, written in place of the bound
    /// output, where it stores it.
    pub output: Option<TileTensorLaunch>,
    /// The slots and arrival counters cubes sharing boxes along `K` merge through, where
    /// `partitioning.shares_boxes()` is true.
    pub last_arrival: Option<MatmulLastArrivalBinding>,
}

/// Resolves the target cube count for a split-K staged launch from `hw` and `cubes_per_worker`,
/// declining cleanly where the device or problem cannot share boxes by last arrival.
fn shared_cubes_target(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &CubeStagedMicrokernelSettings,
    cube_order: CubeOrder,
    fill: CubeStagedFill,
    cubes_per_worker: Option<NonZeroUsize>,
) -> Result<Option<NonZeroUsize>, Decline> {
    let Some(per) = cubes_per_worker else {
        return Ok(None);
    };
    problem.check_unindexed()?;
    if problem.grouped_rows().is_some()
        || problem.roles.count() > 1
        || cube_order != CubeOrder::RowMajor
        || settings.planes_along_k.get() > 1
        || fill.filling_planes > 0
    {
        return Err(MATMUL_SPLIT_K_UNSUPPORTED);
    }
    if !hw.properties.features.device_memory_scope {
        return Err(Decline::Unserved {
            why: HypercubeStagedMicrokernel::DECLINE,
        });
    }
    let workers = hw
        .workers()
        .and_then(|workers| NonZeroUsize::new(workers as usize))
        .ok_or(HypercubeLastArrivalMatmulRoutine::UNSIZED)?;
    Ok(Some(workers.saturating_mul(per)))
}

/// How a cube staged routine fills its stages, prepared by [`prepare_filled`]: the TMA engine
/// from tensor maps it binds where it lands every stage, the units or the copy engine the tile
/// picks otherwise ([`CubeStagedFill::on`]). The engine lands its stages swizzled and drains
/// its box whole whatever the settings' layout and scratch, so only settings asking the default
/// of both try it: another landed by the engine would build the same kernel twice.
pub(crate) fn prepare_on_engine(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &CubeStagedMicrokernelSettings,
    cube_order: CubeOrder,
    cubes_per_worker: Option<NonZeroUsize>,
) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
    let lands_as_asked = settings.stage_layout == CubeStagedMicrokernelSettings::SWIZZLED
        && settings.scratch == CubeStagedMicrokernelSettings::DEFAULT.scratch;
    if hw.bulk_tensor_copy() && lands_as_asked {
        match prepare_filled(
            hw,
            problem,
            settings,
            cube_order,
            CubeStagedFill::BY_TMA,
            cubes_per_worker,
        ) {
            Ok(prepared) => return Ok(prepared),
            Err(decline) if decline.is_broken() => return Err(decline),
            Err(_) => {}
        }
    }
    prepare_filled(
        hw,
        problem,
        settings,
        cube_order,
        CubeStagedFill::on(hw),
        cubes_per_worker,
    )
}

/// A cube staged launch of `settings` in `cube_order`, its stages filled as `fill` says and its
/// fragments storing the box, the TMA engine checked against the stages it lands where it fills
/// them ([`CubeStagedPlacement::check_tma_fill`]). When `cubes_per_worker` is `Some`, boxes are
/// shared along `K` across a fixed grid of `workers * cubes_per_worker` cubes and merged by last
/// arrival.
pub(crate) fn prepare_filled(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &CubeStagedMicrokernelSettings,
    cube_order: CubeOrder,
    fill: CubeStagedFill,
    cubes_per_worker: Option<NonZeroUsize>,
) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
    let shared_cubes =
        shared_cubes_target(hw, problem, settings, cube_order, fill, cubes_per_worker)?;
    let store = CubeStagedStore::Fragments;
    // The problem its microkernel plans on, every packed input read as it reads it.
    let (read, picked) = CubeStagedPlacement::planned(hw, problem, settings, fill, store)?;
    let placement = CubeStagedPlacement::taken_by(
        hw,
        &read,
        settings,
        cube_order,
        fill,
        store,
        picked,
        CubeStagedBoxTaker::Engine,
        shared_cubes,
    )?;
    if fill.engine == CopyEngine::Tma {
        placement.check_tma_fill(hw)?;
    }
    placement.prepare(hw)
}

/// A cube staged microkernel picked for a problem, placed one cube a box over it and resolved:
/// what each cube staged routine's `prepare` computes alike, before it checks its own engines.
pub(crate) struct CubeStagedPlacement<'a> {
    problem: &'a MatmulRoutineProblem,
    view: MatmulView<'a>,
    item: MatmulWorkItem,
    cube_order: CubeOrder,
    shared_cubes: Option<NonZeroUsize>,
    /// The item its planes contract ([`CubeStagedMicrokernel::contracted`]).
    pub(crate) contracted: MatmulWorkItem,
    /// Its microkernel, resolved against the box it was placed in.
    pub(crate) resolved: CubeStagedResolved,
    /// The box one cube covers.
    pub(crate) cube_space: MatmulCubeSpace,
}

impl<'a> CubeStagedPlacement<'a> {
    /// The first of `settings`' microkernels on `hw` for `problem`, its stages filled by `fill`
    /// and its box stored by `store`, placed one cube a box in `cube_order` and resolved. A
    /// microkernel decoding a packed input reads it in whole steps ([`MatmulView::check_reads`]);
    /// one on the block-scaled instruction steps whole steps of its product
    /// ([`CubeStagedMatmulRoutine::check_block_scaled_step`]).
    /// A box the TMA engine stores is checked before resolving, which sizes the shared memory it
    /// is drained into ([`CubeStagedTmaStoreDecline`]).
    /// A stage the TMA engine fills lands as it lies, so there a float product's planes read
    /// their stages undecoded, never rounded by the units on the way in.
    pub(crate) fn new(
        hw: &Hardware,
        problem: &'a MatmulRoutineProblem,
        settings: &CubeStagedMicrokernelSettings,
        cube_order: CubeOrder,
        fill: CubeStagedFill,
        store: CubeStagedStore,
        picked: Option<CubeStagedMicrokernel>,
    ) -> Result<Self, Decline> {
        let taker = CubeStagedBoxTaker::Engine;
        Self::taken_by(
            hw, problem, settings, cube_order, fill, store, picked, taker, None,
        )
    }

    /// As [`new`](Self::new), the box it drains whole into shared memory under
    /// [`CubeStagedStore::Tma`] taken out of it by `taker`: checked as the TMA engine stores it
    /// ([`CubeStagedTmaStoreDecline`]), or only as a box that drains whole
    /// ([`CubeStagedBoxDecline`]) where the destination the kernel is launched through reads it.
    /// When `shared_cubes` is `Some`, cubes share boxes along `K` through last-arrival slots.
    #[expect(
        clippy::too_many_arguments,
        reason = "a placement is its problem, its settings and its engines, who takes its box, and optional split-K grid"
    )]
    pub(crate) fn taken_by(
        hw: &Hardware,
        problem: &'a MatmulRoutineProblem,
        settings: &CubeStagedMicrokernelSettings,
        cube_order: CubeOrder,
        fill: CubeStagedFill,
        store: CubeStagedStore,
        picked: Option<CubeStagedMicrokernel>,
        taker: CubeStagedBoxTaker,
        shared_cubes: Option<NonZeroUsize>,
    ) -> Result<Self, Decline> {
        let view = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        let microkernel = match picked {
            Some(microkernel) => microkernel,
            None => Self::pick(hw, &item, settings, fill, store)?,
        };
        if microkernel.decoded().is_some() {
            view.check_reads(hw)?;
        }
        if microkernel.plane.instruction.block_scaled() {
            CubeStagedMatmulRoutine::check_block_scaled_step(
                hw,
                &item.packings(),
                &microkernel.plane,
            )?;
        }
        let contracted = microkernel.contracted(&item);
        // The planes cut the roles before the cubes are placed in them.
        if let Some(decline) =
            CubeStagedBoxDecline::of_planes(microkernel.planes, problem.roles.count())
        {
            return Err(decline.into());
        }
        let cube_space = match shared_cubes {
            Some(cubes) => view
                .shared_partitioning(
                    microkernel.tiling_in(problem.roles.count()),
                    &[item.dimensions.m, item.dimensions.n],
                    cubes,
                )
                .cube_space(),
            None => view
                .partitioning(
                    microkernel.tiling_in(problem.roles.count()),
                    &[item.dimensions.m, item.dimensions.n],
                    cube_order,
                    MatmulView::ONE_CUBE_A_BOX,
                )
                .cube_space(),
        };
        match (store, taker) {
            (CubeStagedStore::Fragments, _) => {}
            (CubeStagedStore::Tma, CubeStagedBoxTaker::Engine) => {
                check_tma_store(hw, problem, &contracted, &cube_space, &microkernel)?
            }
            (CubeStagedStore::Tma, CubeStagedBoxTaker::Destination) => {
                check_box(&cube_space, &microkernel)?
            }
        }
        let packings = item.packings();
        let neighbours = match shared_cubes {
            Some(_) => CubeStagedNeighbours {
                windows: CubeStagedWindowPlacement::BesideStages,
                routine_bytes: ARRIVAL_SLOT_BYTES,
            },
            None => CubeStagedNeighbours::NONE,
        };
        let resolved =
            microkernel.resolve(hw, &contracted, packings, &cube_space, neighbours)?;
        Ok(Self {
            problem,
            view,
            item,
            cube_order,
            shared_cubes,
            contracted,
            resolved,
            cube_space,
        })
    }

    /// The problem `settings`' microkernel plans and is bound on, its stages filled by `fill` and
    /// its box stored by `store`: `problem` with every packed input read as that microkernel reads
    /// it ([`MatmulMicrokernel::planned_space`]), which [`new`](Self::new) then places. Beside it,
    /// the microkernel, where `problem` is read as it was stated, so `new` need not pick it again.
    pub(crate) fn planned<'p>(
        hw: &Hardware,
        problem: &'p MatmulRoutineProblem,
        settings: &CubeStagedMicrokernelSettings,
        fill: CubeStagedFill,
        store: CubeStagedStore,
    ) -> Result<(Cow<'p, MatmulRoutineProblem>, Option<CubeStagedMicrokernel>), Decline> {
        let item = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)?.work_item();
        let microkernel = Self::pick(hw, &item, settings, fill, store)?;
        Ok(match problem.read_as(microkernel.planned_space()) {
            Cow::Borrowed(stated) => (Cow::Borrowed(stated), Some(microkernel)),
            read => (read, None),
        })
    }

    /// The first of `settings`' microkernels on `hw` for `item`, its stages filled by `fill` and its
    /// box stored by `store`, summed as `item` sums. An operand the TMA engine lands is read in the
    /// instruction the tile layer picks for landed operands: the planes take the first candidate
    /// whose sum it opens, as it opens it.
    fn pick(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMicrokernelSettings,
        fill: CubeStagedFill,
        store: CubeStagedStore,
    ) -> Result<CubeStagedMicrokernel, Decline> {
        CubeStagedMicrokernel::admits(item)?;
        let landed = fill.engine == CopyEngine::Tma;
        CubeStagedMicrokernel::candidates(hw, item, settings)
            .filter(|candidate| !landed || item.blocks.is_some() || candidate.decoded().is_none())
            .find_map(|candidate| {
                CubeStagedMicrokernel {
                    fill,
                    store,
                    ..candidate
                }
                .summed(hw, item)
            })
            .ok_or(Decline::Unserved {
                why: CubeStagedMicrokernel::decline(settings),
            })
    }

    fn microkernel(&self) -> &CubeStagedMicrokernel {
        &self.resolved.microkernel
    }

    /// Whether the TMA engine can fill its stages: the device has it ([`CopyEngine::runs_on`]),
    /// a box lands each stage as its instruction reads it, in the roles the weight is laid in
    /// ([`CubeStagedTmaDecline`]), the operands are read through no index, no input's rows are
    /// one element wide, and the tile would move every input it binds as a plain buffer by the
    /// TMA engine too ([`tile_engine`](Self::tile_engine)).
    pub(crate) fn check_tma_fill(&self, hw: &Hardware) -> Result<(), Decline> {
        let microkernel = self.microkernel();
        CopyEngine::Tma.runs_on(&hw.properties)?;
        let orders = microkernel.plane.orders;
        let laid = self
            .problem
            .inputs
            .rhs
            .operand
            .tile_order()
            .map_or(ColumnRoles::Single, TileOrder::roles);
        let columns = self.problem.n * self.problem.roles.count();
        if let Some(decline) = CubeStagedTmaDecline::new(
            &self.contracted,
            &self.problem.buffers(orders),
            &self.cube_space,
            microkernel,
            (laid, columns),
        ) {
            return Err(decline.into());
        }
        if self.problem.index.is_some() {
            return Err(MATMUL_INDEX_UNREAD_BY_TMA);
        }
        let one_element_rows = MatmulOperand::INPUTS.into_iter().any(|operand| {
            self.problem
                .rows_one_element_wide(operand, orders.get(operand))
        });
        if one_element_rows {
            return Err(MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA);
        }
        let unlanded = MatmulOperand::INPUTS
            .into_iter()
            .filter(|&operand| self.plain_binding(operand))
            .any(|operand| self.tile_engine(hw, operand) != CopyEngine::Tma);
        match unlanded {
            true => Err(MATMUL_TILE_LANDS_NO_TMA_BOX),
            false => Ok(()),
        }
    }

    /// The engine the tile moves `operand` into its stage with on `hw`, bound as a tensor map
    /// over its buffer as the launch binds it ([`Hardware::stage_engine`]): the one place the
    /// launch's choice of the TMA engine asks the tile's.
    pub(crate) fn tile_engine(&self, hw: &Hardware, operand: MatmulOperand) -> CopyEngine {
        let (source, destination) = self.tma_move(operand);
        hw.stage_engine(&source, &destination)
    }

    /// What the tile reads of `operand`'s move into its stage to choose the engine that makes it,
    /// bound as a tensor map over its buffer, one element a line, as
    /// [`CubeStagedFill::vectorize`] binds it.
    fn tma_move(&self, operand: MatmulOperand) -> (MoveSource, MoveDestination) {
        let microkernel = self.microkernel();
        let orders = microkernel.plane.orders;
        let element = self.contracted.elements.get(operand);
        let bits = element.size_bits().max(1);
        let buffers = self.problem.buffers(orders);
        let aligned = buffers
            .alignments
            .get(operand)
            .admits((TMA_ALIGNMENT_BYTES * 8 / bits).max(1));
        let alignment_bytes = match aligned {
            true => TMA_ALIGNMENT_BYTES,
            false => bits.div_ceil(8),
        };
        let stored_tiles = buffers
            .stored_tiles
            .get(operand)
            .map(|tile| vec![(K, tile.columns)])
            .unwrap_or_default();
        let source = MoveSource {
            memory: MemoryKind::Global,
            fill: MoveFill::AsStored,
            line_bits: bits,
            edge: None,
            lies_in_order: true,
            tensor_map: Some(TensorMapFacts {
                batched: self.cube_space.batched,
                inner_contiguous: true,
                start_alignment_bytes: alignment_bytes,
                row_stride_bytes: alignment_bytes,
                stored_tiles,
            }),
        };
        let destination = MoveDestination {
            memory: MemoryKind::Shared,
            space: microkernel
                .stage(&self.cube_space)
                .operand_space(operand, orders),
            line_bits: bits,
            element,
        };
        (source, destination)
    }

    /// Whether `operand` is bound as a plain buffer, which the tile's facts of a tensor map
    /// describe: a float product's input, stored in no tiles. A packed or tiled input lands
    /// through descriptors over its tiles, which only the launch builds.
    fn plain_binding(&self, operand: MatmulOperand) -> bool {
        let orders = self.microkernel().plane.orders;
        self.contracted.blocks.is_none()
            && self
                .problem
                .buffers(orders)
                .stored_tiles
                .get(operand)
                .is_none()
    }

    /// Its launch: launched beside the planes its fill sets aside, on a grid of the box's cubes,
    /// its blueprint's widths a float product's or a block-split space's.
    pub(crate) fn prepare(
        self,
        hw: &Hardware,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
        let Self {
            problem,
            view,
            item,
            cube_order,
            shared_cubes,
            resolved,
            cube_space,
            ..
        } = self;
        let microkernel = resolved.microkernel;
        let inside = microkernel.launch_tiling_in(cube_space.roles());
        let partitioning = match shared_cubes {
            Some(cubes) => view.shared_partitioning(
                inside.clone(),
                &[item.dimensions.m, item.dimensions.n],
                cubes,
            ),
            None => view.partitioning(
                inside.clone(),
                &[item.dimensions.m, item.dimensions.n],
                cube_order,
                MatmulView::ONE_CUBE_A_BOX,
            ),
        };
        if shared_cubes.is_none() {
            partitioning.check_groups_boxed(&inside)?;
        }
        // Only a block-split space has `KB` and `KI` to ask about: a float product's has `K`, and
        // masks its reads past it.
        let past_k = || {
            [KB, KI]
                .into_iter()
                .any(|dimension| partitioning.as_tile().overhangs(dimension))
        };
        if item.blocks.is_some() && past_k() {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let storage = resolved.storage;
        let blueprint = match item.blocks {
            None => float_blueprint(
                hw,
                problem,
                microkernel,
                partitioning,
                storage,
                shared_cubes.is_some(),
            ),
            Some(_) => blueprint_in_blocks(hw, problem, &item, microkernel, partitioning, storage),
        }?;
        let ring = blueprint.microkernel.pipelining.stage_count() > 1;
        if problem.inputs.rhs.outer_spread == OuterScaleSpread::PerSlabRow && ring {
            return Err(CubeStagedMatmulRoutine::ROW_SCALES_IN_A_RING);
        }
        Ok((blueprint, grid))
    }
}

/// Whether the TMA engine can store `microkernel`'s box of `problem`, stated as `contracted`, in
/// the box `cube_space`, each cube writing its own box once ([`CubeStagedTmaStoreDecline`]), the
/// output's rows more than one element wide.
fn check_tma_store(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMicrokernel,
) -> Result<(), Decline> {
    let orders = microkernel.plane.orders;
    if let Some(decline) = CubeStagedTmaStoreDecline::new(
        hw,
        contracted,
        &problem.buffers(orders),
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes,
        microkernel.planes_along_k,
    ) {
        return Err(decline.into());
    }
    match problem.rows_one_element_wide(MatmulOperand::Out, orders.out) {
        true => Err(MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA),
        false => Ok(()),
    }
}

/// Whether `microkernel`'s box in the space `cube_space` drains whole into shared memory, each
/// cube writing its own box once, for a destination to read it there ([`CubeStagedBoxDecline`]).
fn check_box(
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMicrokernel,
) -> Result<(), Decline> {
    match CubeStagedBoxDecline::new(
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes,
        microkernel.planes_along_k,
    ) {
        Some(decline) => Err(decline.into()),
        None => Ok(()),
    }
}

/// Who takes a cube's box out of the shared memory it drains into under
/// [`CubeStagedStore::Tma`]: what a placement checks of the box before it sizes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CubeStagedBoxTaker {
    /// The TMA engine, storing it into the output buffer through a descriptor.
    Engine,
    /// The destination the kernel is launched through, reading it out of shared memory itself.
    Destination,
}

/// What every cube staged routine's cubes access: nothing of the routine's own, which only walks
/// the cubes; its microkernel makes every access.
pub(crate) fn vectorize(
    microkernel: &CubeStagedMicrokernel,
    partitioning: &MatmulPartitioning,
    vectorization: &mut Vectorization<MatmulOperand>,
) {
    assert_eq!(
        partitioning.as_tile().fillers() as usize,
        microkernel.fill.filling_planes,
        "a cube is launched over its launch tiling, beside the planes its fill sets aside"
    );
    microkernel.vectorize(&partitioning.cube_space(), vectorization);
}

/// What every cube staged routine's estimate is: nothing of its own, since it only distributes the
/// cubes and its microkernel walks the whole of every cube's box. Over a block-split space, its
/// own staging and its planes' work (`estimate_in_blocks`).
pub(crate) fn estimate(
    problem: &MatmulRoutineProblem,
    blueprint: &CubeStagedMatmulRoutineBlueprint,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let item = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)
        .expect(MatmulView::PREPARED)
        .work_item();
    if blueprint.partitioning.shares_boxes() {
        let cubes = grid.cubes().expect("a static grid") as usize;
        let run = HypercubeLastArrivalMatmulRoutine::one_run(&blueprint.partitioning, cubes);
        let hypercube = HypercubeStagedMicrokernel {
            cube: blueprint.microkernel,
        };
        match item.blocks {
            None => hypercube.estimate(&item, &run.cube_space(), grid.planes(), estimate),
            Some(_) => {
                let run_space = run.cube_space().space;
                estimate_in_blocks(
                    problem,
                    &item,
                    &blueprint.microkernel,
                    &run,
                    run_space.along(KB) * run_space.along(KI),
                    grid,
                    estimate,
                );
                hypercube.count_carry(&item, run.cells() as u64, estimate);
            }
        }
        return;
    }
    match item.blocks {
        None => blueprint.microkernel.estimate(
            &item,
            &blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        ),
        Some(_) => estimate_in_blocks(
            problem,
            &item,
            &blueprint.microkernel,
            &blueprint.partitioning,
            problem.k,
            grid,
            estimate,
        ),
    }
}

/// What the TMA engine and split-K last-arrival merge move for every cube staged routine, bound
/// under `launcher`: the tensor maps it fills the stages from, where the fill's engine is the TMA
/// engine, the one it stores the box through, where the store is, and the last-arrival slots and
/// counters where cubes share boxes along `K`.
///
/// # Errors
///
/// [`Decline::Broken`] where a descriptor or arrival slot finds false what `prepare` claimed of
/// the stage or the output.
pub(crate) fn bind_extras<Out: MatmulOutput>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    blueprint: &CubeStagedMatmulRoutineBlueprint,
) -> Result<CubeStagedTmaBinding, Decline> {
    let inputs = bind_tma_inputs(tensors, launcher, blueprint)?;
    let output = match blueprint.microkernel.store {
        CubeStagedStore::Fragments => None,
        CubeStagedStore::Tma => Some(tensors.tma_output(&blueprint.partitioning.stage())?),
    };
    let last_arrival = match blueprint.partitioning.shares_boxes() {
        true => Some(tensors.bind_last_arrival(blueprint, launcher)?),
        false => None,
    };
    Ok(CubeStagedTmaBinding {
        inputs,
        output,
        last_arrival,
    })
}

/// The tensor maps the TMA engine fills the stages from, bound under `launcher`, where the fill's
/// engine is the TMA engine; none where it is not.
///
/// # Errors
///
/// [`Decline::Broken`] where a descriptor finds false what `prepare` claimed of the stage.
pub(crate) fn bind_tma_inputs<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    blueprint: &CubeStagedMatmulRoutineBlueprint,
) -> Result<Option<(TileTensorLaunch, TileTensorLaunch)>, Decline> {
    let stage = blueprint.partitioning.stage();
    let inputs = match blueprint.microkernel.fill.engine {
        CopyEngine::Units | CopyEngine::AsyncCopy | CopyEngine::LoadMatrix => None,
        // A packed product's inputs through descriptors over its block-split space.
        CopyEngine::Tma if tensors.work_item().blocks.is_some() => {
            Some(tensors.tma_packed_operands(
                launcher,
                &stage,
                &blueprint.shared_memory,
                blueprint.microkernel.plane.orders,
                blueprint.widths,
                blueprint.microkernel.block_scales(),
                blueprint.microkernel.planned_space(),
            )?)
        }
        CopyEngine::Tma => Some(tensors.tma_operands(
            &stage,
            &blueprint.shared_memory,
            blueprint.microkernel.plane.orders,
        )?),
    };
    Ok(inputs)
}

/// Every cube staged routine's launch: over the operands the units fill the stages from, or the
/// tensor maps the TMA engine fills them from; into the output its fragments store, or through the
/// tensor map the TMA engine stores the box through ([`bind_extras`]).
pub(crate) fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
    tensors: &MatmulTensors<Out>,
    binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
    tma: CubeStagedTmaBinding,
    blueprint: CubeStagedMatmulRoutineBlueprint,
    grid: Grid,
) {
    let MatmulBinding {
        launcher,
        lhs,
        rhs,
        out,
    } = binding;
    let (lhs, rhs) = tma.inputs.unwrap_or((lhs, rhs));
    if let Some(merge) = tma.last_arrival {
        let elements = blueprint
            .microkernel
            .contracted(&tensors.work_item())
            .kernel_elements();
        let hypercube = HypercubeStagedMicrokernel {
            cube: blueprint.microkernel,
        };
        // SAFETY: every operand is bound through the launcher or TMA descriptors checked in
        // `prepare`; the kernel indexes no buffer outside its tiles and arrival counters, and
        // shared memory was resolved with `ARRIVAL_SLOT_BYTES` beside the stages.
        unsafe {
            hypercube_last_arrival_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                lhs,
                rhs,
                O::arg(out),
                merge.slots.arg(),
                merge.arrivals,
                launcher.partitioning_arg(),
                hypercube,
                blueprint.shared_memory,
                elements,
            );
        }
        return;
    }
    match tma.output {
        None => launch_through::<O, Out>(
            tensors,
            MatmulBinding {
                launcher,
                lhs,
                rhs,
                out,
            },
            blueprint,
            grid,
        ),
        Some(out) => launch_through::<TmaStored, Out>(
            tensors,
            MatmulBinding {
                launcher,
                lhs,
                rhs,
                out,
            },
            blueprint,
            grid,
        ),
    }
}

/// The cube staged kernel launched over `binding`, its box reaching the output through the
/// destination `D`.
pub(crate) fn launch_through<D: DestinationLaunch, Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    binding: MatmulBinding<D::Operand, TileTensorLaunch, TileTensorLaunch>,
    blueprint: CubeStagedMatmulRoutineBlueprint,
    grid: Grid,
) {
    // The elements of the item its planes contract: packed inputs it decodes at the element
    // they decode into, ones it reads as stored at the element their values name.
    let elements = blueprint
        .microkernel
        .contracted(&tensors.work_item())
        .kernel_elements();
    // SAFETY: every operand is bound through the launcher, which masks the reads and writes
    // of a tile the problem's edge cuts short, or by a descriptor, whose copies fill what lies
    // past the operand with zeros and whose stores leave what lies past it unwritten; the
    // kernel indexes no buffer but through its tiles. Its shared memory is sized by the planes
    // of the grid it launches on: the stage fill counts `grid.launch.cube_dim`'s units, the
    // scratch windows `grid.planes()`.
    unsafe {
        cube_staged_matmul_kernel::launch_unchecked::<D>(
            tensors.client(),
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            blueprint.widths.out,
            binding.lhs,
            binding.rhs,
            D::arg(binding.out),
            binding.launcher.partitioning_arg(),
            blueprint.microkernel.walk(),
            blueprint.shared_memory,
            elements,
        );
    }
}

/// A staged cube's estimate over a block-split space, `microkernel` walking `k` of the contraction
/// over its box of `partitioning`: the whole of `K` for a cube staged routine, its run for one
/// whose cubes share a box. Each cube reads its box's rows of the lhs and its columns of the rhs
/// over that `k`, a packed input its words and a float one its values, a stage's depth of `K` at a
/// time, and writes its box of the output once; its stages hold each input as its fill writes
/// them, a packed one decoded where it decodes it ([`CubeStagedMicrokernel::count_shared`]). Then
/// its planes, for the work, on the item they contract: the packed inputs decoded where its
/// stages decode them, read as stored where it stages them as they lie.
pub(crate) fn estimate_in_blocks(
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: &CubeStagedMicrokernel,
    partitioning: &MatmulPartitioning,
    k: usize,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let contracted = microkernel.contracted(item);
    let cube = partitioning.cube_space().space;
    let (rows, columns) = (
        partitioning.rows() as usize,
        partitioning.columns() as usize,
    );
    let stage = partitioning.stage();
    let ring = microkernel.estimated_ring(item, &stage);
    let stage_depth: usize = [KB, KI]
        .into_iter()
        .filter(|&dimension| stage.space().contains(dimension))
        .map(|dimension| stage.extent(dimension))
        .product();
    let size = |operand: MatmulOperand| item.elements.get(operand).size();
    let orders = microkernel.plane.orders;
    // Elements an operand's reads run contiguously over the cube's walk: the whole of `K` where
    // it is bound innermost along `K`, since its stages continue each other's rows, one stage's
    // extent otherwise.
    let run = |operand: MatmulOperand| match operand.innermost(orders.get(operand)) {
        MatmulDim::K => k,
        _ => stage.walk_run(&cube, operand, orders),
    };
    let input = |operand: MatmulOperand, extent: usize| match problem.inputs.get(operand).packing()
    {
        Some(packing) => GlobalStream {
            bytes: packing.bytes(extent * k) as u64,
            run_bytes: packing.bytes(run(operand)),
        },
        None => GlobalStream {
            bytes: (extent * k * size(operand)) as u64,
            run_bytes: run(operand) * size(operand),
        },
    };
    estimate.staging = Some(CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: 2.0 * (rows * columns * k) as f64,
        reads: vec![
            input(MatmulOperand::Lhs, rows),
            input(MatmulOperand::Rhs, columns),
        ],
        writes: vec![GlobalStream {
            bytes: (rows * columns * size(MatmulOperand::Out)) as u64,
            run_bytes: columns * size(MatmulOperand::Out),
        }],
        // The stage spans every plane along `K`'s blocks already.
        stages: k.div_ceil(stage_depth) as u64,
        slot_count: ring.slot_count as u32,
        drain_atomics: 0,
        pipelining: microkernel.pipelining,
        engine: microkernel.stage_engine(item, &stage),
        fill: microkernel.contraction_fill(item, &stage),
    });
    let boxes = MatmulOperands {
        lhs: (rows * k) as u64,
        rhs: (columns * k) as u64,
        out: (rows * columns) as u64,
    };
    microkernel.count_shared(item, boxes, estimate);
    let planes = grid.planes();
    microkernel
        .plane
        .estimate(&contracted, &(), planes, estimate);
    microkernel.count_fill(item, &stage, planes, estimate);
}

/// The blueprint of a float product: each operand at the widest width its accesses, its
/// buffer and the device admit, clamping the output to the sum's vector ceiling when cubes share
/// boxes by last arrival.
fn float_blueprint(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    microkernel: CubeStagedMicrokernel,
    partitioning: MatmulPartitioning,
    storage: StageStorage,
    shared_out: bool,
) -> Result<CubeStagedMatmulRoutineBlueprint, Decline> {
    let mut vectorization = Vectorization::new();
    vectorize(&microkernel, &partitioning, &mut vectorization);
    if shared_out {
        vectorization.require(VectorRequirement::Access {
            operand: MatmulOperand::Out,
            elements: hw.vector_ceiling(problem.sum()),
        });
    }
    MatmulBlueprint::new(
        hw,
        problem,
        microkernel,
        partitioning,
        vectorization,
        storage,
    )
}

/// The blueprint of a product over a block-split space, its operands at the widths
/// [`widths_in_blocks`] settles.
fn blueprint_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: CubeStagedMicrokernel,
    partitioning: MatmulPartitioning,
    storage: StageStorage,
) -> Result<CubeStagedMatmulRoutineBlueprint, Decline> {
    let widths = widths_in_blocks(hw, problem, item, &microkernel, &partitioning, &storage);
    Ok(MatmulBlueprint {
        widths,
        outer_scales: problem.outer_scales(microkernel.outer_scale())?,
        microkernel,
        partitioning,
        shared_memory: storage,
    })
}

/// The widths a cube staged `microkernel` binds the operands of `problem`, stated as `item`, at
/// over its block-split space, each placed as `partitioning` places it and staged as `storage`
/// lays it:
/// what [`blueprint_in_blocks`] holds, and every routine whose cubes
/// run that microkernel over such a space. A packed input its fill decodes binds at
/// [`decoded_width`]; every other input at a device's load of the element
/// its planes contract it at, at most a block, a float one narrowed as its dimensions require
/// ([`float_width_in_blocks`]); the output one value wide.
pub(crate) fn widths_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: &CubeStagedMicrokernel,
    partitioning: &MatmulPartitioning,
    storage: &StageStorage,
) -> MatmulOperands<usize> {
    let block = partitioning.cube_space().extent(KI);
    let blocks = item
        .blocks
        .expect("a product over a block-split space has blocks");
    let contracted = microkernel.contracted(item);
    let width = |operand: MatmulOperand| match microkernel.reads.get(operand).staged() {
        Some(_) => decoded_width(
            microkernel.plane.leaf_extent(MatmulDim::K),
            storage,
            contracted.elements.get(operand),
        ),
        None => {
            let widest = hw.load_values(contracted.elements.get(operand)).min(block);
            match problem.inputs.get(operand).packing() {
                // In tile order a read is the load the input is bound at, as its microkernel
                // planned it; in rows a read is a word, and a load as many as the device takes,
                // within a unit's run where its planes decode the input as they load it.
                Some(packing) => match packing.operand.tile_order() {
                    Some(_) => packing.operand.read_values().min(widest),
                    None => microkernel
                        .plane
                        .decoding_run(hw)
                        .map_or(widest, |run| widest.min(run)),
                },
                None => float_width_in_blocks(problem, &blocks, partitioning, operand, widest),
            }
        }
    };
    MatmulOperands {
        lhs: width(MatmulOperand::Lhs),
        rhs: width(MatmulOperand::Rhs),
        out: 1,
    }
}

/// The width float `operand` of `problem` binds at over its block-split space `blocks`, at most
/// `widest`. Restated there it lies as its own dense rows
/// ([`PlainTensor::restated`](crate::kernels::tensor::PlainTensor::restated)), along the inside
/// of its columns' dimension: the lhs's `KI`, which a box holds whole blocks of, and the rhs's
/// `NI`, its buffer's rows, which a box may reach past. So it owes that dimension what any operand
/// owes its innermost one ([`MatmulBlueprint::new`]): its buffer's alignment and its start's,
/// and, where the tiles overhang it, a width dividing its extent, the widest line the tile
/// engine masks at an edge.
fn float_width_in_blocks(
    problem: &MatmulRoutineProblem,
    blocks: &MatmulBlocks,
    partitioning: &MatmulPartitioning,
    operand: MatmulOperand,
    widest: usize,
) -> usize {
    let columns = match operand {
        MatmulOperand::Lhs => K,
        _ => N,
    };
    let [_, (inside, _)] = blocks.dimensions(columns);
    let mut vectorization = Vectorization::new();
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: problem.alignment(operand, BindingOrder::Stated),
    });
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: ElemAlignment::at_start(
            problem.start_bytes.get(operand),
            problem.elements.get(operand).size(),
        ),
    });
    if partitioning.overhangs(inside) {
        vectorization.require(VectorRequirement::masked(
            operand,
            partitioning.space(),
            inside,
        ));
    }
    vectorization.width(operand, |_| widest)
}

/// The width a packed input the fill decodes binds at: `step`, one instruction step of `K`, a
/// line of the stage it decodes into, so every unit of the cube decodes one; at most a chunk
/// of the stage's rows where `storage` swizzles them. A swizzled stage is read a chunk a unit,
/// and a line of `decoded` values wider than one would be read back value by value.
fn decoded_width(step: usize, storage: &StageStorage, decoded: ElemType) -> usize {
    match storage {
        StageStorage::Tiled {
            chunks: RowChunks::Swizzled,
            ..
        } => step.min(RowChunks::CHUNK_BYTES / decoded.size()),
        StageStorage::Tiled { .. } | StageStorage::Strided { .. } | StageStorage::Lines { .. } => {
            step
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::CubeStagedTmaStoredMatmulRoutine;
    use crate::kernels::select::packed::nvfp4_scheme;
    use cubecl::ir::{FloatKind, UIntKind};
    use cubecl::quant::scheme::QuantScheme;
    use cubecl::tile::Dimension;
    use cubek_microkernel::matmul::MatmulStoredTile;
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::M;
    use cubek_std::routine::Routine;

    /// A packed lhs whose tiles lay its words block by block is declined by the routines the TMA
    /// engine fills, before anything binds, beside an rhs in tiles a descriptor lands: a
    /// descriptor lands a row's run, and a tile row laid block by block is none, though the
    /// problem states no stored tile for it, as for rows.
    #[test]
    fn an_lhs_laid_block_by_block_is_declined_by_a_tma_fill() {
        let hw = devices::offering_nvfp4(devices::rtx_pro_6000());
        let packing = |scheme: QuantScheme, dimensions: [Dimension; 2], across, words| {
            let order = TileOrder::laid(&tile_order::nvfp4_scheme(), words, (128, 8))
                .expect("NVFP4 lays a 128 x 8 tile");
            let read = hw.load_values(ElemType::UInt(UIntKind::U32));
            Packing {
                operand: Operand::of_scheme(&scheme, K, dimensions)
                    .and_then(|operand| operand.in_tile_order(order, across, read))
                    .expect("NVFP4 reads in tile order"),
                scheme,
            }
        };
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                512,
                5120,
                5120,
                ElemType::Float(FloatKind::F16),
                MatmulOperands {
                    lhs: Some(packing(nvfp4_scheme(), [M, K], M, TileWords::BlockByBlock)),
                    rhs: Some(packing(
                        tile_order::nvfp4_scheme(),
                        [K, N],
                        N,
                        TileWords::RowByRow,
                    )),
                    out: None,
                },
            )
        };

        let prepared: Vec<_> = CubeStagedTmaStoredMatmulRoutine
            .block_scaled_settings(&hw)
            .iter()
            .map(|settings| CubeStagedTmaStoredMatmulRoutine::prepare(&hw, &problem, settings))
            .collect();

        let in_tiles: Decline = CubeStagedTmaDecline::StoredInTiles(MatmulOperand::Lhs).into();
        assert!(prepared.iter().all(Result::is_err));
        assert!(
            prepared
                .iter()
                .any(|prepared| prepared.as_ref().err() == Some(&in_tiles)),
            "a TMA fill declines an lhs laid block by block as stored in tiles it cannot land"
        );
    }
}
