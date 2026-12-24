//! What every cube staged routine shares: its blueprint, how it places and resolves its
//! microkernel, its widths, its estimate and its launch. The routines differ only in who fills
//! the stages and who stores the box, which the microkernel carries, and in the problems those
//! engines refuse, which each routine checks between [`CubeStagedPlacement::new`] and
//! [`CubeStagedPlacement::prepare`].

use crate::kernels::{
    CubeStagedMatmulRoutine, MATMUL_INDEX_UNREAD_BY_TMA, MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA,
    MATMUL_PACKED_WALK_PAST_K, MATMUL_TILE_LANDS_NO_TMA_BOX, MatmulBinding, MatmulBlueprint,
    MatmulLanding, MatmulOutput, MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem,
    MatmulTensors, MatmulView,
};
use cubecl::cmma::MatrixLayout;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::{
    CopyEngine, Decline, DestinationLaunch, MemoryKind, MoveDestination, MoveFill, MoveSource,
    TensorMapFacts, TmaStored, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::{RowChunks, StagedOperands};
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_compose::{
    CompositionBlueprint, ContractMicrokernel, KernelOperandsLaunch, cube_composition_kernel,
};
use cubek_microkernel::matmul::cube::{
    CubeStagedBoxDecline, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedMatmulMicrokernelSettings, CubeStagedMatmulResolution, CubeStagedMatmulResolved,
    CubeStagedNeighbours, CubeStagedStore, CubeStagedTmaDecline, CubeStagedTmaStoreDecline,
    MatmulCubeSpace, MatmulCubeWrite,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDim, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulWorkItem,
};
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{K, KB, KI, N};
use cubek_std::microkernel::{CubeStaging, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};
use std::borrow::Cow;

/// What a cube staged launch decoding a packed input into a swizzled stage declines where the
/// stage's chunk holds fewer decoded values than one packed word.
pub const MATMUL_DECODED_LINE_NARROWER_THAN_WORD: Decline = Decline::Unserved {
    why: "a swizzled stage's decoded line holds fewer values than one packed word",
};

/// The cube routines' blueprint: how a stage its microkernel walks holds its cells is the one
/// layout of shared memory that depends on the problem; the rest is the microkernel's.
pub type CubeStagedMatmulRoutineBlueprint =
    MatmulBlueprint<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>;

/// What a cube staged kernel walks, as its microkernel's resolution settled it
/// ([`CubeStagedMatmulResolution`](cubek_microkernel::matmul::cube::CubeStagedMatmulResolution)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedMatmulRoutineWalk {
    /// The walk each cube runs.
    pub walk: CubeStagedMatmulResolved,
    /// How a stage the walk holds lays its cells out.
    pub storage: StageStorage,
}

/// What the TMA engine moves for a cube staged kernel, bound beside its operands: nothing where
/// its units or the copy engine fill the stages and its fragments store the box.
pub struct CubeStagedTmaBinding {
    /// The lhs's and the rhs's tensor maps the engine fills the stages from, read in place of the
    /// bound inputs, where it fills them.
    pub inputs: Option<(TileTensorLaunch, TileTensorLaunch)>,
    /// The output's tensor map the engine stores the box through, written in place of the bound
    /// output, where it stores it.
    pub output: Option<TileTensorLaunch>,
}

/// How a cube staged routine fills its stages, prepared by [`prepare_filled`]: the TMA engine
/// from tensor maps it binds where it lands every stage, the units or the copy engine the tile
/// picks otherwise ([`CubeStagedFill::on`]), in the order
/// [`CubeStagedMatmulRoutine::prepare_landed_first`] tries them.
pub(crate) fn prepare_on_engine(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    cube_order: CubeOrder,
) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
    CubeStagedMatmulRoutine::prepare_landed_first(hw, settings, |fill| {
        prepare_filled(hw, problem, settings, cube_order, fill)
    })
}

/// A cube staged launch of `settings` in `cube_order`, its stages filled as `fill` says and its
/// fragments storing the box, the TMA engine checked against the stages it lands where it fills
/// them ([`CubeStagedPlacement::check_tma_fill`]).
pub(crate) fn prepare_filled(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    cube_order: CubeOrder,
    fill: CubeStagedFill,
) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
    let store = CubeStagedStore::Fragments;
    // The problem its microkernel plans on, every packed input read as it reads it.
    let (read, picked) = CubeStagedPlacement::planned(hw, problem, settings, fill, store)?;
    let placement = CubeStagedPlacement::new(hw, &read, settings, cube_order, fill, store, picked)?;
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
    /// The item its planes contract ([`CubeStagedMatmulMicrokernel::contracted`]).
    pub(crate) contracted: MatmulWorkItem,
    /// Its microkernel, resolved against the box it was placed in.
    pub(crate) resolved: CubeStagedMatmulResolution,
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
        settings: &CubeStagedMatmulMicrokernelSettings,
        cube_order: CubeOrder,
        fill: CubeStagedFill,
        store: CubeStagedStore,
        picked: Option<CubeStagedMatmulMicrokernel>,
    ) -> Result<Self, Decline> {
        problem.check_single_role()?;
        let taker = CubeStagedBoxTaker::Engine;
        Self::taken_by(
            hw, problem, settings, cube_order, fill, store, picked, taker,
        )
    }

    /// As [`new`](Self::new), the box it drains whole into shared memory under
    /// [`CubeStagedStore::Tma`] taken out of it by `taker`: checked as the TMA engine stores it
    /// ([`CubeStagedTmaStoreDecline`]), or only as a box that drains whole
    /// ([`CubeStagedBoxDecline`]) where the destination the kernel is launched through reads it.
    #[expect(
        clippy::too_many_arguments,
        reason = "a placement is its problem, its settings and its engines, and who takes its box"
    )]
    pub(crate) fn taken_by(
        hw: &Hardware,
        problem: &'a MatmulRoutineProblem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        cube_order: CubeOrder,
        fill: CubeStagedFill,
        store: CubeStagedStore,
        picked: Option<CubeStagedMatmulMicrokernel>,
        taker: CubeStagedBoxTaker,
    ) -> Result<Self, Decline> {
        problem.check_outer_scales()?;
        let view = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        let microkernel = match picked {
            Some(microkernel) => microkernel,
            None => Self::pick(hw, &item, settings, fill, store)?,
        };
        if microkernel.decoded().is_some() {
            view.check_reads(hw)?;
        }
        if microkernel.plane().instruction().block_scaled() {
            CubeStagedMatmulRoutine::check_block_scaled_step(
                hw,
                &item.packings(),
                microkernel.plane(),
                fill.engine == CopyEngine::Tma,
            )?;
        }
        let contracted = microkernel.contracted(&item);
        // The planes cut the roles before the cubes are placed in them.
        if let Some(decline) =
            CubeStagedBoxDecline::of_planes(microkernel.planes(), problem.roles.count())
        {
            return Err(decline.into());
        }
        let inside = microkernel.tiling_in(problem.roles.count());
        let partitioning = view.partitioning(
            inside.clone(),
            &[item.dimensions.m, item.dimensions.n],
            cube_order,
            MatmulView::ONE_CUBE_A_BOX,
        );
        // Check grouped-row boxing before `resolve` lays out tiled shared-memory storage over
        // `cube_space`, whose `M` is clamped to `max_rows` when smaller than the instruction tile.
        partitioning.check_groups_boxed(&inside)?;
        let cube_space = partitioning.cube_space();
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
        let resolved = microkernel.resolve(
            hw,
            &contracted,
            packings,
            &cube_space,
            CubeStagedNeighbours::NONE,
        )?;
        Ok(Self {
            problem,
            view,
            item,
            cube_order,
            contracted,
            resolved,
            cube_space,
        })
    }

    /// The problem `settings`' microkernel plans and is bound on, its stages filled by `fill` and
    /// its box stored by `store`: `problem` with every packed input read as that microkernel reads
    /// it
    /// ([`MatmulStatement::planned_space`](cubek_microkernel::matmul::MatmulStatement::planned_space)),
    /// which [`new`](Self::new) then places. Beside it, the microkernel, where `problem` is read
    /// as it was stated, so `new` need not pick it again.
    pub(crate) fn planned<'p>(
        hw: &Hardware,
        problem: &'p MatmulRoutineProblem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        fill: CubeStagedFill,
        store: CubeStagedStore,
    ) -> Result<
        (
            Cow<'p, MatmulRoutineProblem>,
            Option<CubeStagedMatmulMicrokernel>,
        ),
        Decline,
    > {
        let item = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)?.work_item();
        let microkernel = Self::pick(hw, &item, settings, fill, store)?;
        Ok(
            match problem.read_as(microkernel.statement().planned_space) {
                Cow::Borrowed(stated) => (Cow::Borrowed(stated), Some(microkernel)),
                read => (read, None),
            },
        )
    }

    /// The first of `settings`' microkernels on `hw` for `item`, its stages filled by `fill` and its
    /// box stored by `store`, summed as `item` sums. An operand the TMA engine lands is read in the
    /// instruction the tile layer picks for landed operands: the planes take the first candidate
    /// whose sum it opens, as it opens it.
    fn pick(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        fill: CubeStagedFill,
        store: CubeStagedStore,
    ) -> Result<CubeStagedMatmulMicrokernel, Decline> {
        CubeStagedMatmulMicrokernel::admits(item)?;
        let landed = fill.engine == CopyEngine::Tma;
        CubeStagedMatmulMicrokernel::candidates(hw, item, settings)
            .filter(|candidate| !landed || item.blocks.is_some() || candidate.decoded().is_none())
            .find_map(|candidate| candidate.with_fill(fill).with_store(store).summed(hw, item))
            .ok_or(Decline::Unserved {
                why: CubeStagedMatmulMicrokernel::decline(settings),
            })
    }

    fn microkernel(&self) -> &CubeStagedMatmulMicrokernel {
        &self.resolved.microkernel
    }

    /// Whether the TMA engine can fill its stages: the device has it ([`CopyEngine::runs_on`]),
    /// a box lands each stage as its instruction reads it, in the roles the weight is laid in
    /// ([`CubeStagedTmaDecline`]), the operands are read through no index, no input's rows are
    /// one element wide, and the tile would move every input it binds as a plain buffer by the
    /// TMA engine too ([`tile_engine`]).
    pub(crate) fn check_tma_fill(&self, hw: &Hardware) -> Result<(), Decline> {
        check_tma_fill(
            hw,
            self.problem,
            &self.contracted,
            &self.cube_space,
            self.microkernel(),
        )
    }

    /// Its launch: launched beside the planes its fill sets aside, on a grid of the box's cubes,
    /// its blueprint's widths a float product's or a block-split space's.
    pub(crate) fn prepare(
        self,
        hw: &Hardware,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
        self.prepare_with_extra_smem(hw, 0)
    }

    /// As [`prepare`](Self::prepare), reserving `extra_shared_memory_bytes` of cube shared memory
    /// beside the microkernel's stages and drain box before validating against the device budget.
    pub(crate) fn prepare_with_extra_smem(
        self,
        hw: &Hardware,
        extra_shared_memory_bytes: usize,
    ) -> Result<(CubeStagedMatmulRoutineBlueprint, Grid), Decline> {
        let Self {
            problem,
            view,
            item,
            cube_order,
            resolved,
            cube_space,
            ..
        } = self;
        let microkernel = resolved.microkernel;
        let statement = microkernel.statement();
        let block_scales = problem.block_scales_for(
            statement.block_scales,
            statement.fill_engine == CopyEngine::Tma,
        )?;
        let inside = microkernel.launch_tiling_in(cube_space.roles());
        let partitioning = view.partitioning(
            inside.clone(),
            &[item.dimensions.m, item.dimensions.n],
            cube_order,
            MatmulView::ONE_CUBE_A_BOX,
        );
        partitioning.check_groups_boxed(&inside)?;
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
        let storage = resolved.storage;
        check_decoded_widths(&microkernel, problem, &item, &storage)?;
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved
                .shared_memory_bytes
                .saturating_add(extra_shared_memory_bytes),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        if problem.has_slab_row_scales() && microkernel.pipelining().stage_count() > 1 {
            return Err(CubeStagedMatmulRoutine::ROW_SCALES_IN_A_RING);
        }
        let walk = CubeStagedMatmulRoutineWalk {
            walk: resolved.walk,
            storage,
        };
        let blueprint = match item.blocks {
            None => float_blueprint(hw, problem, microkernel, partitioning, walk),
            Some(_) => blueprint_in_blocks(
                hw,
                problem,
                &item,
                microkernel,
                partitioning,
                block_scales,
                walk,
            ),
        };
        blueprint.partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            blueprint.widths,
            blueprint.block_scales,
            &grid.launch.cube_count,
        )?;
        Ok((blueprint, grid))
    }
}

/// Whether the TMA engine can fill `microkernel`'s stages over `problem` in `cube_space`: shared
/// by cube staged and hypercube last-arrival routines.
pub(crate) fn check_tma_fill(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    CopyEngine::Tma.runs_on(&hw.properties)?;
    let orders = microkernel.plane().statement().orders;
    let laid = problem
        .inputs
        .rhs
        .operand
        .tile_order()
        .map_or(ColumnRoles::Single, TileOrder::roles);
    let columns = problem.n * problem.roles.count();
    if let Some(decline) = CubeStagedTmaDecline::new(
        contracted,
        &problem.buffers(orders),
        cube_space,
        microkernel,
        (laid, columns),
    ) {
        return Err(decline.into());
    }
    if problem.index.is_some() {
        return Err(MATMUL_INDEX_UNREAD_BY_TMA);
    }
    let one_element_rows = MatmulOperand::INPUTS
        .into_iter()
        .any(|operand| problem.rows_one_element_wide(operand, orders.get(operand)));
    if one_element_rows {
        return Err(MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA);
    }
    let unlanded = MatmulOperand::INPUTS
        .into_iter()
        .filter(|&operand| plain_binding(problem, contracted, orders, operand))
        .any(|operand| {
            tile_engine(hw, problem, contracted, cube_space, microkernel, operand)
                != CopyEngine::Tma
        });
    match unlanded {
        true => Err(MATMUL_TILE_LANDS_NO_TMA_BOX),
        false => Ok(()),
    }
}

fn plain_binding(
    problem: &MatmulRoutineProblem,
    contracted: &MatmulWorkItem,
    orders: MatmulOperands<BindingOrder>,
    operand: MatmulOperand,
) -> bool {
    contracted.blocks.is_none() && problem.buffers(orders).stored_tiles.get(operand).is_none()
}

fn tile_engine(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
    operand: MatmulOperand,
) -> CopyEngine {
    let orders = microkernel.plane().statement().orders;
    let element = contracted.elements.get(operand);
    let bits = element.size_bits().max(1);
    let buffers = problem.buffers(orders);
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
            batched: cube_space.batched,
            inner_contiguous: true,
            start_alignment_bytes: alignment_bytes,
            row_stride_bytes: alignment_bytes,
            stored_tiles,
        }),
    };
    let destination = MoveDestination {
        memory: MemoryKind::Shared,
        space: microkernel.stage(cube_space).operand_space(operand, orders),
        line_bits: bits,
        element,
    };
    hw.stage_engine(&source, &destination)
}

/// Whether the TMA engine can store `microkernel`'s box of `problem`, stated as `contracted`, in
/// the box `cube_space`, each cube writing its own box once ([`CubeStagedTmaStoreDecline`]), the
/// output's rows more than one element wide.
fn check_tma_store(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    let orders = microkernel.plane().statement().orders;
    if let Some(decline) = CubeStagedTmaStoreDecline::new(
        hw,
        contracted,
        &problem.buffers(orders),
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes(),
        microkernel.planes_along_k(),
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
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    match CubeStagedBoxDecline::new(
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes(),
        microkernel.planes_along_k(),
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
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
    vectorization: &mut Vectorization<MatmulOperand>,
) {
    assert_eq!(
        partitioning.as_tile().fillers() as usize,
        microkernel.fill().filling_planes,
        "a cube is launched over its launch tiling, beside the planes its fill sets aside"
    );
    microkernel.vectorize(&partitioning.cube_space(), vectorization);
}

/// What every cube staged routine's estimate is: nothing of its own, since it only distributes the
/// cubes and its microkernel walks the whole of every cube's box.
pub(crate) fn estimate(
    problem: &MatmulRoutineProblem,
    blueprint: &CubeStagedMatmulRoutineBlueprint,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let item = MatmulView::new(problem, CubeStagedMatmulRoutine::ROWS_KIND)
        .expect(MatmulView::PREPARED)
        .work_item();
    blueprint.microkernel.estimate(
        &item,
        &blueprint.partitioning.cube_space(),
        grid.planes(),
        estimate,
    );
    if let Some(staging) = estimate.staging.as_mut() {
        apply_operand_bytes(staging, problem.operand_bytes());
    }
}

/// Stamps the launch-wide distinct operand byte sizes onto the `[lhs, rhs]` read streams and
/// `[out]` write stream of `staging`.
fn apply_operand_bytes(staging: &mut CubeStaging, totals: MatmulOperands<u64>) {
    for (stream, total) in staging.reads.iter_mut().zip([totals.lhs, totals.rhs]) {
        stream.operand_bytes = Some(total);
    }
    for (stream, total) in staging.writes.iter_mut().zip([totals.out]) {
        stream.operand_bytes = Some(total);
    }
}

/// What the TMA engine moves for every cube staged routine, bound under `launcher`: the tensor
/// maps it fills the stages from, where the fill's engine is the TMA engine, and the one it stores
/// the box through, where the store is.
///
/// # Errors
///
/// [`Decline::Broken`] where a descriptor finds false what `prepare` claimed of the stage or the
/// output.
pub(crate) fn bind_extras<Out: MatmulOutput>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    blueprint: &CubeStagedMatmulRoutineBlueprint,
) -> Result<CubeStagedTmaBinding, Decline> {
    let inputs = bind_tma_inputs(tensors, launcher, blueprint)?;
    let output = match blueprint.microkernel.store() {
        CubeStagedStore::Fragments => None,
        CubeStagedStore::Tma => Some(tensors.tma_output(&blueprint.partitioning.stage())?),
    };
    Ok(CubeStagedTmaBinding { inputs, output })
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
    bind_tma_inputs_for(
        tensors,
        launcher,
        &blueprint.microkernel,
        &blueprint.partitioning,
        &blueprint.shared_memory.storage,
        blueprint.widths,
    )
}

/// The tensor maps the TMA engine fills `microkernel`'s stages from, bound under `launcher`,
/// where the fill's engine is the TMA engine; shared by cube staged and hypercube last-arrival
/// routines.
///
/// # Errors
///
/// [`Decline::Broken`] where a descriptor finds false what `prepare` claimed of the stage.
pub(crate) fn bind_tma_inputs_for<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
    storage: &StageStorage,
    widths: MatmulOperands<usize>,
) -> Result<Option<(TileTensorLaunch, TileTensorLaunch)>, Decline> {
    let stage = partitioning.stage();
    let inputs = match microkernel.fill().engine {
        CopyEngine::Units | CopyEngine::AsyncCopy | CopyEngine::LoadMatrix => None,
        // A packed product's inputs through descriptors over its block-split space.
        CopyEngine::Tma if tensors.work_item().blocks.is_some() => {
            let statement = microkernel.statement();
            Some(tensors.tma_packed_operands(
                launcher,
                &stage,
                storage,
                statement.orders,
                widths,
                statement.block_scales,
                statement.planned_space,
            )?)
        }
        CopyEngine::Tma => {
            Some(tensors.tma_operands(&stage, storage, microkernel.plane().statement().orders)?)
        }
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
    let item = tensors.work_item();
    // The elements of the item its planes contract: packed inputs it decodes at the element
    // they decode into, ones it reads as stored at the element their values name.
    let elements = blueprint.microkernel.contracted(&item).kernel_elements();
    let composed = build_composed_blueprint(
        &blueprint.microkernel,
        blueprint.shared_memory.walk,
        &blueprint.shared_memory.storage,
    );
    let operands = KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs);
    // SAFETY: every operand is bound through the launcher, which masks the reads and writes
    // of a tile the problem's edge cuts short, or by a descriptor, whose copies fill what lies
    // past the operand with zeros and whose stores leave what lies past it unwritten; the
    // kernel indexes no buffer but through its tiles. Its shared memory is sized by the planes
    // of the grid it launches on: the stage fill counts `grid.launch.cube_dim`'s units, the
    // scratch windows `grid.planes()`.
    unsafe {
        cube_composition_kernel::launch_unchecked::<D, cubecl::tile::launch::StoredTileOperand>(
            tensors.client(),
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            blueprint.widths.out,
            operands,
            cubecl::prelude::ComptimeOptionArgs::None,
            D::arg(binding.out),
            cubecl::prelude::ComptimeOptionArgs::None,
            cubecl::prelude::ComptimeOptionArgs::None,
            binding.launcher.partitioning_arg(),
            composed,
            elements,
        );
    }
}

/// Builds the compile-time [`CompositionBlueprint`] for a cube-staged matmul launch.
pub(crate) fn build_composed_blueprint(
    microkernel: &CubeStagedMatmulMicrokernel,
    walk: CubeStagedMatmulResolved,
    storage: &StageStorage,
) -> CompositionBlueprint {
    const SINGLE_UNROLL_COUNT: u8 = 1;
    CompositionBlueprint::for_contract_with(
        Scope::Cube,
        ContractMicrokernel::CubeStaged(Box::new(walk)),
        storage.clone(),
        microkernel.pipelining().stage_count() as u16,
        SINGLE_UNROLL_COUNT,
    )
}

/// The blueprint of a float product: each operand at the widest width its accesses, its
/// buffer and the device admit. Stage-deep unstaged plans load both inputs in lane runs, so both
/// widths must also divide one unit's run of `K`.
fn float_blueprint(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    microkernel: CubeStagedMatmulMicrokernel,
    partitioning: MatmulPartitioning,
    walk: CubeStagedMatmulRoutineWalk,
) -> CubeStagedMatmulRoutineBlueprint {
    let mut vectorization = Vectorization::new();
    vectorize(&microkernel, &partitioning, &mut vectorization);
    let lane_run = (microkernel.staged() != StagedOperands::Both
        && microkernel.plane().grid().depth.get() > 1)
        .then(|| microkernel.plane().lane_run(hw))
        .flatten();
    if let Some(elements) = lane_run {
        for operand in MatmulOperand::INPUTS {
            vectorization.require(VectorRequirement::Access { operand, elements });
        }
    }
    MatmulBlueprint::new(hw, problem, microkernel, partitioning, vectorization, walk)
}

/// Checks that every packed input decoded into a stage has a [`decoded_width`] of at least one
/// packed word. Under swizzled storage, wide decoded elements (such as `f32`) can cap the line
/// below a 4-bit word's value count, which would fail at bind time.
pub(crate) fn check_decoded_widths(
    microkernel: &CubeStagedMatmulMicrokernel,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    storage: &StageStorage,
) -> Result<(), Decline> {
    let contracted = microkernel.contracted(item);
    for operand in MatmulOperand::INPUTS {
        if microkernel.reads().get(operand).staged().is_some()
            && let Some(packing) = problem.inputs.get(operand).packing()
        {
            let width = decoded_width(microkernel, storage, contracted.elements.get(operand));
            if width < packing.scheme.num_quants() {
                return Err(MATMUL_DECODED_LINE_NARROWER_THAN_WORD);
            }
        }
    }
    Ok(())
}

/// The blueprint of a product over a block-split space, its operands at the widths
/// [`widths_in_blocks`] settles.
fn blueprint_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: CubeStagedMatmulMicrokernel,
    partitioning: MatmulPartitioning,
    block_scales: MatmulOperands<BlockScales>,
    walk: CubeStagedMatmulRoutineWalk,
) -> CubeStagedMatmulRoutineBlueprint {
    let widths = widths_in_blocks(
        hw,
        problem,
        item,
        &microkernel,
        &partitioning,
        &walk.storage,
        |_| {},
    );
    MatmulBlueprint {
        widths,
        block_scales,
        microkernel,
        partitioning,
        shared_memory: walk,
    }
}

/// The widths a cube staged `microkernel` binds the operands of `problem`, stated as `item`, at
/// over its block-split space, each placed as `partitioning` places it and staged as `storage`
/// lays it:
/// what [`blueprint_in_blocks`] holds, and every routine whose cubes
/// run that microkernel over such a space. A packed input its fill decodes binds at
/// [`decoded_load_width`]; every other input at a device's load of the element
/// its planes contract it at, at most a block, a float one narrowed as its dimensions require
/// ([`float_width_in_blocks`]); the output at the widest vector store its microkernel, alignments
/// and `out_extra` requirements admit ([`out_width_in_blocks`]).
pub(crate) fn widths_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
    storage: &StageStorage,
    out_extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
) -> MatmulOperands<usize> {
    let block = partitioning.cube_space().extent(KI);
    let blocks = item
        .blocks
        .expect("a product over a block-split space has blocks");
    let contracted = microkernel.contracted(item);
    let width = |operand: MatmulOperand| match (
        microkernel.reads().get(operand).staged(),
        problem.inputs.get(operand).packing(),
    ) {
        (Some(_), Some(packing)) => decoded_load_width(
            decoded_width(microkernel, storage, contracted.elements.get(operand)),
            &packing,
            hw.vector_ceiling(PACKED_WORD),
            problem.start_bytes.get(operand),
            block,
            stage_operand_cells(partitioning, microkernel, operand),
            filling_units(hw, microkernel),
        ),
        (Some(_), None) => decoded_width(microkernel, storage, contracted.elements.get(operand)),
        (None, _) => unstaged_width_in_blocks(
            hw,
            problem,
            &blocks,
            microkernel,
            partitioning,
            operand,
            hw.load_values(contracted.elements.get(operand)).min(block),
        ),
    };
    MatmulOperands {
        lhs: width(MatmulOperand::Lhs),
        rhs: width(MatmulOperand::Rhs),
        out: out_width_in_blocks(hw, problem, &blocks, microkernel, partitioning, out_extra),
    }
}

/// The output vector width over a block-split space: honors `store.vectorize`, the fragment leaf
/// extent along `N`, the inner `NI` block extent, the plane store line requirement, the output's
/// buffer and start alignments, overhang masking on `NI`, and any caller-specific `extra`
/// constraints (such as last-arrival sum-element and partials-start alignment).
fn out_width_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    blocks: &MatmulBlocks,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
    extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
) -> usize {
    let operand = MatmulOperand::Out;
    let [_, (inside, inside_extent)] = blocks.dimensions(N);
    let mut vectorization = Vectorization::new();
    for requirement in microkernel.store().vector_requirements() {
        vectorization.require(requirement);
    }
    vectorization.require(VectorRequirement::Access {
        operand,
        elements: microkernel.plane().leaf_extent(MatmulDim::N),
    });
    vectorization.require(VectorRequirement::Access {
        operand,
        elements: inside_extent,
    });
    vectorization.require(
        microkernel
            .plane()
            .cost()
            .line_requirement(operand, MatrixLayout::RowMajor),
    );
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: problem.alignment(operand, BindingOrder::Stated),
    });
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: ElemAlignment::at_start(problem.start_bytes.out, problem.elements.out.size()),
    });
    if partitioning.overhangs(inside) {
        vectorization.require(VectorRequirement::masked(
            operand,
            partitioning.space(),
            inside,
        ));
    }
    extra(&mut vectorization);
    vectorization.width(operand, |_| hw.vector_ceiling(problem.elements.out))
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
    decoding_run: Option<usize>,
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
    let access = decoding_run.map(|elements| VectorRequirement::Access { operand, elements });
    let masked = partitioning
        .overhangs(inside)
        .then(|| VectorRequirement::masked(operand, partitioning.space(), inside));
    for requirement in access.into_iter().chain(masked) {
        vectorization.require(requirement);
    }
    vectorization.width(operand, |_| widest)
}

/// The element type of one packed quantization word.
const PACKED_WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// The width of one [`PACKED_WORD`] in bytes.
const PACKED_WORD_BYTES: usize = size_of::<u32>();

/// The width an unstaged `operand` binds at over a block-split space, at most `widest`.
/// In tile order a packed read is capped by the load its microkernel planned; in rows a read is a
/// word, and a load as many as the device takes, narrowed to a power-of-two divisor of a unit's
/// run where its planes decode the input as they load it. A float input narrows as its dimensions
/// require ([`float_width_in_blocks`]).
fn unstaged_width_in_blocks(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    blocks: &MatmulBlocks,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
    operand: MatmulOperand,
    widest: usize,
) -> usize {
    let decoding_run = microkernel.plane().decoding_run(hw);
    match problem.inputs.get(operand).packing() {
        Some(packing) => packed_width_in_blocks(operand, &packing, widest, decoding_run),
        None => float_width_in_blocks(problem, blocks, partitioning, operand, widest, decoding_run),
    }
}

/// The power-of-two width a packed `operand` binds at over a block-split space, at most `widest`
/// (and at most its planned tile-order load), dividing `decoding_run` when its planes decode the
/// input in lane runs.
fn packed_width_in_blocks(
    operand: MatmulOperand,
    packing: &Packing,
    widest: usize,
    decoding_run: Option<usize>,
) -> usize {
    let ceiling = match packing.operand.tile_order() {
        Some(_) => packing.operand.read_values().min(widest),
        None => widest,
    };
    let mut vectorization = Vectorization::new();
    if let Some(elements) = decoding_run {
        vectorization.require(VectorRequirement::Access { operand, elements });
    }
    vectorization.width(operand, |_| ceiling)
}

/// The total cells `operand` holds across every block and role of one stage.
fn stage_operand_cells(
    partitioning: &MatmulPartitioning,
    microkernel: &CubeStagedMatmulMicrokernel,
    operand: MatmulOperand,
) -> usize {
    let stage = partitioning.stage();
    let orders = microkernel.plane().statement().orders;
    stage.operand_space(operand, orders).cells() * stage.blocks() * stage.roles_of(operand)
}

/// The number of units in a cube that cooperate to fill one stage.
fn filling_units(hw: &Hardware, microkernel: &CubeStagedMatmulMicrokernel) -> usize {
    let planes = match microkernel.fill().filling_planes {
        0 => {
            microkernel.planes().count()
                * microkernel.planes_along_k().get()
                * microkernel.plane().instruction().planes()
        }
        fillers => fillers,
    };
    planes * hw.plane_size().unwrap_or(1) as usize
}

/// The width of one stage line a packed input decoded into a stage lands as: one instruction
/// step of `K`, narrowed to one chunk of the stage's rows where `storage` swizzles them. A
/// swizzled stage is read a chunk a unit, and a line of `decoded` values wider than one would
/// be read back value by value.
fn decoded_width(
    microkernel: &CubeStagedMatmulMicrokernel,
    storage: &StageStorage,
    decoded: ElemType,
) -> usize {
    let step = microkernel.plane().leaf_extent(MatmulDim::K);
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

/// The global load width a packed input decoded into a stage binds at: at least one stage line
/// (`line`), widened up to a full scale block (`block`) and the device's widest word vector
/// (`max_word_vector`) so a single coalesced load and one scale decode feed multiple destination
/// lines where start alignment and stage cell count keep every filling unit busy.
///
/// # Assumptions
///
/// - `packing` stores values in 4-byte `u32` words with `packing.scheme.num_quants() > 0`.
/// - `line >= packing.scheme.num_quants()`, as validated by [`check_decoded_widths`].
/// - `block > 0`.
fn decoded_load_width(
    line: usize,
    packing: &Packing,
    max_word_vector: usize,
    start_bytes: u64,
    block: usize,
    stage_cells: usize,
    filling_units: usize,
) -> usize {
    let num_quants = packing.scheme.num_quants();
    let hw_max = max_word_vector.saturating_mul(num_quants);
    let widest = match packing.operand.tile_order() {
        Some(_) => block.min(hw_max).min(packing.operand.read_values()),
        None => block.min(hw_max),
    };
    let max_words = widest / num_quants;
    if max_words <= 1 {
        return line;
    }
    let mut words = 1usize << max_words.ilog2();
    while words * num_quants > line {
        let width = words * num_quants;
        let align_bytes = words as u64 * PACKED_WORD_BYTES as u64;
        let valid = start_bytes.is_multiple_of(align_bytes)
            && width.is_multiple_of(line)
            && block.is_multiple_of(width)
            && stage_cells.is_multiple_of(width)
            && stage_cells / width >= filling_units;
        if valid {
            return width;
        }
        words /= 2;
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        CubeStagedFillerMatmulRoutine, CubeStagedTmaStoredMatmulRoutine, MatmulBatching, MatmulKey,
        OperandKey,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::Dimension;
    use cubecl::tile::stage::Pipelining;
    use cubek_microkernel::matmul::MatmulStoredTile;
    use cubek_std::devices;
    use cubek_std::layout::stored::Operand;
    use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::M;
    use cubek_std::routine::Routine;
    use std::num::NonZeroUsize;

    /// A packed lhs whose tiles lay its words block by block is declined by the routines the TMA
    /// engine fills, before anything binds, beside an rhs in tiles a descriptor lands: a
    /// descriptor lands a row's run, and a tile row laid block by block is none, though the
    /// problem states no stored tile for it, as for rows.
    #[test]
    fn an_lhs_laid_block_by_block_is_declined_by_a_tma_fill() {
        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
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

        let prepared: Vec<_> = CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(&hw)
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

    fn packed_rows_of_block_values(block_values: u8) -> Packing {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_levels([BlockScale::per_block([block_values, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("one dimension a block"),
            scheme,
        }
    }

    fn packed_tile_order_of_read_words(read_words: usize) -> Packing {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(1));
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("MXFP4 lays a 128 x 8 tile");
        let operand = Operand::of_scheme(&scheme, K, [K, N])
            .and_then(|operand| operand.in_tile_order(order, N, read_words))
            .expect("MXFP4 reads in tile order");
        Packing { operand, scheme }
    }

    #[test]
    fn decoded_load_width_widens_to_full_scale_block() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 32, 4096, 128), 32);
    }

    #[test]
    fn decoded_load_width_caps_at_tile_order_read_values() {
        let packing = packed_tile_order_of_read_words(2);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 32, 4096, 128), 16);
    }

    #[test]
    fn decoded_load_width_caps_at_device_word_vector() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 2, 0, 32, 4096, 128), 16);
    }

    #[test]
    fn decoded_load_width_returns_line_at_single_word_vector() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 1, 0, 32, 4096, 128), 8);
    }

    #[test]
    fn decoded_load_width_halves_for_untiled_start_bytes_alignment() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 4, 8, 32, 4096, 128), 16);
    }

    #[test]
    fn decoded_load_width_halves_for_tile_order_start_bytes_alignment() {
        let packing = packed_tile_order_of_read_words(4);
        assert_eq!(decoded_load_width(8, &packing, 4, 8, 32, 4096, 128), 16);
    }

    #[test]
    fn decoded_load_width_falls_back_to_line_for_three_word_block() {
        let packing = packed_rows_of_block_values(24);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 24, 3072, 64), 8);
    }

    #[test]
    fn decoded_load_width_widens_to_power_of_two_divisor_of_six_word_block() {
        let packing = packed_rows_of_block_values(48);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 48, 6144, 128), 16);
    }

    #[test]
    fn decoded_load_width_halves_when_widest_underfills_units() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 32, 2048, 128), 16);
    }

    #[test]
    fn decoded_load_width_falls_back_to_line_when_all_widened_widths_underfill_units() {
        let packing = packed_rows_of_block_values(32);
        assert_eq!(decoded_load_width(8, &packing, 4, 0, 32, 1024, 128), 8);
    }

    fn rtx_f16_mma() -> Hardware {
        let f16 = ElemType::Float(FloatKind::F16);
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        )
    }

    #[test]
    fn filling_units_counts_planes_along_k() {
        let hw = rtx_f16_mma();
        let problem = MatmulRoutineProblem::dense(512, 512, 512, ElemType::Float(FloatKind::F16));
        let mut settings = CubeStagedMatmulRoutine::settings(&hw)
            .into_iter()
            .next()
            .expect("RTX Pro 6000 lists staged settings");
        settings.microkernel =
            CubeStagedMatmulMicrokernelSettings::in_steps((2, 2), (2, 2), Pipelining::SINGLE);
        settings.microkernel.planes_along_k = NonZeroUsize::new(2).expect("non-zero");
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
            .expect("staged setting with planes_along_k = 2 prepares");
        let expected_planes = blueprint.microkernel.planes().count()
            * blueprint.microkernel.planes_along_k().get()
            * blueprint.microkernel.plane().instruction().planes();
        assert_eq!(blueprint.microkernel.fill().filling_planes, 0);
        assert_eq!(blueprint.microkernel.planes_along_k().get(), 2);
        assert_eq!(
            filling_units(&hw, &blueprint.microkernel),
            expected_planes * hw.plane_size().unwrap_or(1) as usize
        );
    }

    #[test]
    fn filling_units_counts_dedicated_filling_planes() {
        let hw = rtx_f16_mma();
        let problem = MatmulKey::dense(
            ElemType::Float(FloatKind::F16),
            256,
            512,
            64,
            1,
            OperandKey::float(Some(K), MatmulBatching::Batched),
            OperandKey::float(Some(K), MatmulBatching::Shared),
        )
        .to_problem(&hw)
        .expect("dense key builds a problem");
        let (blueprint, _) = CubeStagedFillerMatmulRoutine::settings(&hw)
            .into_iter()
            .find_map(|settings| {
                CubeStagedFillerMatmulRoutine::prepare(&hw, &problem, &settings).ok()
            })
            .expect("dedicated filling planes setting prepares");
        assert!(blueprint.microkernel.fill().filling_planes > 0);
        assert_eq!(
            filling_units(&hw, &blueprint.microkernel),
            blueprint.microkernel.fill().filling_planes * hw.plane_size().unwrap_or(1) as usize
        );
    }

    /// `float_width_in_blocks` narrows `widest` to the largest power-of-two divisor of
    /// `decoding_run` when present, and keeps `widest` when absent.
    #[test]
    fn float_width_in_blocks_narrows_to_power_of_two_divisor_of_decoding_run() {
        let hw = rtx_f16_mma();
        let f16 = ElemType::Float(FloatKind::F16);
        let scheme = tile_order::nvfp4_scheme();
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 groups K"),
            scheme,
        };
        let problem = MatmulRoutineProblem::packed(
            64,
            512,
            512,
            f16,
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        );
        let settings = CubeStagedMatmulRoutine::settings(&hw)
            .into_iter()
            .next()
            .expect("staged setting");
        let (blueprint, _) = CubeStagedMatmulRoutine::prepare(&hw, &problem, &settings)
            .expect("packed staged setting prepares");
        let blocks = MatmulView::new(&problem, CubeStagedMatmulRoutine::ROWS_KIND)
            .expect("valid view")
            .work_item()
            .blocks
            .expect("block-split problem has blocks");
        assert_eq!(
            float_width_in_blocks(
                &problem,
                &blocks,
                &blueprint.partitioning,
                MatmulOperand::Lhs,
                8,
                Some(12),
            ),
            4
        );
        assert_eq!(
            float_width_in_blocks(
                &problem,
                &blocks,
                &blueprint.partitioning,
                MatmulOperand::Lhs,
                8,
                None,
            ),
            8
        );
    }

    /// `packed_width_in_blocks` narrows packed reads to a power-of-two divisor of `decoding_run`
    /// (for example `8` for `run = 24`, never non-power-of-two `24` or non-divisor `16`), and
    /// caps tile-order reads at their planned load width.
    #[test]
    fn packed_width_in_blocks_narrows_to_power_of_two_divisor_of_decoding_run() {
        let row_packing = packed_rows_of_block_values(32);
        assert_eq!(
            packed_width_in_blocks(MatmulOperand::Rhs, &row_packing, 32, Some(24)),
            8
        );
        assert_eq!(
            packed_width_in_blocks(MatmulOperand::Rhs, &row_packing, 16, Some(24)),
            8
        );
        assert_eq!(
            packed_width_in_blocks(MatmulOperand::Rhs, &row_packing, 32, None),
            32
        );

        let tiled_packing = packed_tile_order_of_read_words(2);
        assert_eq!(
            packed_width_in_blocks(MatmulOperand::Rhs, &tiled_packing, 32, Some(32)),
            16
        );
        assert_eq!(
            packed_width_in_blocks(MatmulOperand::Rhs, &tiled_packing, 32, Some(24)),
            8
        );
    }

    /// A float stage-deep unstaged plan loads both inputs in lane runs (`load_plain_run`), so its
    /// blueprint narrows both input vector widths to divide one unit's run of `K` (`depth = 3` ->
    /// `run = 12` narrows `8 -> 4`), while staging both inputs keeps `8`.
    #[test]
    fn float_stage_deep_unstaged_narrows_input_widths_to_divide_lane_run() {
        use cubek_microkernel::matmul::MatmulLayout;

        let hw = rtx_f16_mma();
        let f16 = ElemType::Float(FloatKind::F16);
        let problem = MatmulRoutineProblem::dense(256, 256, 384, f16)
            .laid(MatmulOperand::Rhs, MatmulLayout::Col);

        let unstaged_settings =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 3), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        let (unstaged, _) = prepare_filled(
            &hw,
            &problem,
            &unstaged_settings,
            CubeOrder::RowMajor,
            CubeStagedFill::BY_UNITS,
        )
        .expect("stage-deep unstaged depth=3 prepares");
        assert_eq!(unstaged.microkernel.plane().lane_run(&hw), Some(12));
        assert_eq!(unstaged.widths.lhs, 4);
        assert_eq!(unstaged.widths.rhs, 4);

        let both_settings =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 3), (2, 2), Pipelining::SINGLE);
        let (both, _) = prepare_filled(
            &hw,
            &problem,
            &both_settings,
            CubeOrder::RowMajor,
            CubeStagedFill::BY_UNITS,
        )
        .expect("stage-deep both-staged depth=3 prepares");
        assert_eq!(both.widths.lhs, 8);
        assert_eq!(both.widths.rhs, 8);
    }
}
