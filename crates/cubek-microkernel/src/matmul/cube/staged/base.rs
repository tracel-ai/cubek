use crate::matmul::MatmulBlocks;
use crate::matmul::cube::{
    CubeStagedBoxDecline, CubeStagedFill, CubeStagedFillingDecline,
    CubeStagedMatmulMicrokernelSettings, CubeStagedMatmulResolved, CubeStagedStore,
    MatmulCubeSpace, MatmulPlaneLayout,
};
use crate::matmul::plane::{
    PlaneFragmentDepth, PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel,
    PlaneFragmentMatmulMicrokernelSettings,
};
use crate::matmul::{
    MatmulDestination, MatmulDim, MatmulDimensions, MatmulDimensionsKind, MatmulLayout,
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulRead, MatmulStage,
    MatmulStagingCount, MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::cmma::MatrixLayout;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::space::{ComputeScope, Coverage};
use cubecl::tile::stage::{Pipelining, RingFill, RingRoom, RingShape, StagedOperands};
use cubecl::tile::{BaseRegion, Dimension, FragmentSource, Levels, Scratch, Space, StageStorage};
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, MI, N, NB, NI};
use cubek_std::microkernel::{
    CubePlanes, CubeStaging, FillRegisters, GlobalStream, KernelEstimate, Microkernel,
    OperandSource, RingLayout, StageLayout, StagedOperand,
};
use cubek_std::{Hardware, block_scaled_mma};

/// A box of the output one cube owns: it stages the box's rows of the lhs and columns of the rhs
/// a step of `K` at a time, and its planes each run a [`PlaneFragmentMatmulMicrokernel`] out of every
/// stage.
///
/// Its planes lie over the box along `m` and `n`, each owning a tile of it: independent work,
/// sharing nothing but the stage the cube fills for all of them. They may also lie along `K`,
/// each contracting its own slice of every step of the same tile, their partials merged in
/// shared memory: the cube's planes splitting `K` ([`CubeStagedDrain`]).
///
/// Its settings, with the plane's settings replaced by the plane microkernel the hardware
/// settled. The scratch and the ring are the settings' requests until it is resolved against the
/// box a routine places it in ([`resolve`](Self::resolve)), which counts the room its ring is laid
/// out in and gives the walk its kernel runs ([`CubeStagedMatmulResolution`]). Who fills its
/// stages and who stores its box are the routine's structure:
/// [`candidates`](Microkernel::candidates) fill by the units and store by the fragments, and a
/// routine of another engine sets its own ([`with_fill`](Self::with_fill),
/// [`with_store`](Self::with_store)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedMatmulMicrokernel {
    /// Its decisions, which its queries read and its logic follows from.
    plan: CubeStagedMatmulPlan,
}

/// What a [`CubeStagedMatmulMicrokernel`] decided, and the logic its queries and its trait
/// functions delegate to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CubeStagedMatmulPlan {
    /// What each of its planes runs.
    pub plane: PlaneFragmentMatmulMicrokernel,
    /// Its planes along `m` and `n`, each owning its own tile of the box.
    pub planes: MatmulPlaneLayout,
    /// Planes sharing each tile, each on its own slice of every step of `K`.
    pub planes_along_k: NonZeroUsize,
    /// The window each plane's fragments bounce through where they cannot land on their own.
    pub scratch: Scratch,
    /// The inputs it stages, its planes reading the other where it lies.
    pub staged: StagedOperands,
    /// Stages in flight while its planes contract one, that one included.
    pub pipelining: Pipelining,
    /// Who fills them: the engine the tile moves an operand copied as stored with, and the planes
    /// set aside to fill.
    pub fill: CubeStagedFill,
    /// How a stage its units copy lays out the rows its fragments load
    /// ([`CubeStagedMatmulMicrokernelSettings::stage_layout`]); the default's where a box lands it.
    pub stage_layout: StageLayout,
    /// Who stores its box of the output: the routine's.
    pub store: CubeStagedStore,
    /// What one stage spans along the contraction.
    pub depth: CubeStagedDepth,
    /// How its planes read each operand out of the stages.
    pub reads: MatmulOperands<MatmulRead>,
    /// The block-split space it planned on, every packed input at the reads it takes: the widest
    /// its stage holds whole, where the stage is decoded ([`MatmulBlocks::within`]), or its
    /// planes', where they read the stage as stored. `None` over float inputs.
    pub planned: Option<MatmulBlocks>,
    /// The room its ring is laid out in, as resolving counted the cube's shared memory in it: a
    /// slot at its stage's bytes at their most over every width the operands could bind at, and
    /// the shared memory left beside what the cube holds while its stages are live. The tile lays
    /// the ring out in it, so the slots it declares are the ones counted. `None` until resolved,
    /// and a kernel walks only a resolved microkernel.
    pub room: Option<RingRoom>,
}

/// What one stage of a cube spans along the contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedDepth {
    /// Its planes' steps of `K`.
    Steps,
    /// This many scale blocks of a packed input along `KB`, its planes' steps walking inside each
    /// one: the stage of a product over a block-split space.
    ScaleBlocks(NonZeroUsize),
}

/// How a cube microkernel's planes reach its output once the walk ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedDrain {
    /// One plane along `K`: each plane drains its own tile, through a scratch window where its
    /// fragment cannot land its cells on its own.
    EachPlane,
    /// `planes`, at least two, along the dimension `along` the walk contracts: every plane
    /// replaces a slot of its own in shared memory with its partial of the tile, and the cube adds
    /// the slots cell by cell as it copies the sum out, once it has synchronized: no atomics.
    Merged {
        along: Dimension,
        planes: NonZeroUsize,
    },
}

const NO_PLANE_GROUP_WHY: &str = "this setting deals tiles to plane groups, whose plane group MMA \
                                  this device or product does not take";

const NO_FRAGMENT_WHY: &str = "the device offers no matrix instruction for the product's elements \
                               and sum at these settings' grid";

const NO_BLOCK_SCALED_INSTRUCTION_WHY: &str =
    "no block-scaled matrix instruction takes the two packed inputs' formats";

impl CubeStagedMatmulMicrokernel {
    /// What a device committing to no plane width is declined with.
    pub const NO_PLANE_WIDTH: Decline = Decline::DeviceLacks {
        why: "a plane's matrix instruction needs a plane width the device commits to, and this \
              device commits to none",
    };

    /// What a device with no matrix instruction is declined with.
    pub const NO_MATRIX_INSTRUCTION: Decline = Decline::DeviceLacks {
        why: "the device offers no matrix instruction",
    };

    /// What a float product no matrix instruction opens a sum for is declined with.
    pub const NO_FRAGMENT: Decline = Decline::DeviceLacks {
        why: NO_FRAGMENT_WHY,
    };

    /// What a setting leaving an input unstaged that no plane reads in place is declined with.
    pub const UNSTAGED_UNREAD: Decline = Decline::FormatUnserved {
        why: "a plane cannot read the unstaged input where it lies",
    };

    /// What inputs stage-deep fragments cannot load in lane runs are declined with, one of them
    /// unstaged.
    pub const UNSTAGED_OFF_RUNS: Decline = Decline::FormatUnserved {
        why: "with one input unstaged, stages several steps deep need both inputs 16-bit and \
              contiguous along K",
    };

    /// What a device with no lane runs for the settings' instruction is declined with, an input
    /// unstaged under stage-deep fragments.
    pub const NO_LANE_RUNS: Decline = Decline::DeviceLacks {
        why: "reading an unstaged input several steps at a time needs a lane layout for these \
              settings' instruction on 32-unit planes, and this device has none",
    };

    /// What two packed inputs are declined with on a device with no block-scaled instruction.
    pub const NO_BLOCK_SCALED_INSTRUCTION: Decline = Decline::DeviceLacks {
        why: NO_BLOCK_SCALED_INSTRUCTION_WHY,
    };

    /// What two packed inputs are declined with at settings staging more than one step.
    pub const PACKED_PAIR_STAGES_ONE_STEP: Decline = Decline::ShapeUnserved {
        why: "two packed inputs are read as stored, one instruction step of K a stage, and these \
              settings stage more",
    };

    /// What a packed input no matrix instruction takes once decoded is declined with.
    pub const NO_DECODED_INSTRUCTION: Decline = Decline::DeviceLacks {
        why: "no matrix instruction for the float input has a step of K that divides the scale block",
    };

    /// What a step of K that is not whole scale blocks is declined with.
    pub const DECODED_STEP_UNWHOLE: Decline = Decline::ShapeUnserved {
        why: "these settings' step of K is not whole scale blocks",
    };

    /// What candidates a routine's copy engine takes none of are declined with.
    pub const LANDED_UNSUMMED: Decline = Decline::DeviceLacks {
        why: "the operands the copy engine lands open no sum on these settings' planes",
    };

    /// What a packed item whose scales do not group `K` is declined with.
    pub const UNGROUPED_K: Decline = Decline::FormatUnserved {
        why: "the packed staged matmul stages K a scale block at a time, and this packed input's scales do not group K",
    };

    /// What a fill that an engine moves is declined with, its planes reading an input in place: the
    /// engine moves both inputs as they are bound for it.
    pub const IN_PLACE_BY_ENGINE: Decline = Decline::Unserved {
        why: "a copy engine lands every input it fills in a stage, so it reads none where it lies",
    };

    /// What a whole-grid scratch is declined with where the planes write their own cells: it runs as
    /// the one-tile scratch does, so a race would time one kernel twice.
    pub const NOTHING_TO_BOUNCE: Decline = Decline::Unserved {
        why: "a whole-grid scratch holds what the planes bounce, and these planes write their own cells",
    };

    /// The microkernel `settings` ask for, its planes running `plane`, a stage spanning `depth`
    /// along the contraction, each operand read as `reads` says.
    pub fn new(
        settings: &CubeStagedMatmulMicrokernelSettings,
        plane: PlaneFragmentMatmulMicrokernel,
        depth: CubeStagedDepth,
        reads: MatmulOperands<MatmulRead>,
    ) -> Self {
        Self {
            plan: CubeStagedMatmulPlan {
                plane,
                planes: settings.planes,
                planes_along_k: settings.planes_along_k,
                scratch: settings.scratch,
                staged: settings.staged,
                pipelining: settings.pipelining,
                fill: CubeStagedFill::BY_UNITS,
                stage_layout: settings.stage_layout,
                store: CubeStagedStore::Fragments,
                depth,
                reads,
                planned: None,
                room: None,
            },
        }
    }

    /// This microkernel with its stages filled as `fill` says: the routine's structure, which
    /// [`candidates`](Microkernel::candidates) leave at the units' fill.
    pub fn with_fill(self, fill: CubeStagedFill) -> Self {
        Self {
            plan: CubeStagedMatmulPlan { fill, ..self.plan },
        }
    }

    /// This microkernel with its box stored as `store` says: the routine's structure, which
    /// [`candidates`](Microkernel::candidates) leave at the fragments' store.
    pub fn with_store(self, store: CubeStagedStore) -> Self {
        Self {
            plan: CubeStagedMatmulPlan { store, ..self.plan },
        }
    }

    /// What each of its planes runs.
    pub fn plane(&self) -> &PlaneFragmentMatmulMicrokernel {
        &self.plan.plane
    }

    /// Its planes along `m` and `n`, each owning its own tile of the box.
    pub fn planes(&self) -> MatmulPlaneLayout {
        self.plan.planes
    }

    /// Planes sharing each tile, each on its own slice of every step of `K`.
    pub fn planes_along_k(&self) -> NonZeroUsize {
        self.plan.planes_along_k
    }

    /// Stages in flight while its planes contract one, that one included.
    pub fn pipelining(&self) -> Pipelining {
        self.plan.pipelining
    }

    /// Who fills its stages: the engine that moves an operand copied as stored, and the planes set
    /// aside to fill.
    pub fn fill(&self) -> CubeStagedFill {
        self.plan.fill
    }

    /// The window each plane's fragments bounce through where they cannot land on their own.
    pub fn scratch(&self) -> Scratch {
        self.plan.scratch
    }

    /// What one of its stages spans along the contraction.
    #[cfg(feature = "testing")]
    pub fn depth(&self) -> CubeStagedDepth {
        self.plan.depth
    }

    /// The room its ring takes beside what else its cube holds: `None` until it is resolved
    /// ([`resolve`](Self::resolve)).
    #[cfg(any(test, feature = "testing"))]
    pub fn room(&self) -> Option<RingRoom> {
        self.plan.room
    }

    /// Who stores its box of the output.
    pub fn store(&self) -> CubeStagedStore {
        self.plan.store
    }

    /// The inputs it stages, its planes reading the other where it lies.
    pub fn staged(&self) -> StagedOperands {
        self.plan.staged
    }

    /// How its planes read each operand out of the stages.
    pub fn reads(&self) -> MatmulOperands<MatmulRead> {
        self.plan.reads
    }

    /// The element of inputs decoded by the fill, or `None` when both are staged as stored.
    pub fn decoded(&self) -> Option<ElemType> {
        self.plan.reads.decoded_stage()
    }

    /// The item its planes contract, of `item`: `item` itself where every input is float, or its
    /// inputs read at the element its fill rounds them to; its packed inputs decoded where its
    /// fill decodes them into the stages
    /// ([`MatmulWorkItem::decoded`]); read as stored where it stages them as they lie
    /// ([`MatmulWorkItem::as_stored`]).
    ///
    /// # Assumptions
    ///
    /// - `item` is an item it was listed for ([`candidates`](Microkernel::candidates)).
    ///
    /// # Panics
    ///
    /// Where `item` holds packed inputs it stages as they lie that cannot be read as stored.
    pub fn contracted(&self, item: &MatmulWorkItem) -> MatmulWorkItem {
        self.plan.contracted(item)
    }

    /// Whether it stages `operand`, an input.
    #[cfg(feature = "testing")]
    pub fn stages(&self, operand: MatmulOperand) -> bool {
        self.plan.stages(operand)
    }

    /// The box one step of its walk through `K` stages, in the space `cube_space` its cube covers:
    /// the first level of its [`tiling_in`](Self::tiling_in) the box's roles that walks `K` (its
    /// blocks, in a block-split space), cut from that space.
    ///
    /// # Assumptions
    ///
    /// - `cube_space` is stated over the dimensions its planes contract.
    ///
    /// # Panics
    ///
    /// Where no level of its tiling walks the contraction of `cube_space`.
    pub fn stage(&self, cube_space: &MatmulCubeSpace) -> MatmulStage {
        self.plan.stage(cube_space)
    }

    /// [`launch_tiling`](Self::launch_tiling) over a box holding `roles` roles of a weight whose
    /// columns hold several matrices: its [`tiling_in`](Self::tiling_in) them.
    ///
    /// # Panics
    ///
    /// As [`tiling_in`](Self::tiling_in).
    pub fn launch_tiling_in(&self, roles: usize) -> Levels {
        self.plan.launch_tiling_in(roles)
    }

    /// The levels inside one cube's box holding `roles` roles of a weight whose columns hold
    /// several matrices ([`MatmulCubeSpace::roles`]): its statement's
    /// [`tiling`](MatmulStatement::tiling), its planes cutting the roles first, so each holds one
    /// ([`MatmulPlaneLayout::counts_in`]).
    ///
    /// # Assumptions
    ///
    /// As [`MatmulPlaneLayout::counts_in`].
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn tiling_in(&self, roles: usize) -> Levels {
        self.plan.tiling_in(roles)
    }

    /// Whether a masked output makes the planes bounce their fragments through scratch: the
    /// instruction bounces its cells and the planes store their fragments into the output
    /// itself. The one place the rule lives; a launch that must bounce masks its output.
    pub fn bounces_masked_output(&self) -> bool {
        self.plan.bounces_masked_output()
    }

    /// This microkernel with its planes as the tile layer opens its kernel's sum on `item`'s
    /// inputs, as the kernel does ([`PlaneFragmentMatmulMicrokernel::opened_on`]): the planes the tile
    /// cuts take its pick for those sources, the others keep theirs where it is the tile's pick.
    /// `None` where the tile picks nothing for them, or another instruction than the planes
    /// state: the kernel would contract through another instruction than the plan sized, or find
    /// none and fail to expand. Its planes as they are where an input's source is not stated
    /// here: packed codes staged as they are stored.
    pub fn summed(self, hw: &Hardware, item: &MatmulWorkItem) -> Option<Self> {
        Some(Self {
            plan: self.plan.summed(hw, item)?,
        })
    }

    /// The levels a cube launches: its statement's [`tiling`](MatmulStatement::tiling), beside
    /// the planes its fill sets aside to fill the stages. Those take no tile of any level, so they
    /// change no box or stage the tiling's placement gave; launched over its tiling instead, a
    /// cube would hold too few planes for its fill.
    pub fn launch_tiling(&self) -> Levels {
        self.launch_tiling_in(1)
    }

    /// This microkernel as `hw` runs it for `item`, handed the box `cube_space` (of its
    /// statement's [`tiling`](MatmulStatement::tiling) placed over the problem): its ring and
    /// scratch decided, how its stages hold their cells, the width of its planes and the shared
    /// memory a cube holds. The routine launches it over its
    /// [`launch_tiling`](Self::launch_tiling). Whether its fill and store engines serve the
    /// problem's buffers is the routine's to check.
    ///
    /// Its fragments bounce through a scratch wherever they cannot land their cells on their own:
    /// into an output they add into, where the planes merge along `K`, and into one they cannot
    /// address whole, a tile the output's edge cuts short, an output not laid in rows or a sink. A
    /// manual fragment's cells
    /// land on their own.
    ///
    /// Whether this problem's edge cuts a tile short reads the exact `m`, which a tune key
    /// anchors, and an output's layout is not in the key: the problem a candidate is ranked on
    /// and the one it launches on can differ on these alone, and what the tuner ranked has to be
    /// what launches. So what resolving decides beyond the bounce itself reads the window
    /// wherever its fragments *can* bounce: the shared memory it holds charges that window, and
    /// planes set aside to fill a stage are refused wherever a fragment can bounce.
    ///
    /// # Assumptions
    ///
    /// - `item` is [`contracted`](Self::contracted) of the stated item, and `packings` are the
    ///   stated item's packed inputs before [`contracted`](Self::contracted) decodes them away.
    /// - `neighbours` states what the routine holds in shared memory beside the cube's stages
    ///   while they are live.
    ///
    /// # Guarantees
    ///
    /// - The room the resolution's walk lays its ring out in is the one its shared memory counts
    ///   the ring in, the resolved microkernel estimating it: wherever the tile finds the fill
    ///   [`StagedOperand::ring_fill`] finds, the ring's slots take no more than is counted.
    /// - The resolution's walk never merges its planes along `K` into a box the TMA engine stores.
    ///
    /// # Errors
    ///
    /// A matrix instruction on a device that commits to no plane width; an input read where it
    /// lies beside a fill an engine moves ([`IN_PLACE_BY_ENGINE`](Self::IN_PLACE_BY_ENGINE)); a
    /// whole-grid scratch for planes that bounce nothing
    /// ([`NOTHING_TO_BOUNCE`](Self::NOTHING_TO_BOUNCE));
    /// planes set aside to fill where they cannot be ([`CubeStagedFillingDecline`]); a plane group
    /// MMA its fill and drain do not serve; planes merging along `K` into a box the TMA engine
    /// stores ([`CubeStagedBoxDecline::SplitAlongK`]).
    pub fn resolve(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        cube_space: &MatmulCubeSpace,
        neighbours: CubeStagedNeighbours,
    ) -> Result<CubeStagedMatmulResolution, Decline> {
        CubeStagedMatmulResolution::in_cube_space(self, hw, item, packings, cube_space, neighbours)
    }

    /// [`resolve`](Self::resolve) for a routine that places the box and lays the stages out
    /// itself ([`CubeStagedBox`]).
    ///
    /// # Assumptions
    ///
    /// - As [`resolve`](Self::resolve), with `placed.neighbours` stating what the routine holds in
    ///   shared memory beside the cube's stages while they are live.
    ///
    /// # Guarantees
    ///
    /// - As [`resolve`](Self::resolve).
    ///
    /// # Errors
    ///
    /// As [`resolve`](Self::resolve).
    pub fn resolve_in(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        placed: &CubeStagedBox,
    ) -> Result<CubeStagedMatmulResolution, Decline> {
        CubeStagedMatmulResolution::new(self, hw, item, packings, placed)
    }

    /// What `take` makes of the first candidate it takes, else why it took none, both from one
    /// listing: a routine asks [`admits`](Microkernel::admits) first.
    ///
    /// # Errors
    ///
    /// The first cause that leaves no candidate, or [`LANDED_UNSUMMED`](Self::LANDED_UNSUMMED)
    /// where `take` refused every one.
    pub fn first_candidate<T>(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        take: impl FnMut(Self) -> Option<T>,
    ) -> Result<T, Decline> {
        let (mut unread, mut stands) = (None, false);
        let taken = CubeStagedMatmulPlan::opened(hw, item, settings)
            .filter(|candidate| {
                let read = candidate.plan.reads_unstaged_where_it_lies(hw, item);
                read.map_err(|why| unread = Some(why)).is_ok()
            })
            .inspect(|_| stands = true)
            .find_map(take);
        taken.ok_or_else(|| match stands {
            true => Self::LANDED_UNSUMMED,
            false => Self::emptied(hw, item, settings, unread),
        })
    }
}

impl CubeStagedMatmulMicrokernel {
    /// What its units compute on `item`'s inputs between loading them and contracting them over
    /// `stage`, their costliest as [`StagedOperand::stage_fill`] ranks them: what its fill
    /// computes, or, where it stages a packed rhs as stored and its planes decode it as they load
    /// its fragments, that decode, unless the fill decodes too.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item as stated, its packed inputs undecoded.
    pub fn contraction_fill(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> MoveFill {
        self.plan.contraction_fill(item, stage)
    }

    /// The engine of the loads its units wait on filling `stage` for `item`
    /// ([`StagedOperand::stage_engine`]).
    pub fn stage_engine(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> CopyEngine {
        self.plan.stage_engine(item, stage)
    }

    /// The ring an estimate counts: laid out in the room resolving counted it in, as the tile
    /// lays it out.
    ///
    /// # Assumptions
    ///
    /// - The microkernel is resolved ([`resolve`](Self::resolve)), as a prepared blueprint's is.
    /// - `item` is the item as stated, its packed inputs undecoded: their packings are what makes
    ///   a fill decode.
    ///
    /// # Panics
    ///
    /// Where the microkernel is not resolved.
    pub fn estimated_ring(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> RingShape {
        self.plan.estimated_ring(item, stage)
    }

    /// Set the shared-memory traffic of `estimate`'s staging, its cube walking `boxes` values of
    /// each input of `item`: the cube writes its box of every input it stages once, as its stages
    /// hold it, and each of its planes reads its own rows of the lhs and columns of the rhs, so a
    /// box of the lhs is read once for every plane along `N`, and a box of the rhs once for every
    /// plane along `M`. In a walk its units fill
    /// ([`filled_by_units`](cubek_std::microkernel::CubeStaging::filled_by_units)), a packed rhs
    /// its planes decode as they load its fragments is read at the lhs's element, the one they
    /// decode it into: every plane decodes every value it reads, which costs it at least what
    /// reading the value decoded would. A walk an engine fills reads it as its stages hold it. An
    /// input its planes read where it lies moves nothing through shared memory.
    ///
    /// # Assumptions
    ///
    /// - `item` is the item as stated, its packed inputs undecoded.
    /// - Where `estimate.staging` is `Some`, its `engine` is already populated.
    pub fn count_shared(
        &self,
        item: &MatmulWorkItem,
        boxes: MatmulOperands<u64>,
        estimate: &mut KernelEstimate,
    ) {
        count_shared_traffic(&self.plan, item, boxes, estimate)
    }
}

/// The box a routine places a cube microkernel in where it states the stage itself rather than
/// by the microkernel's own tiling.
#[derive(Debug, Clone)]
pub struct CubeStagedBox {
    /// The box one step of the walk through the contraction stages.
    pub stage: MatmulStage,
    /// Planes a cube holds that contract.
    pub contracting_planes: usize,
    /// How the output is written: masked where the boxes overhang it
    /// ([`MatmulCubeSpace::overhangs_output`]) or its layout asks it
    /// ([`MatmulMicrokernel::output_write`]), or where the routine placing the box has its
    /// fragments write under the mask, as a convolution does wherever they can bounce. A masked
    /// write is one a fragment's store cannot make, so a fragment that can bounce does, through
    /// scratch ([`CubeStagedMatmulMicrokernel::bounces_masked_output`]).
    pub output_write: MatmulOutputWrite,
    /// How the stages hold their cells, where the routine lays them out and the microkernel's
    /// layout does not.
    pub storage: Option<StageStorage>,
    /// What shares the cube's shared memory with its stages while they are live.
    pub neighbours: CubeStagedNeighbours,
}

/// What shares a cube's shared memory with its stages while they are live, besides the box the
/// TMA engine stores, which the microkernel counts itself: the ring leaves room for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeStagedNeighbours {
    /// Where the windows its planes' fragments bounce through, and the accumulator they merge
    /// in, open as the sum drains.
    pub windows: CubeStagedWindowPlacement,
    /// Bytes the routine itself holds beside the stages, such as the word a last arrival learns
    /// its count in.
    pub routine_bytes: usize,
}

impl CubeStagedNeighbours {
    /// No neighbours: the windows open in the stages' bytes once the walk has freed them, and the
    /// routine holds no bytes of its own.
    pub const NONE: Self = Self {
        windows: CubeStagedWindowPlacement::InFreedStages,
        routine_bytes: 0,
    };
}

/// Where the windows a cube's fragments bounce through, and the accumulator its planes merge in,
/// open as its sum drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CubeStagedWindowPlacement {
    /// In the stages' bytes, once the walk has freed them.
    InFreedStages,
    /// Beside the stages, which stay live: a cube that walks several boxes in turn keeps its
    /// stages across them.
    BesideStages,
}

/// A cube microkernel resolved against its box ([`CubeStagedMatmulMicrokernel::resolve`]), and what
/// resolving decided: the walk its kernel runs, how its stages hold their cells, the width of its
/// planes, and the bytes of shared memory one cube holds, what its routine holds beside its stages
/// included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedMatmulResolution {
    /// The microkernel, its room counted: what a routine estimates.
    pub microkernel: CubeStagedMatmulMicrokernel,
    /// What its kernel runs.
    pub walk: CubeStagedMatmulResolved,
    /// How its stages hold their cells: the routine's layout where it lays them out, the one a
    /// landed box takes, or the one its units copy in.
    pub storage: StageStorage,
    /// Units of each of its planes, which its launch's plane width must match.
    pub plane_width: u32,
    /// Bytes of shared memory one cube holds, what its routine holds beside its stages included.
    pub shared_memory_bytes: usize,
}

impl CubeStagedMatmulResolution {
    /// [`CubeStagedMatmulMicrokernel::resolve`]'s resolution: `microkernel` in the box its own
    /// tiling places in `cube_space`, beside `neighbours`.
    pub(crate) fn in_cube_space(
        microkernel: CubeStagedMatmulMicrokernel,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        cube_space: &MatmulCubeSpace,
        neighbours: CubeStagedNeighbours,
    ) -> Result<Self, Decline> {
        let output_write = match cube_space.overhangs_output {
            true => MatmulOutputWrite::Masked,
            false => microkernel.output_write(item.layouts.out),
        };
        let placed = CubeStagedBox {
            stage: microkernel.stage(cube_space),
            contracting_planes: microkernel.plan.contracting_planes(),
            output_write,
            storage: None,
            neighbours,
        };
        Self::new(microkernel, hw, item, packings, &placed)
    }

    /// [`CubeStagedMatmulMicrokernel::resolve_in`]'s resolution: `microkernel` in `placed`.
    pub(crate) fn new(
        microkernel: CubeStagedMatmulMicrokernel,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        placed: &CubeStagedBox,
    ) -> Result<Self, Decline> {
        let plan = microkernel.plan;
        let stage = &placed.stage;
        let plane_width = plan.plane.instruction().units(hw)?;
        let operands = plan.staged_operands(item, stage, packings);
        let by_engine = operands
            .iter()
            .any(|operand| operand.engine != CopyEngine::Units);
        if plan.staged != StagedOperands::Both && by_engine {
            return Err(CubeStagedMatmulMicrokernel::IN_PLACE_BY_ENGINE);
        }
        if plan.store == CubeStagedStore::Tma
            && let Some(decline) = CubeStagedBoxDecline::of_split(plan.planes_along_k)
        {
            return Err(decline.into());
        }
        let instruction = plan.plane.instruction();
        let drain = plan.drain();
        // A box the TMA engine stores is drained whole into shared memory first, and the
        // descriptor clips it at the output's edge: no fragment's window is cut short there.
        let cut_short = match (placed.output_write, plan.bounces_masked_output()) {
            (MatmulOutputWrite::Masked, true) => true,
            (MatmulOutputWrite::Masked, false) | (MatmulOutputWrite::Direct, _) => false,
        };
        let window = match plan.plane.cost().bounced_cell {
            Some(_) => plan.scratch.at_least_bouncing(true),
            None => Scratch::None,
        };
        if plan.scratch == Scratch::WholeGrid && window == Scratch::None {
            return Err(CubeStagedMatmulMicrokernel::NOTHING_TO_BOUNCE);
        }
        let merges = matches!(drain, CubeStagedDrain::Merged { .. });
        let bounces = merges || cut_short || item.destination == MatmulDestination::Sink;
        let scratch = match bounces {
            true => window,
            false => Scratch::None,
        };
        let fill = plan.fill;
        if fill.filling_planes > 0
            && let Some(decline) = CubeStagedFillingDecline::new(
                fill.engine,
                plan.pipelining,
                window,
                plan.planes_along_k,
            )
        {
            return Err(decline.into());
        }
        if let PlaneFragmentInstruction::Wgmma { .. } = instruction
            && let Some(decline) = CubeStagedWgmmaDecline::new(&fill, drain)
        {
            return Err(decline.into());
        }
        // A box lands a stage as one run of whole rows, as the instruction reads it; the units
        // copy it in the layout the setting names, its rows arranged as the instruction reads
        // them. Under a box the setting names nothing, so it resolves to the default's, and a table
        // sees one launch rather than timing its twins. A storage the routine lays out is the one
        // launched, whatever the setting.
        let (storage, stage_layout) = match (&placed.storage, fill.engine) {
            (Some(storage), _) => (
                storage.clone(),
                CubeStagedMatmulMicrokernelSettings::SWIZZLED,
            ),
            (None, CopyEngine::Tma) => (
                plan.plane.landed_stage_storage(stage),
                CubeStagedMatmulMicrokernelSettings::SWIZZLED,
            ),
            (
                None,
                engine @ (CopyEngine::Units | CopyEngine::AsyncCopy | CopyEngine::LoadMatrix),
            ) => plan.copied_stage_storage(engine, stage),
        };
        let settled = CubeStagedMatmulPlan {
            scratch,
            stage_layout,
            ..plan
        };
        let memory = settled.shared_memory_of(hw, item, packings, placed, &storage, window);
        let microkernel = CubeStagedMatmulMicrokernel {
            plan: CubeStagedMatmulPlan {
                room: Some(memory.room),
                ..settled
            },
        };
        Ok(Self {
            walk: CubeStagedMatmulResolved::new(&microkernel, packings, memory.room),
            microkernel,
            storage,
            plane_width,
            shared_memory_bytes: memory.bytes,
        })
    }
}

/// Bytes of shared memory one cube holds, and the room its ring is laid out in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct CubeStagedSharedMemory {
    pub bytes: usize,
    pub room: RingRoom,
}

impl Microkernel for CubeStagedMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeStagedMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str = "this device runs no plane of these settings";

    /// A star around the default, one dimension a setting names at a time: the fragment grid, the
    /// plane layout. Then the named boxes a star moving one dimension never reaches: the deep
    /// ones, two instruction steps of `K` a stage, which read longer runs of a col rhs's rows; the
    /// small ones a short problem fills the device with; the small cubes, one to four planes on a
    /// line each holding a deep grid, where a small instruction (an `8×8×8` simdgroup matrix)
    /// contracts more per shared read and more cubes fit a core. Then the named ones with a second
    /// stage in flight. The instruction is the tile layer's
    /// ([`Instruction::for_accumulator`](cubecl::tile::Instruction::for_accumulator)), never a
    /// setting.
    ///
    /// Then the default's grid on two by two planes and the small cube four fragments deep on two
    /// planes, each with its stage's rows in order ([`StageLayout::Blocks`]): a col rhs's
    /// fragments load down `K`, where the padding that spreads a row rhs's loads across banks
    /// can cost more than the conflicts it saves.
    ///
    /// Then the planes splitting `K`
    /// ([`SPLIT_ALONG_K`](CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K)), then two and eight of
    /// them, the whole partition resident in the scratch, a second stage in flight, on four and
    /// two planes along `K`, and on two along `n` of two along `K` each
    /// ([`SPLIT_ALONG_K_ON_TWO_ALONG_N`](CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K_ON_TWO_ALONG_N));
    /// and a box one fragment high
    /// ([`SPLIT_ALONG_K_ONE_FRAGMENT_HIGH`](CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K_ONE_FRAGMENT_HIGH)),
    /// one stage and two in flight.
    ///
    /// The engine that fills the stages is the tile's, never a setting: no two settings differ
    /// in it.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed()
    }

    /// Items on matmul's own dimensions, which it places and stages in; a packed one, against a
    /// packed input whose scales group `K`, which it stages a block at a time.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        CubeStagedMatmulPlan::admits(item)
    }

    /// Every plane microkernel this device offers, at the settings' layout and requests; against
    /// packed inputs, those over their block-split space
    /// (`candidates_in_blocks`). Each one whose sum the tile layer opens in the instruction its
    /// planes run, its planes as that sum opens ([`summed`](CubeStagedMatmulMicrokernel::summed)).
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        CubeStagedMatmulPlan::opened(hw, item, settings).filter(|candidate| {
            candidate
                .plan
                .reads_unstaged_where_it_lies(hw, item)
                .is_ok()
        })
    }

    fn best(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        Self::admits(item)?;
        Self::first_candidate(hw, item, settings, Some)
    }

    /// Its ring reads both operands out of their tiles a stage at a time, in stretches of the
    /// stage's extent along each one's contiguous dimension, one element wide where the TMA engine
    /// fills it. Each plane drains its tile, into the output or merged along `K` into its slot in
    /// shared memory, which the cube copies out at the output's width, in the lines the tile writes
    /// it in ([`StepCost::line_requirement`](cubecl::tile::StepCost::line_requirement)). Its
    /// planes' reads are the plane microkernel's.
    fn vectorize(
        &self,
        cube_space: &MatmulCubeSpace,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        require_vectors(&self.plan, cube_space, vectorization)
    }

    /// Its ring, staging a step of `K` at a time for all its planes: rows of the lhs contiguous
    /// along the whole of `K` a cube walks, of the rhs along the stage's `n`, or along the whole of
    /// `K` for a col rhs bound in its buffer's order. Its drain: each plane writing its tile a
    /// row of it at a time, or every plane writing its partial box into its slot before the cube
    /// copies their sum out a row of the box at a time, with no atomics. Then its planes'
    /// microkernel, for the work. Over a block-split space, its ring stages whole scale blocks
    /// (`estimate_in_blocks`).
    ///
    /// # Assumptions
    ///
    /// - The microkernel is resolved ([`resolve`](Self::resolve)), as a prepared blueprint's is.
    /// - `item` is the item as stated, its packed inputs undecoded.
    ///
    /// # Panics
    ///
    /// Where the microkernel is not resolved.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate_into(&self.plan, item, cube_space, planes, estimate)
    }
}

impl CubeStagedMatmulMicrokernel {
    /// How its planes reach its output: each its own tile, or merged along `K`.
    pub(crate) fn drain(&self) -> CubeStagedDrain {
        self.plan.drain()
    }

    /// Why no candidate stands, `unread` being why the last plane whose sum opened does not read
    /// its unstaged input, if any opened.
    fn emptied(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        unread: Option<Decline>,
    ) -> Decline {
        if settings.plane.holder == ComputeScope::MMA_PLANE_GROUP {
            return Self::elements_refusal(hw, item, settings.plane.holder, NO_PLANE_GROUP_WHY);
        }
        if hw.plane_dim().is_err() {
            return Self::NO_PLANE_WIDTH;
        }
        if !hw.offers_matrix_instruction() {
            return Self::NO_MATRIX_INSTRUCTION;
        }
        if let Some(why) = unread {
            return why;
        }
        match item.blocks {
            None => Self::elements_refusal(hw, item, settings.plane.holder, NO_FRAGMENT_WHY),
            Some(space) => Self::refusal_in_blocks(hw, item, settings, space),
        }
    }

    /// `why`, as the device's lack where it has no matrix instruction for the item's elements,
    /// as bound or rounded.
    fn elements_refusal(
        hw: &Hardware,
        item: &MatmulWorkItem,
        holder: ComputeScope,
        why: &'static str,
    ) -> Decline {
        let offered =
            |item: &MatmulWorkItem| PlaneFragmentMatmulMicrokernel::offered_for(hw, item, holder);
        match offered(item)
            || item
                .rounded()
                .is_some_and(|read| offered(&item.read_as(read)))
        {
            true => Decline::Unserved { why },
            false => Decline::DeviceLacks { why },
        }
    }

    /// Why no plane opens over the block-split `space` of `item`.
    fn refusal_in_blocks(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        space: MatmulBlocks,
    ) -> Decline {
        if space.packings.lhs.is_some() && space.packings.rhs.is_some() {
            // At one step a stage, the listing that came back empty is the one to ask.
            let opens_at_one_step = settings.stage_steps.get() > 1
                && CubeStagedMatmulPlan::opened(hw, item, &settings.stage_steps(1))
                    .next()
                    .is_some();
            return match (opens_at_one_step, block_scaled_mma(hw).next()) {
                (true, _) => Self::PACKED_PAIR_STAGES_ONE_STEP,
                (false, Some(_)) => Decline::FormatUnserved {
                    why: NO_BLOCK_SCALED_INSTRUCTION_WHY,
                },
                (false, None) => Self::NO_BLOCK_SCALED_INSTRUCTION,
            };
        }
        let item = &item.with_blocks(space.finest());
        let plane = CubeStagedMatmulPlan::block(item).and_then(|block| {
            PlaneFragmentMatmulMicrokernel::decoding_plane(
                hw,
                &item.decoded(),
                &PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
                block,
            )
        });
        match plane {
            None => Self::NO_DECODED_INSTRUCTION,
            Some(_) => Self::DECODED_STEP_UNWHOLE,
        }
    }
}

impl CubeStagedMatmulPlan {
    /// The planes whose sum opens, before the input each leaves unstaged is checked.
    fn opened(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
    ) -> impl Iterator<Item = CubeStagedMatmulMicrokernel> {
        let float = item
            .blocks
            .is_none()
            .then(|| Self::as_stored_candidates(hw, item, settings));
        let packed = item
            .blocks
            .is_some()
            .then(|| Self::candidates_in_blocks(hw, item, settings));
        (float.into_iter().flatten())
            .chain(packed.into_iter().flatten())
            .filter_map(|candidate| candidate.summed(hw, item))
    }

    /// The planes of an item it stages as it lies, a float one or one read as stored: where its
    /// inputs may be rounded ([`MatmulWorkItem::rounded`]), first every plane on a matrix
    /// instruction over the rounded inputs, which the units' fill decodes into its stages as it
    /// loads them; then every plane microkernel this device offers for `item`, at the settings'
    /// layout and requests.
    ///
    /// Rounded first, as the multi-level routines promote an `f32` product to tf32 where they
    /// may: on a device whose matrix instructions take no `f32`, no exact plane runs.
    fn as_stored_candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
    ) -> impl Iterator<Item = CubeStagedMatmulMicrokernel> {
        // The rounded item is built here, and a plane's candidates borrow the item they are
        // handed, so its planes are listed before the iterator leaves.
        let rounded: Vec<CubeStagedMatmulMicrokernel> =
            item.rounded().map_or_else(Vec::new, |read| {
                let reads = MatmulOperands::inputs_at(read);
                PlaneFragmentMatmulMicrokernel::candidates(hw, &item.read_as(read), &settings.plane)
                    .map(|plane| {
                        CubeStagedMatmulMicrokernel::new(
                            settings,
                            plane,
                            CubeStagedDepth::Steps,
                            reads,
                        )
                    })
                    .collect()
            });
        // A packed rhs's plane reads the stage as the rhs is stored, `K` in its blocks.
        let as_stored = PlaneFragmentMatmulMicrokernel::candidates(hw, item, &settings.plane)
            .map(|plane| match plane.blocks() {
                Some(_) => plane.reading_a_stage_as_stored(),
                None => plane,
            })
            .map(|plane| {
                CubeStagedMatmulMicrokernel::new(
                    settings,
                    plane,
                    CubeStagedDepth::Steps,
                    MatmulOperands::AS_BOUND,
                )
            });
        rounded.into_iter().chain(as_stored)
    }

    /// The planes over the block-split space of `item`: first those reading its packed inputs as
    /// stored ([`MatmulWorkItem::as_stored`]), where the device has an instruction over their
    /// values, then those on the stages they are decoded into
    /// ([`decoding_candidate`](Self::decoding_candidate)).
    fn candidates_in_blocks(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
    ) -> impl Iterator<Item = CubeStagedMatmulMicrokernel> {
        // A stage read as stored is one step of the instruction: deeper ones are the decoding
        // planes' alone. The stored item is built here, and a plane's candidates borrow the item
        // they are handed, so its planes are listed before the iterator leaves.
        let one_step = settings.stage_steps.get() == 1;
        let as_stored: Vec<CubeStagedMatmulMicrokernel> = match item.as_stored() {
            Some(stored) if one_step => Self::as_stored_candidates(hw, &stored, settings)
                .map(|candidate| CubeStagedMatmulMicrokernel {
                    plan: CubeStagedMatmulPlan {
                        planned: candidate.plan.plane.blocks(),
                        ..candidate.plan
                    },
                })
                .collect(),
            _ => Vec::new(),
        };
        as_stored
            .into_iter()
            .chain(Self::decoding_candidate(hw, item, settings))
    }

    /// The plane against the packed inputs of `item`, at `settings` counted in its steps: the
    /// float product's plane microkernel on the decoded stages, on the tile layer's instruction,
    /// one under which a step of `K`, the stage, is whole scale blocks, each a whole number of the
    /// instruction's steps. A plane holds the settings' steps of `M` and `N` and walks the
    /// settings' steps of `K` through each stage
    /// ([`CubeStagedMatmulMicrokernelSettings::stage_steps`]), block by block, in the
    /// instruction's calls ([`BaseRegion::instructions`]). The units filling each stage decode
    /// every packed input into [`MatmulWorkItem::decoded_element`].
    fn decoding_candidate(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &CubeStagedMatmulMicrokernelSettings,
    ) -> Option<CubeStagedMatmulMicrokernel> {
        let space = item.blocks?;
        // This fill decodes a packed input at its floating-point partner's element.
        // Two packed inputs can still use the as-stored candidates.
        if space.packings.lhs.is_some() && space.packings.rhs.is_some() {
            return None;
        }
        // The step is planned on every packed input's finest reads, which every wider read is
        // whole numbers of; the inputs are then read as widely as they were bound and the stage,
        // the window its units fill, holds whole.
        let finest = space.finest();
        let item = &item.with_blocks(finest);
        let (block, read) = (CubeStagedMatmulPlan::block(item)?, item.decoded_element());
        let vectors = finest
            .operands()
            .vector_region(hw, &MatmulOperands::all(read));
        let plane = PlaneFragmentMatmulMicrokernel::decoding_plane(
            hw,
            &item.decoded(),
            &PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
            block,
        )?;
        let [(_, m), (_, n), (_, k)] = plane.instruction().shape();
        let region = BaseRegion::new(&vectors, Space::new(&[(M, m), (N, n), (K, k)]));
        let block = Space::new(&[(K, block)]);
        let blocks = region.space().count_along(K, &block)?;
        let depth = block.count_along(K, region.instruction())?;
        let along_m = settings
            .plane
            .along_m
            .checked_mul(NonZeroUsize::new(region.instructions(M))?)?;
        let along_n = settings
            .plane
            .along_n
            .checked_mul(NonZeroUsize::new(region.instructions(N))?)?;
        let plane = plane.widened(along_m, along_n, NonZeroUsize::new(depth)?);
        let stage_blocks = NonZeroUsize::new(blocks)?.checked_mul(settings.stage_steps)?;
        let window = stage_blocks.get() * block.along(K);
        let candidate = CubeStagedMatmulMicrokernel::new(
            settings,
            plane,
            CubeStagedDepth::ScaleBlocks(stage_blocks),
            item.decoding_reads(),
        );
        Some(CubeStagedMatmulMicrokernel {
            plan: CubeStagedMatmulPlan {
                planned: Some(space.within(window, window)?),
                ..candidate.plan
            },
        })
    }

    /// As [`CubeStagedMatmulMicrokernel::contracted`].
    fn contracted(&self, item: &MatmulWorkItem) -> MatmulWorkItem {
        match (item.blocks, self.reads.decoded_stage()) {
            (None, None) => *item,
            (None, Some(read)) => item.read_as(read),
            (Some(_), Some(_)) => item.decoded(),
            (Some(_), None) => item
                .as_stored()
                .expect("a microkernel staging packed inputs as they lie reads them as stored"),
        }
    }

    /// As [`CubeStagedMatmulMicrokernel::summed`].
    fn summed(self, hw: &Hardware, item: &MatmulWorkItem) -> Option<Self> {
        let source = |input| self.fragment_source(item, input);
        let (Some(lhs), Some(rhs)) = (source(MatmulOperand::Lhs), source(MatmulOperand::Rhs))
        else {
            return Some(self);
        };
        Some(Self {
            plane: self.plane.opened_on(hw, item, lhs, rhs)?,
            ..self
        })
    }

    /// Whether it stages `operand`, an input.
    fn stages(&self, operand: MatmulOperand) -> bool {
        operand.staged_by(self.staged)
    }

    /// As [`CubeStagedMatmulMicrokernel::stage`].
    fn stage(&self, cube_space: &MatmulCubeSpace) -> MatmulStage {
        let walked = cube_space.dimensions_kind.walked();
        let mut enclosing = cube_space.space.clone();
        for level in self.tiling_in(cube_space.roles()).build() {
            let tile = level.child(&enclosing);
            if level.coverage() == Coverage::Walk && level.tile(walked).is_some() {
                let dimensions = cube_space.dimensions_kind.stage_dimensions();
                return MatmulStage::new(tile, dimensions);
            }
            enclosing = tile;
        }
        unreachable!("a staged cube's tiling walks `K`")
    }

    /// As [`CubeStagedMatmulMicrokernel::launch_tiling_in`].
    fn launch_tiling_in(&self, roles: usize) -> Levels {
        self.tiling_in(roles).filled_by(self.fill.filling_planes)
    }

    /// As [`CubeStagedMatmulMicrokernel::tiling_in`].
    fn tiling_in(&self, roles: usize) -> Levels {
        let walked = self.walked();
        let tiling = match (self.depth, roles > 1) {
            (CubeStagedDepth::Steps, false) => self.plane.statement().tiling,
            (CubeStagedDepth::ScaleBlocks(blocks), false) => {
                self.plane.tiling_over((KB, blocks.get()))
            }
            (CubeStagedDepth::Steps, true) => self.plane.tiling_in_cells(&[]),
            (CubeStagedDepth::ScaleBlocks(blocks), true) => {
                self.plane.tiling_in_cells(&[(KB, blocks.get())])
            }
        };
        let mut planes = self.planes.counts_in(roles, self.plane.dimensions());
        if self.planes_along_k.get() > 1 {
            planes.push((walked, self.planes_along_k.get()));
        }
        let tiling = match self.plane.instruction().planes() {
            1 => tiling.planes(&planes),
            group => tiling.plane_groups(group, &planes),
        };
        tiling.walk_every(&[walked])
    }

    /// As [`CubeStagedMatmulMicrokernel::bounces_masked_output`].
    fn bounces_masked_output(&self) -> bool {
        self.plane.cost().bounced_cell.is_some() && self.store == CubeStagedStore::Fragments
    }

    /// As [`CubeStagedMatmulMicrokernel::contraction_fill`].
    fn contraction_fill(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> MoveFill {
        let fill = self.stage_fill(item, stage);
        match (fill, self.fragment_decoded(item)) {
            (MoveFill::Decoded { .. }, _) | (_, None) => fill,
            (_, Some(packing)) => MoveFill::Decoded {
                value_bits: packing.value_bits(),
            },
        }
    }

    /// As [`CubeStagedMatmulMicrokernel::stage_engine`].
    fn stage_engine(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> CopyEngine {
        StagedOperand::stage_engine(&self.staged_operands(item, stage, item.packings()))
    }

    /// As [`CubeStagedMatmulMicrokernel::estimated_ring`].
    fn estimated_ring(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> RingShape {
        let room = self
            .room
            .expect("an estimated microkernel should be resolved, as a prepared one is");
        room.layout(
            self.pipelining,
            self.ring_fill(item, item.packings(), stage),
        )
    }

    /// As [`Microkernel::admits`] for [`CubeStagedMatmulMicrokernel`].
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        match item.blocks {
            None => MatmulCubeSpace::admits(item),
            Some(_) => Self::block(item)
                .map(|_| ())
                .ok_or(CubeStagedMatmulMicrokernel::UNGROUPED_K),
        }
    }

    /// The packed inputs' scale block along `K`: a stage holds whole ones of each. `None` where a
    /// packed input's scales do not group `K`, or two packed inputs group it differently.
    fn block(item: &MatmulWorkItem) -> Option<usize> {
        let space = item.blocks?;
        let mut blocks = MatmulOperand::INPUTS
            .into_iter()
            .filter(|&operand| space.packings.get(operand).is_some())
            .map(|operand| {
                let packed = space.operand(operand);
                match packed.scaled_along() {
                    Some(dimension) if dimension == K => packed.grouping(K, space.k),
                    _ => None,
                }
            });
        let block = blocks.next()??;
        blocks.all(|other| other == Some(block)).then_some(block)
    }

    /// How its planes reach its output: each its own tile, or merged along `K`.
    fn drain(&self) -> CubeStagedDrain {
        match self.planes_along_k.get() {
            1 => CubeStagedDrain::EachPlane,
            _ => CubeStagedDrain::Merged {
                along: self.walked(),
                planes: self.planes_along_k,
            },
        }
    }

    /// The dimension its walk contracts a stage at a time, which planes along `K` split: `KB` for
    /// a stage of scale blocks, its planes' own otherwise.
    fn walked(&self) -> Dimension {
        match self.depth {
            CubeStagedDepth::Steps => self.plane.walked(),
            CubeStagedDepth::ScaleBlocks(_) => KB,
        }
    }

    /// The fragment source the kernel opens its sum over. A decoded input holds its
    /// stage element. For packed codes staged as stored, the bound scales decide the
    /// source during expansion.
    fn fragment_source(
        &self,
        item: &MatmulWorkItem,
        input: MatmulOperand,
    ) -> Option<FragmentSource> {
        let element = item.elements.get(input);
        let packed = item
            .blocks
            .is_some_and(|blocks| blocks.packings.get(input).is_some());
        match self.reads.get(input).staged() {
            Some(read) if packed || read != element => Some(FragmentSource::Values(read)),
            _ if packed => None,
            _ if self.fill.engine == CopyEngine::Tma => Some(FragmentSource::Landed(element)),
            _ => Some(FragmentSource::Values(element)),
        }
    }

    /// How many times `operand`, an input, is read from global memory where a stage of it is read
    /// `staged` times: once by each plane contracting it where it is not staged.
    fn readers(&self, operand: MatmulOperand, staged: u64) -> u64 {
        let planes = match operand {
            MatmulOperand::Lhs => self.planes.along_n.get(),
            _ => self.planes.along_m.get(),
        };
        match self.stages(operand) {
            true => staged,
            false => planes as u64,
        }
    }

    /// Whether its planes read the input it does not stage where that input lies: not a packed one,
    /// which only a fill decodes, nor any where the fragment API loads its fragments, off a pointer
    /// and a stride that an input in global memory, cut short by the problem's edge or stored in
    /// tiles, does not lie as. A fragment deeper than its instruction reads both inputs in lane
    /// runs, which require 16-bit contracted elements running along `K` on a target whose lane map
    /// covers the instruction and plane width. A microkernel staging both always does.
    fn reads_unstaged_where_it_lies(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
    ) -> Result<(), Decline> {
        if self.staged == StagedOperands::Both {
            return Ok(());
        }
        let decoded = |operand| {
            item.blocks
                .is_some_and(|blocks| blocks.packings.get(operand).is_some())
                || self.reads.get(operand) != MatmulRead::AsBound
        };
        let units_load = matches!(
            self.plane.instruction(),
            PlaneFragmentInstruction::Mma { .. }
        );
        let unstaged_ok = MatmulOperand::INPUTS
            .into_iter()
            .filter(|&operand| !self.stages(operand))
            .all(|operand| units_load && !decoded(operand));
        if !unstaged_ok {
            return Err(CubeStagedMatmulMicrokernel::UNSTAGED_UNREAD);
        }
        let deep = self.plane.grid().fragment_depth == PlaneFragmentDepth::Stage
            && self.plane.grid().depth.get() > 1;
        if !deep {
            return Ok(());
        }
        // An 8-bit input has no lane run on any device, so the inputs are blamed before the device.
        if !self.inputs_load_in_lane_runs(item) {
            return Err(CubeStagedMatmulMicrokernel::UNSTAGED_OFF_RUNS);
        }
        match self.plane.lane_run(hw) {
            Some(_) => Ok(()),
            None => Err(CubeStagedMatmulMicrokernel::NO_LANE_RUNS),
        }
    }

    /// Whether both inputs of `item` run along `K` and contract as 16-bit elements (including a
    /// packed rhs decoded into 16-bit fragments as it loads), as lane runs require.
    fn inputs_load_in_lane_runs(&self, item: &MatmulWorkItem) -> bool {
        let orders = self.plane.statement().orders;
        MatmulOperand::INPUTS.into_iter().all(|operand| {
            let along_k = orders.innermost(operand) == MatmulDim::K;
            let sixteen_bits = (operand == MatmulOperand::Rhs && self.plane.decodes_packed_rhs())
                || self
                    .reads
                    .get(operand)
                    .staged()
                    .unwrap_or(item.elements.get(operand))
                    .size_bits()
                    == 16;
            along_k && sixteen_bits
        })
    }

    /// Planes one cube holds that contract: its layout along `m` and `n` times the planes along
    /// `K`, each a group of the planes its instruction spans.
    fn contracting_planes(&self) -> usize {
        self.planes.count() * self.planes_along_k.get() * self.plane.instruction().planes()
    }

    /// The storage a stage lands in when `engine` copies it line by line, with the layout it
    /// copies it in.
    fn copied_stage_storage(
        &self,
        engine: CopyEngine,
        stage: &MatmulStage,
    ) -> (StageStorage, StageLayout) {
        let storage = self.plane.stage_storage(self.stage_layout, engine, stage);
        (storage, self.stage_layout)
    }

    /// The operands one stage `stage` holds of `item`, `packings` its packed inputs as stated,
    /// each moved by the engine its fill takes ([`CubeStagedFill::engine_of`]), keeping
    /// [`CopyEngine::Units`] for gathered sources.
    fn staged_operands(
        &self,
        item: &MatmulWorkItem,
        stage: &MatmulStage,
        packings: MatmulOperands<Option<Packing>>,
    ) -> Vec<StagedOperand> {
        let operands = stage.operands(
            self.staged,
            item.elements,
            self.plane.statement().orders,
            self.reads,
            packings,
        );
        MatmulOperand::staged(self.staged)
            .zip(operands)
            .map(|(id, operand)| {
                let source = item.sources.get(id);
                let engine = match source {
                    OperandSource::Direct => self.fill.engine_of(operand.fill),
                    OperandSource::Gathered => CopyEngine::Units,
                };
                operand.from_source(source).filled_by(engine)
            })
            .collect()
    }

    /// What its fill computes on `item`'s inputs on their way into `stage`, their costliest
    /// ([`StagedOperand::stage_fill`]).
    fn stage_fill(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> MoveFill {
        StagedOperand::stage_fill(&self.staged_operands(item, stage, item.packings()))
    }

    /// The packed rhs of `item` it stages as stored and its planes decode as they load its
    /// fragments.
    fn fragment_decoded(&self, item: &MatmulWorkItem) -> Option<Packing> {
        let packing = item.packings().rhs?;
        let as_stored = self.stages(MatmulOperand::Rhs) && self.reads.rhs.staged().is_none();
        (as_stored && self.plane.decodes_packed_rhs()).then_some(packing)
    }

    /// Bytes its stages hold of `values` values of `input`, an input of `item`: none where it does
    /// not stage it; at the element its fill decodes them into where it does, without their
    /// scales; a packed input's words and block scales where it stages them as they are stored, a
    /// float one's values as bound.
    fn stage_bytes(&self, item: &MatmulWorkItem, input: MatmulOperand, values: u64) -> u64 {
        if !self.stages(input) {
            return 0;
        }
        match (self.reads.get(input).staged(), item.packings().get(input)) {
            (Some(decoded), _) => values * decoded.size() as u64,
            (None, Some(packing)) => packing.bytes(values as usize) as u64,
            (None, None) => values * item.elements.get(input).size() as u64,
        }
    }

    /// Bytes of shared memory one cube placed in `placed` holds on `hw`, and the room its ring is
    /// laid out in: the stage's bytes, and the device's shared memory less what the cube holds
    /// beside the stages while they are live. The cube holds its ring's stages of the operands it
    /// stages, laid out as `storage`, with the words of block scales a block-scaled instruction's
    /// stages keep beside them; the `window` each contracting plane's fragments bounce through;
    /// where its planes merge along `K`, the accumulator over the box, one sum a cell; where the
    /// TMA engine stores the box, the box it is drained into; and what its routine holds beside
    /// the stages (rounded up to 16-byte stage alignment). The windows and the accumulator open
    /// where `placed` says. The box is opened before the walk, so it sits beside the stages,
    /// except beside planes set aside to fill, which open it once the walk has freed the ring.
    fn shared_memory_of(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        placed: &CubeStagedBox,
        storage: &StageStorage,
        window: Scratch,
    ) -> CubeStagedSharedMemory {
        let (stage, planes) = (&placed.stage, placed.contracting_planes);
        let orders = self.plane.statement().orders;
        let accumulator = match self.drain() {
            CubeStagedDrain::EachPlane => 0,
            CubeStagedDrain::Merged { planes, .. } => {
                planes.get()
                    * stage.operand_space(MatmulOperand::Out, orders).cells()
                    * item.sum.size()
            }
        };
        let windows = planes * self.plane.scratch_bytes(item, window);
        let scales = self.scale_bytes(item, stage);
        let stored = self
            .store
            .box_bytes(stage, item.elements.get(MatmulOperand::Out).size());
        let stage_bytes = stage.bytes(
            hw,
            self.staged,
            item,
            storage,
            orders,
            self.reads,
            packings,
            |fill| self.fill.engine_of(fill),
        ) + scales;
        let drained = windows + accumulator;
        // The box planes set aside to fill drain into opens once the walk has freed its stages;
        // otherwise it sits beside them.
        let box_beside = match self.fill.filling_planes > 0 {
            true => 0,
            false => stored,
        };
        // The windows and the accumulator open once the walk has freed its stages, and take
        // their bytes (`CubeStagedMatmulResolved::drain_sum`, `cube_staged_microkernel`), or open beside
        // them where the routine keeps the stages live.
        let neighbours = placed.neighbours;
        let drained_beside = match neighbours.windows {
            CubeStagedWindowPlacement::InFreedStages => 0,
            CubeStagedWindowPlacement::BesideStages => drained,
        };
        let routine_bytes = neighbours
            .routine_bytes
            .next_multiple_of(STAGE_ALIGNMENT_BYTES);
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw
                .shared_memory_budget()
                .saturating_sub(box_beside + drained_beside + routine_bytes),
        };
        let fill = self.ring_fill(item, packings, stage);
        let stages = RingLayout::new(room, self.pipelining, fill).bytes();
        let live = match neighbours.windows {
            CubeStagedWindowPlacement::InFreedStages => stages.max(drained),
            CubeStagedWindowPlacement::BesideStages => stages + drained,
        };
        let held = match self.fill.filling_planes > 0 {
            true => live.max(stored),
            false => live + stored,
        };
        CubeStagedSharedMemory {
            bytes: held + routine_bytes,
            room,
        }
    }

    /// Bytes one stage's block scales take beside its values, where its planes read the packed
    /// inputs as stored (the block-scaled instruction, or fragments that decode as they load):
    /// a scale a row of each packed input and a block of `K`, at its scale dtype's byte size.
    /// Beside a box the TMA engine lands, each operand's box may also sit up to its alignment past
    /// the scale words staged before it. None where the fill decodes the packed inputs into the
    /// stages.
    fn scale_bytes(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> usize {
        let Some(blocks) = item.blocks else {
            return 0;
        };
        if self.reads.decoded_stage().is_some() {
            return 0;
        }
        let dimensions = stage.dimensions();
        let scales: usize = MatmulOperand::INPUTS
            .into_iter()
            .filter_map(|operand| {
                let packing = blocks.packings.get(operand)?;
                let rows: usize = operand
                    .dims()
                    .into_iter()
                    .filter(|&dim| dim != MatmulDim::K)
                    .map(|dim| stage.extent(dimensions.of(dim)))
                    .sum();
                let rows = rows * stage.roles_of(operand);
                Some(rows * stage.extent(KB) * packing.block_scale_bytes())
            })
            .sum();
        let landing = match self.fill.engine {
            CopyEngine::Tma => 2 * CopyEngine::TMA_STAGE_ALIGNMENT,
            CopyEngine::Units | CopyEngine::AsyncCopy | CopyEngine::LoadMatrix => 0,
        };
        scales + landing
    }

    /// What the units hold of a stage of `stage` for `item` between its fill's loads and its
    /// stores, by which the tile lays out its ring ([`StagedOperand::ring_fill`]): nothing where
    /// planes are set aside to fill it. `packings` are the packed inputs as stated, which a
    /// decoded `item` no longer carries.
    fn ring_fill(
        &self,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        stage: &MatmulStage,
    ) -> RingFill {
        let operands = self.staged_operands(item, stage, packings);
        match self.fill.filling_planes {
            0 => StagedOperand::ring_fill(&operands),
            _ => RingFill::Unheld,
        }
    }

    /// As [`MatmulMicrokernel::statement`] for [`CubeStagedMatmulMicrokernel`].
    fn statement(&self) -> MatmulStatement {
        let instruction = self.plane.instruction();
        let block_scales = match instruction.form() {
            Some(form) if instruction.scale_word_is_a_step(form) => BlockScales::Words,
            Some(_) | None => BlockScales::Fields,
        };
        let plane = self.plane.statement();
        MatmulStatement {
            fill_engine: self.fill.engine,
            block_scales,
            outer_scale: plane.outer_scale,
            planned_space: self.planned,
            decoded_stage: self.reads.decoded_stage(),
            ..MatmulStatement::new(self.tiling_in(1), plane.orders)
        }
    }

    /// As [`MatmulMicrokernel::output_write`] for [`CubeStagedMatmulMicrokernel`].
    fn output_write(&self, out: MatmulLayout) -> MatmulOutputWrite {
        match (self.store, self.plane.output_write(out)) {
            (CubeStagedStore::Fragments, MatmulOutputWrite::Masked) => MatmulOutputWrite::Masked,
            _ => MatmulOutputWrite::Direct,
        }
    }
}

/// Its planes' microkernel, and the scale blocks a stage holds where it holds them.
impl core::fmt::Display for CubeStagedMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.plan.fmt(f)
    }
}

impl core::fmt::Display for CubeStagedMatmulPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.plane.fmt(f)?;
        match self.depth {
            CubeStagedDepth::Steps => Ok(()),
            CubeStagedDepth::ScaleBlocks(blocks) => write!(f, " blocks={blocks}"),
        }
    }
}

impl MatmulMicrokernel for CubeStagedMatmulMicrokernel {
    /// Its tiling is the levels inside one cube's box, which a routine places the cubes around:
    /// the plane's own, distributed over the cube's planes along its rows and columns and, where
    /// they split it, the contraction, walked through all of it a stage at a time. Every box and
    /// stage it gives is the cube's, whatever its fill turns out to set aside.
    ///
    /// A stage of scale blocks walks `KB`, its planes' steps inside each block
    /// (`PlaneFragmentMatmulMicrokernel::tiling_over`), and its planes split `KB`.
    ///
    /// An instruction several planes issue together, a plane group MMA's, distributes the box over
    /// groups of them instead: the layout counts groups.
    ///
    /// Its orders are its planes': they read the rhs's tiles out of its stages. A packed input's
    /// block scales are read as their words where its planes' instruction is block-scaled and
    /// takes a word of them as its scale register: the word's blocks are one step of it, NVFP4's
    /// four of sixteen under a step of 64. As fields otherwise, each read and narrowed as the
    /// planes load it, kept beside the values: MXFP8's word of four `ue8m0` scales covers four of
    /// its steps of 32. Its outer scale is its planes', its decoded stage [`Self::decoded`].
    fn statement(&self) -> MatmulStatement {
        self.plan.statement()
    }

    /// Its planes', where they store their fragments into the output themselves.
    fn output_write(&self, out: MatmulLayout) -> MatmulOutputWrite {
        self.plan.output_write(out)
    }
}

/// [`Microkernel::vectorize`] of a cube microkernel planned as `plan`.
fn require_vectors(
    plan: &CubeStagedMatmulPlan,
    cube_space: &MatmulCubeSpace,
    vectorization: &mut Vectorization<MatmulOperand>,
) {
    let stage = plan.stage(cube_space);
    let orders = plan.plane.statement().orders;
    let requirements = stage
        .runs(plan.staged, orders)
        .chain(plan.fill.vector_requirements())
        .chain(plan.store.vector_requirements());
    for requirement in requirements {
        vectorization.require(requirement);
    }
    let innermost = orders.innermost(MatmulOperand::Out);
    vectorization.require(VectorRequirement::Access {
        operand: MatmulOperand::Out,
        elements: cube_space.leaf.extent(MatmulDimensions::MNK.of(innermost)),
    });
    // A plane drains its tile, into the output or into its slot, in lines as wide as the tile
    // writes it: a leaf's run where its sum bounces through shared memory, the lines its
    // units hold where they write their cells out of their registers.
    let lines = match innermost {
        MatmulDim::N => MatrixLayout::RowMajor,
        MatmulDim::M | MatmulDim::K => MatrixLayout::ColMajor,
    };
    vectorization.require(
        plan.plane
            .cost()
            .line_requirement(MatmulOperand::Out, lines),
    );
    plan.plane.vectorize(&(), vectorization);
}

/// [`Microkernel::estimate`] of a cube microkernel planned as `plan`.
fn estimate_into(
    plan: &CubeStagedMatmulPlan,
    item: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    planes: CubePlanes,
    estimate: &mut KernelEstimate,
) {
    match cube_space.dimensions_kind {
        MatmulDimensionsKind::Plain => estimate_plain(plan, item, cube_space, planes, estimate),
        MatmulDimensionsKind::BlockSplit => {
            estimate_in_blocks(plan, item, cube_space, planes, estimate)
        }
    }
}

/// As [`CubeStagedMatmulMicrokernel::count_shared`], over `plan`.
///
/// # Assumptions
///
/// - `item` is the item as stated, its packed inputs undecoded.
/// - Where `estimate.staging` is `Some`, its `engine` is already populated.
fn count_shared_traffic(
    plan: &CubeStagedMatmulPlan,
    item: &MatmulWorkItem,
    boxes: MatmulOperands<u64>,
    estimate: &mut KernelEstimate,
) {
    let Some(staging) = estimate.staging.as_mut() else {
        return;
    };
    let lhs = plan.stage_bytes(item, MatmulOperand::Lhs, boxes.lhs);
    let rhs = plan.stage_bytes(item, MatmulOperand::Rhs, boxes.rhs);
    let rhs_read = match plan.fragment_decoded(item) {
        Some(_) if staging.filled_by_units() => boxes.rhs * item.decoded_element().size() as u64,
        _ => rhs,
    };
    let along_m = plan.planes.along_m.get() as u64;
    let along_n = plan.planes.along_n.get() as u64;
    staging.shared_writes = lhs + rhs;
    staging.shared_reads = along_n * lhs + along_m * rhs_read;
}

/// [`estimate`](Microkernel::estimate) over a space on matmul's own dimensions.
fn estimate_plain(
    plan: &CubeStagedMatmulPlan,
    item: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    planes: CubePlanes,
    estimate: &mut KernelEstimate,
) {
    let extents = &cube_space.space;
    let stage = &plan.stage(cube_space);
    let out_run = match plan.drain() {
        CubeStagedDrain::EachPlane => plan.plane.tile_extent(N),
        CubeStagedDrain::Merged { .. } => extents.extent(N),
    };
    let mut staging = MatmulStagingCount {
        engine: plan.stage_engine(item, stage),
        fill: plan.contraction_fill(item, stage),
        ..MatmulStagingCount::new(
            &cube_space.space,
            stage,
            plan.plane.statement().orders,
            plan.estimated_ring(item, stage),
            out_run,
        )
    };
    // An input read where it lies is read by every plane that contracts it.
    staging.readers.lhs = plan.readers(MatmulOperand::Lhs, staging.readers.lhs);
    staging.readers.rhs = plan.readers(MatmulOperand::Rhs, staging.readers.rhs);
    estimate.staging = Some(staging.staging(item, &cube_space.space));
    count_shared_traffic(plan, item, staging.boxes(&cube_space.space), estimate);
    plan.plane.estimate(item, &(), planes, estimate);
    count_fill(plan, item, stage, planes, estimate);
}

/// [`estimate`](Microkernel::estimate) over the block-split space `cube_space`: its ring
/// staging whole scale blocks of `K` at a time, rows of each input contiguous along the whole
/// of the cube's run of `K` where it is bound innermost along it, along a stage otherwise; a
/// packed input read as stored. Each stage counts what its fill computes, and the shared
/// memory its planes read and write ([`CubeStagedMatmulMicrokernel::count_shared`]). Then its
/// planes' microkernel on the item they contract, and what its fill holds in registers.
///
/// # Assumptions
///
/// - As [`CubeStagedMatmulMicrokernel::estimated_ring`]'s.
fn estimate_in_blocks(
    plan: &CubeStagedMatmulPlan,
    item: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    planes: CubePlanes,
    estimate: &mut KernelEstimate,
) {
    let cube = &cube_space.space;
    let along = |dimensions: [Dimension; 2]| -> usize {
        dimensions
            .into_iter()
            .map(|dimension| cube.along(dimension))
            .product()
    };
    let (rows, columns, k) = (along([MB, MI]), along([NB, NI]), along([KB, KI]));
    let stage = &plan.stage(cube_space);
    let ring = plan.estimated_ring(item, stage);
    let stage_depth: usize = [KB, KI]
        .into_iter()
        .filter(|&dimension| stage.space().contains(dimension))
        .map(|dimension| stage.extent(dimension))
        .product();
    let size = |operand: MatmulOperand| item.elements.get(operand).size();
    let orders = plan.plane.statement().orders;
    // Elements an operand's reads run contiguously over the cube's walk: the whole of its run
    // of `K` where it is bound innermost along `K`, since its stages continue each other's
    // rows, one stage's extent otherwise.
    let run = |operand: MatmulOperand| match operand.innermost(orders.get(operand)) {
        MatmulDim::K => k,
        MatmulDim::M | MatmulDim::N => stage.walk_run(cube, operand, orders),
    };
    let operand_total = |operand: MatmulOperand, elements: usize| match item.packings().get(operand)
    {
        Some(packing) => packing.bytes(elements) as u64,
        None => (elements * size(operand)) as u64,
    };
    let totals = item.blocks.map(|blocks| MatmulOperands {
        lhs: operand_total(MatmulOperand::Lhs, blocks.m * blocks.k),
        rhs: operand_total(MatmulOperand::Rhs, blocks.k * blocks.n),
        out: operand_total(MatmulOperand::Out, blocks.m * blocks.n),
    });
    let input = |operand: MatmulOperand, extent: usize| {
        let (bytes, run_bytes) = match item.packings().get(operand) {
            Some(packing) => (
                packing.bytes(extent * k) as u64,
                packing.bytes(run(operand)),
            ),
            None => (
                (extent * k * size(operand)) as u64,
                run(operand) * size(operand),
            ),
        };
        GlobalStream {
            bytes,
            run_bytes,
            operand_bytes: totals.map(|t| t.get(operand)),
        }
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
            operand_bytes: totals.map(|t| t.out),
        }],
        // The stage spans every plane along `K`'s blocks already.
        stages: k.div_ceil(stage_depth) as u64,
        slot_count: ring.slot_count as u32,
        drain_atomics: 0,
        pipelining: plan.pipelining,
        engine: plan.stage_engine(item, stage),
        fill: plan.contraction_fill(item, stage),
    });
    let boxes = MatmulOperands {
        lhs: (rows * k) as u64,
        rhs: (columns * k) as u64,
        out: (rows * columns) as u64,
    };
    count_shared_traffic(plan, item, boxes, estimate);
    plan.plane
        .estimate(&plan.contracted(item), &(), planes, estimate);
    count_fill(plan, item, stage, planes, estimate);
}

/// Set `estimate`'s work to the registers one unit of `planes` holds at its peak: its plane's
/// accumulators and a step's fragments, beside what its fill holds of every block of `K` the
/// stage spans ([`StagedOperand::fill_registers`]). One stage in flight, the lines a fill has
/// issued are live beside the fragments, each decoded as it lands. More, and the units hold
/// the stages waiting behind the contracted one in registers, `n - 1` of them, each with the
/// address of each load, decoded all at once as each is stored, beside what they decode into.
/// An engine moving memory to memory holds nothing of the fill.
///
/// # Assumptions
///
/// - As [`CubeStagedMatmulMicrokernel::estimated_ring`]'s.
///
/// # Panics
///
/// Where the microkernel is not resolved.
fn count_fill(
    plan: &CubeStagedMatmulPlan,
    item: &MatmulWorkItem,
    stage: &MatmulStage,
    planes: CubePlanes,
    estimate: &mut KernelEstimate,
) {
    let Some(work) = estimate.work.as_mut() else {
        return;
    };
    let operands = plan.staged_operands(item, stage, item.packings());
    let fill = operands
        .iter()
        .map(|operand| operand.fill_registers(planes.count * planes.width))
        .fold(FillRegisters::default(), FillRegisters::beside)
        .over_blocks(stage.blocks());
    let accumulator = plan.plane.accumulator_registers(item, planes.width);
    let fragments = work.registers.saturating_sub(accumulator) as usize;
    let ring = plan.estimated_ring(item, stage);
    work.registers = accumulator + (fragments + fill.in_ring(ring)) as u32;
}

/// Alignment of a vectorized shared-memory stage array after a routine's smaller allocation.
const STAGE_ALIGNMENT_BYTES: usize = 16;

/// Why a cube does not run a plane group MMA its plane microkernel elected: what only the cube's
/// fill and drain decide, beside the device and product rules the plane microkernel checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CubeStagedWgmmaDecline {
    /// Its stages arrive by anything but the TMA engine, which alone lays the swizzled rows its
    /// descriptors read.
    Unlanded,
    /// No plane is set aside to fill its stages: the walk's slots would be released as each
    /// consume returns rather than once the MMAs reading them are done.
    NoFillingPlanes,
    /// Its planes merge their partials along `K` in shared memory, where a plane group MMA's sum
    /// drains straight into its output.
    Merged,
}

impl CubeStagedWgmmaDecline {
    /// Why a cube filled as `fill`, its planes reaching its output as `drain` says, cannot run a
    /// plane group MMA; `None` where it can.
    fn new(fill: &CubeStagedFill, drain: CubeStagedDrain) -> Option<Self> {
        if fill.engine != CopyEngine::Tma {
            return Some(Self::Unlanded);
        }
        if fill.filling_planes == 0 {
            return Some(Self::NoFillingPlanes);
        }
        match drain {
            CubeStagedDrain::EachPlane => None,
            CubeStagedDrain::Merged { .. } => Some(Self::Merged),
        }
    }
}

impl From<CubeStagedWgmmaDecline> for Decline {
    fn from(decline: CubeStagedWgmmaDecline) -> Self {
        let details = match decline {
            CubeStagedWgmmaDecline::Unlanded => {
                "a plane group MMA reads its stages as the TMA engine lands them"
            }
            CubeStagedWgmmaDecline::NoFillingPlanes => {
                "a plane group MMA needs planes of their own to fill its stages"
            }
            CubeStagedWgmmaDecline::Merged => {
                "a plane group MMA's sum drains straight into its output, which no merge of the planes' sums reaches"
            }
        };
        Decline::Unserved { why: details }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulBlocks, MatmulLayout, MatmulReading, MatmulRows};
    use cubecl::features::{MmaConfig, ScaledMmaConfig, WgmmaConfig, WgmmaElems};
    use cubecl::ir::FloatKind;
    use cubecl::tile::Instruction;
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::microkernel::OperandSource;

    /// The settings list each setting once on every device stub: a race never measures the same
    /// candidate twice, which merging the rings that differed only in where a waiting stage sat
    /// would otherwise do.
    #[test]
    fn the_settings_list_each_setting_once() {
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            let listed = CubeStagedMatmulMicrokernel::settings(&hw);
            for (index, settings) in listed.iter().enumerate() {
                assert!(
                    !listed[..index].contains(settings),
                    "{settings} is listed twice on {hw:?}"
                );
            }
        }
    }

    /// A cmma output laid in rows is stored by the fragments; one laid any other way is masked.
    #[test]
    fn a_cmma_output_is_masked_unless_laid_in_rows() {
        let f16 = ElemType::Float(FloatKind::F16);
        let shape = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f16,
            m: 16,
            n: 16,
            k: 16,
        };
        let hw = devices::offering_cmma(devices::bare_h100(), [shape]);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: f16,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let cube = CubeStagedMatmulMicrokernel::best(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .expect("the device offers the instruction");
        assert_eq!(
            cube.output_write(MatmulLayout::Row),
            MatmulOutputWrite::Direct
        );
        assert_eq!(
            cube.output_write(MatmulLayout::Col),
            MatmulOutputWrite::Masked
        );
        assert_eq!(
            cube.output_write(MatmulLayout::Strided),
            MatmulOutputWrite::Masked
        );
    }

    /// Rounded inputs name their TF32 stage type when the accumulator picks its instruction.
    #[test]
    fn only_rounded_f32_can_use_a_tf32_instruction() {
        let (f32, tf32) = (
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::TF32),
        );
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: tf32,
                b_type: tf32,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 8,
            }],
        );
        let item = |reading| MatmulWorkItem {
            elements: MatmulOperands::all(f32),
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let settings = CubeStagedMatmulMicrokernelSettings::DEFAULT;
        let rounded = item(MatmulReading::Rounded);
        let staged = CubeStagedMatmulMicrokernel::best(&hw, &rounded, &settings).unwrap();
        assert_eq!(staged.statement().decoded_stage, Some(tf32));
        assert_eq!(staged.plane().tile_instruction(), Instruction::Cmma);
        let exact =
            CubeStagedMatmulMicrokernel::best(&hw, &item(MatmulReading::AsStored), &settings);
        assert!(exact.is_err(), "{exact:?}");
    }

    /// The decoding fill requires a float partner even when the output is F16.
    #[test]
    fn decoded_inputs_are_admitted_only_beside_a_float_one() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let nvfp4 = nvfp4();
        let item = |lhs| decoding_nvfp4(lhs, f16, f32);
        let settings = CubeStagedMatmulMicrokernelSettings::DEFAULT;
        let one = CubeStagedMatmulMicrokernel::best(&hw, &item(None), &settings).unwrap();
        assert_eq!(one.statement().decoded_stage, Some(f16));
        let both = CubeStagedMatmulMicrokernel::best(&hw, &item(nvfp4), &settings);
        assert!(both.is_err(), "{both:?}");
    }

    /// A card with no block-scaled instruction lacks it however many steps the settings stage;
    /// one whose instructions take other formats does not serve these.
    #[test]
    fn a_packed_pair_on_a_card_without_its_instruction_names_the_instruction() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let refused = |hw: &Hardware| {
            let two_steps = CubeStagedMatmulMicrokernelSettings::DEFAULT.stage_steps(2);
            let pair = decoding_nvfp4(nvfp4(), f16, f32);
            CubeStagedMatmulMicrokernel::best(hw, &pair, &two_steps).err()
        };
        assert_eq!(
            refused(&offering_f16()),
            Some(CubeStagedMatmulMicrokernel::NO_BLOCK_SCALED_INSTRUCTION)
        );

        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let of_other_formats = devices::offering_scaled_mma(
            offering_f16(),
            [ScaledMmaConfig {
                a_type: e4m3,
                b_type: e4m3,
                cd_type: f32,
                scales_type: ElemType::Float(FloatKind::UE8M0),
                m: 16,
                n: 8,
                k: 32,
                scales_factor: 1,
            }],
        );
        let why = NO_BLOCK_SCALED_INSTRUCTION_WHY;
        assert_eq!(
            refused(&of_other_formats),
            Some(Decline::FormatUnserved { why })
        );
    }

    /// A card lacks an instruction for elements none of its own takes, and lacks nothing where
    /// one takes them.
    #[test]
    fn a_refusal_blames_the_card_only_for_elements_no_instruction_takes() {
        let (f16, f32, f64) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F64),
        );
        let wgmma = devices::offering_wgmma(
            devices::bare_h100(),
            [WgmmaConfig {
                elems: WgmmaElems {
                    a: f16,
                    b: f16,
                    cd: f32,
                },
                m: 64,
                n_granularity: 8,
                n_max: 256,
                k: 16,
            }],
        );
        let ungrouped = CubeStagedMatmulMicrokernelSettings::DEFAULT;
        let grouped = ungrouped.held_by(ComputeScope::MMA_PLANE_GROUP);
        let refused =
            |hw: &Hardware, settings: &CubeStagedMatmulMicrokernelSettings, element, sum| {
                let item = MatmulWorkItem {
                    elements: MatmulOperands::all(element),
                    sum,
                    blocks: None,
                    dimensions: MatmulDimensions::MNK,
                    ..decoding_nvfp4(None, f16, sum)
                };
                CubeStagedMatmulMicrokernel::emptied(hw, &item, settings, None)
            };

        for (hw, settings, why) in [
            (wgmma, grouped, NO_PLANE_GROUP_WHY),
            (offering_f16(), ungrouped, NO_FRAGMENT_WHY),
        ] {
            let lacking = refused(&hw, &settings, f64, f64);
            let offered = refused(&hw, &settings, f16, f32);
            assert_eq!(lacking, Decline::DeviceLacks { why });
            assert_eq!(offered, Decline::Unserved { why });
        }
    }

    /// A device whose deepest 16-bit instruction is deeper than an NVFP4 scale block, as RDNA's
    /// two WMMA calls deep are, still stages a decoded rhs: on the deepest instruction a block
    /// holds whole, since the stage is walked a block at a time.
    #[test]
    fn a_decoded_stage_takes_an_instruction_a_scale_block_holds_whole() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let shape = |k| MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f32,
            m: 16,
            n: 16,
            k,
        };
        let hw = devices::offering_cmma(devices::bare_h100(), [shape(16), shape(32)]);
        let item = decoding_nvfp4(None, f16, f32);
        let staged = CubeStagedMatmulMicrokernel::best(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        let [_, _, (_, k)] = staged.plane().instruction().shape();
        assert_eq!(k, 16);
    }

    /// An input its planes read where it lies moves nothing through shared memory: a cube staging
    /// only the rhs, four planes along `N`, counts the rhs's box written once and read by its one
    /// plane along `M`, and none of the lhs.
    #[test]
    fn an_input_read_where_it_lies_counts_no_shared_traffic() {
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let staged = CubeStagedMatmulMicrokernel::best(
            &offering_f16(),
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        let rhs_only = CubeStagedMatmulMicrokernel {
            plan: CubeStagedMatmulPlan {
                staged: StagedOperands::Rhs,
                planes: MatmulPlaneLayout::new(1, 4),
                ..staged.plan
            },
        };
        let mut estimate = staged_estimate();
        rhs_only.count_shared(&item, BOXES, &mut estimate);
        let staging = estimate.staging.unwrap();
        let rhs = BOXES.rhs * f16.size() as u64;
        assert_eq!(staging.shared_writes, rhs);
        assert_eq!(staging.shared_reads, rhs);
    }

    /// A packed input its fill decodes is held in its stages at the element it decodes into, not
    /// as its words: an NVFP4 rhs decoded to `f16` moves two bytes a value through shared memory.
    #[test]
    fn a_decoded_stage_counts_its_decoded_bytes() {
        let f16 = ElemType::Float(FloatKind::F16);
        let item = decoding_nvfp4(None, f16, ElemType::Float(FloatKind::F32));
        let staged = CubeStagedMatmulMicrokernel::best(
            &offering_f16(),
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!(staged.statement().decoded_stage, Some(f16));
        let mut estimate = staged_estimate();
        staged.count_shared(&item, BOXES, &mut estimate);
        let bytes = (BOXES.lhs + BOXES.rhs) * f16.size() as u64;
        assert_eq!(estimate.staging.unwrap().shared_writes, bytes);
    }

    /// Values of each operand one cube walks in the shared-traffic tests.
    const BOXES: MatmulOperands<u64> = MatmulOperands {
        lhs: 128 * 4096,
        rhs: 4096 * 256,
        out: 128 * 256,
    };

    /// An H100 offering the `16×16×16` instruction for `f16`, summed in `f32`.
    fn offering_f16() -> Hardware {
        let f16 = ElemType::Float(FloatKind::F16);
        devices::offering_cmma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// An estimate whose staging moves nothing through shared memory yet.
    fn staged_estimate() -> KernelEstimate {
        KernelEstimate {
            cubes: Some(1),
            cube: cubek_std::microkernel::CubeFootprint {
                units: 128,
                shared_memory: 0,
            },
            demand: None,
            staging: Some(cubek_std::microkernel::CubeStaging {
                operations: 0.0,
                reads: Vec::new(),
                writes: Vec::new(),
                stages: 1,
                slot_count: 1,
                drain_atomics: 0,
                shared_reads: 0,
                shared_writes: 0,
                pipelining: Pipelining::SINGLE,
                engine: CopyEngine::Units,
                fill: MoveFill::AsStored,
            }),
            work: None,
        }
    }

    fn nvfp4() -> Option<Packing> {
        Some(Packing {
            operand: Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4),
            scheme: tile_order::nvfp4_scheme(),
        })
    }

    /// A 512 by 4096 by 4096 product of an NVFP4 rhs, against `lhs` packed the same or float in
    /// `element`, summed in `sum`.
    fn decoding_nvfp4(lhs: Option<Packing>, element: ElemType, sum: ElemType) -> MatmulWorkItem {
        let rhs = nvfp4();
        let element_of = |packing: Option<Packing>| match packing {
            Some(_) => ElemType::Float(FloatKind::E2M1),
            None => element,
        };
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: element_of(lhs),
                rhs: element_of(rhs),
                out: element,
            },
            sum,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    lhs,
                    rhs,
                    out: None,
                },
                m: 512,
                n: 4096,
                k: 4096,
            }),
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Resolving with neighbour bytes leaves room for those bytes rounded up to 16-byte stage
    /// alignment.
    #[test]
    fn resolve_reserves_aligned_neighbour_bytes_beside_stages() {
        let hw = offering_f16();
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let settings = CubeStagedMatmulMicrokernelSettings::DEFAULT.pipelined(Pipelining::DOUBLE);
        let cube = CubeStagedMatmulMicrokernel::candidates(&hw, &item, &settings)
            .next()
            .expect("offering_f16 offers the default staged cube");
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            leaf: Space::new(&[(M, 16), (N, 16), (K, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::Plain,
        };
        let without = cube
            .resolve(
                &hw,
                &item,
                item.packings(),
                &cube_space,
                CubeStagedNeighbours::NONE,
            )
            .expect("the default cube resolves without neighbours");
        let with_bytes = cube
            .resolve(
                &hw,
                &item,
                item.packings(),
                &cube_space,
                CubeStagedNeighbours {
                    windows: CubeStagedWindowPlacement::InFreedStages,
                    routine_bytes: 4,
                },
            )
            .expect("the default cube resolves with neighbour bytes");
        assert_eq!(
            without.microkernel.room().unwrap().budget_bytes
                - with_bytes.microkernel.room().unwrap().budget_bytes,
            STAGE_ALIGNMENT_BYTES
        );
    }

    /// A cube whose planes merge along `K` resolves to no box the TMA engine stores: its kernel
    /// stores such a box by its fragments, so resolving declines it rather than the kernel.
    #[test]
    fn resolving_declines_planes_merging_along_k_into_a_box_the_engine_stores() {
        let hw = offering_f16();
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K,
        )
        .next()
        .expect("offering_f16 offers a cube split along K")
        .with_store(CubeStagedStore::Tma);
        assert!(matches!(cube.drain(), CubeStagedDrain::Merged { .. }));
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            leaf: Space::new(&[(M, 16), (N, 16), (K, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::Plain,
        };
        let resolved = cube.resolve(
            &hw,
            &item,
            item.packings(),
            &cube_space,
            CubeStagedNeighbours::NONE,
        );
        assert_eq!(
            resolved.unwrap_err(),
            Decline::from(CubeStagedBoxDecline::SplitAlongK)
        );
    }

    /// Planes running the `mma` intrinsics write their own cells, so a whole-grid scratch is
    /// declined there and a one-tile one resolves to none.
    #[test]
    fn a_whole_grid_scratch_is_declined_where_nothing_bounces() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let hw = devices::offering_mma(
            devices::bare_h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            leaf: Space::new(&[(M, 16), (N, 8), (K, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::Plain,
        };
        let resolve = |scratch| {
            CubeStagedMatmulMicrokernel::candidates(
                &hw,
                &item,
                &CubeStagedMatmulMicrokernelSettings {
                    scratch,
                    ..CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K
                },
            )
            .next()
            .expect("the device offers the instruction")
            .resolve(
                &hw,
                &item,
                item.packings(),
                &cube_space,
                CubeStagedNeighbours::NONE,
            )
            .map(|resolved| resolved.microkernel.scratch())
        };
        assert_eq!(resolve(Scratch::OneTile).unwrap(), Scratch::None);
        assert_eq!(
            resolve(Scratch::WholeGrid).unwrap_err(),
            CubeStagedMatmulMicrokernel::NOTHING_TO_BOUNCE
        );
    }

    /// Planes set aside to fill stages always yield `RingFill::Unheld`.
    #[test]
    fn filling_planes_yield_an_unheld_ring_fill() {
        let hw = offering_f16();
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let mut cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT.pipelined(Pipelining::DOUBLE),
        )
        .next()
        .expect("offering_f16 offers the default staged cube");
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            leaf: Space::new(&[(M, 16), (N, 16), (K, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::Plain,
        };
        let stage = cube.stage(&cube_space);
        assert_eq!(
            cube.plan.ring_fill(&item, item.packings(), &stage),
            RingFill::Copied
        );
        cube.plan.fill.filling_planes = 1;
        assert_eq!(
            cube.plan.ring_fill(&item, item.packings(), &stage),
            RingFill::Unheld
        );
    }

    /// Packed inputs staged as stored classify as `RingFill::Unheld` identically on the stated
    /// item (`elements.rhs == F32`) and on the contracted item (`elements.rhs == E2M1`).
    #[test]
    fn packed_as_stored_ring_fill_agrees_between_stated_and_contracted_items() {
        let hw = offering_f16();
        let f16 = ElemType::Float(FloatKind::F16);
        let contracted = decoding_nvfp4(None, f16, ElemType::Float(FloatKind::F32));
        let stated = MatmulWorkItem {
            elements: MatmulOperands {
                rhs: ElemType::Float(FloatKind::F32),
                ..contracted.elements
            },
            ..contracted
        };
        let cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &contracted,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT.pipelined(Pipelining::DOUBLE),
        )
        .next()
        .expect("offering_f16 offers a candidate");
        let as_stored = CubeStagedMatmulPlan {
            reads: MatmulOperands::AS_BOUND,
            ..cube.plan
        };
        let stage = MatmulStage::new(
            Space::new(&[(M, 16), (N, 16), (K, 32)]),
            crate::matmul::MatmulDimensions::MNK,
        );
        assert_eq!(
            as_stored.ring_fill(&contracted, contracted.packings(), &stage),
            RingFill::Unheld
        );
        assert_eq!(
            as_stored.ring_fill(&stated, stated.packings(), &stage),
            RingFill::Unheld
        );
    }

    /// Calling `estimated_ring` on an unresolved microkernel panics.
    #[test]
    #[should_panic(expected = "should be resolved")]
    fn estimated_ring_panics_when_unresolved() {
        let hw = offering_f16();
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .next()
        .expect("offering_f16 offers a candidate");
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            leaf: Space::new(&[(M, 16), (N, 16), (K, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::Plain,
        };
        let stage = cube.stage(&cube_space);
        cube.estimated_ring(&item, &stage);
    }

    /// `contraction_fill` reports `MoveFill::Decoded` when a packed rhs is staged as stored and
    /// decoded at the fragments, and keeps `stage_fill` when the fill already decodes or when
    /// the rhs is float.
    #[test]
    fn contraction_fill_reports_fragment_decoded_packed_rhs() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = offering_f16();
        let item = decoding_nvfp4(None, f16, f32);
        let stage = MatmulStage::new(
            Space::new(&[(M, 16), (N, 16), (K, 32)]),
            crate::matmul::MatmulDimensions::MNK,
        );
        let mut cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .next()
        .expect("a staged candidate exists");
        cube.plan.reads = MatmulOperands::AS_BOUND;
        cube.plan.plane = cube.plan.plane.with_blocks(item.blocks);
        assert_eq!(
            cube.contraction_fill(&item, &stage),
            MoveFill::Decoded { value_bits: 4 }
        );
    }

    /// `count_shared` counts a fragment-decoded packed rhs at the decoded element for unit-filled
    /// walks and at its stored words for engine-filled walks.
    #[test]
    fn count_shared_scales_fragment_decoded_rhs_only_when_filled_by_units() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = offering_f16();
        let item = decoding_nvfp4(None, f16, f32);
        let mut cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .next()
        .expect("a staged candidate exists");
        cube.plan.reads = MatmulOperands::AS_BOUND;
        cube.plan.plane = cube.plan.plane.with_blocks(item.blocks);
        let boxes = MatmulOperands {
            lhs: 16 * 64,
            rhs: 16 * 64,
            out: 16 * 16,
        };
        let mut unit_estimate = staged_estimate();
        cube.count_shared(&item, boxes, &mut unit_estimate);
        let unit_staging = unit_estimate.staging.expect("staged");

        let mut engine_estimate = staged_estimate();
        engine_estimate.staging.as_mut().expect("staged").engine = CopyEngine::Tma;
        cube.count_shared(&item, boxes, &mut engine_estimate);
        let engine_staging = engine_estimate.staging.expect("staged");

        assert_eq!(unit_staging.shared_writes, engine_staging.shared_writes);
        assert!(unit_staging.shared_reads > engine_staging.shared_reads);
    }

    #[test]
    fn a_packed_decoded_sink_drains_every_fragment_through_a_scratch() {
        use cubek_std::matmul_dimensions::{KB, KI, MI, NI};

        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = offering_f16();
        let item = MatmulWorkItem {
            destination: MatmulDestination::Sink,
            ..decoding_nvfp4(None, f16, f32)
        };
        let cube = CubeStagedMatmulMicrokernel::candidates(
            &hw,
            &item,
            &CubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .find(|candidate| candidate.decoded().is_some())
        .expect("offering_f16 offers a decoding staged candidate");
        let contracted = cube.contracted(&item);
        assert_eq!(contracted.destination, MatmulDestination::Sink);
        let cube_space = MatmulCubeSpace {
            space: Space::new(&[(MI, 64), (NI, 64), (KB, 8), (KI, 16)]),
            leaf: Space::new(&[(MI, 16), (NI, 16), (KI, 16)]),
            overhangs_output: false,
            batched: false,
            dimensions_kind: crate::matmul::MatmulDimensionsKind::BlockSplit,
        };
        let resolved = cube
            .resolve(
                &hw,
                &contracted,
                item.packings(),
                &cube_space,
                CubeStagedNeighbours::NONE,
            )
            .expect("cleanly tiled decoded packed sink resolves");
        assert_eq!(resolved.microkernel.scratch(), Scratch::OneTile);
    }

    /// A float work item over `elem` summed in `f32` with `lhs` and `rhs` laid out as given.
    fn float_work_item(elem: ElemType, lhs: MatmulLayout, rhs: MatmulLayout) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands::all(elem),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands {
                lhs,
                rhs,
                out: MatmulLayout::Row,
            },
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Stage-deep unstaged plans load both inputs in lane runs, which require `lhs` row-major and
    /// `rhs` col-major (both running along `K`); laying either input off `K` declines before
    /// expansion.
    #[test]
    fn stage_deep_unstaged_operands_require_layouts_running_along_k() {
        let hw = devices::rtx_pro_6000();
        let f16 = ElemType::Float(FloatKind::F16);
        let deep_unstaged =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 2), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        let along_k = float_work_item(f16, MatmulLayout::Row, MatmulLayout::Col);
        assert!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &along_k, &deep_unstaged)
                .next()
                .is_some(),
            "f16 with lhs=Row and rhs=Col should admit stage-deep unstaged candidates"
        );
        let rhs_row = float_work_item(f16, MatmulLayout::Row, MatmulLayout::Row);
        assert_eq!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &rhs_row, &deep_unstaged).count(),
            0,
            "rhs=Row does not run along K and must decline under stage-deep unstaged plans"
        );
        let lhs_col = float_work_item(f16, MatmulLayout::Col, MatmulLayout::Col);
        assert_eq!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &lhs_col, &deep_unstaged).count(),
            0,
            "lhs=Col does not run along K and must decline under stage-deep unstaged plans"
        );
    }

    /// A card that has lane runs is not blamed for an rhs that does not run along `K`.
    #[test]
    fn a_deep_unstaged_refusal_names_the_inputs() {
        let rhs_row = float_work_item(
            ElemType::Float(FloatKind::F16),
            MatmulLayout::Row,
            MatmulLayout::Row,
        );
        let deep_unstaged =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 2), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        assert_eq!(
            CubeStagedMatmulMicrokernel::best(&devices::rtx_pro_6000(), &rhs_row, &deep_unstaged),
            Err(CubeStagedMatmulMicrokernel::UNSTAGED_OFF_RUNS)
        );
    }

    /// Stage-deep unstaged plans require 16-bit elements for lane runs; 8-bit operands decline.
    #[test]
    fn stage_deep_unstaged_operands_require_sixteen_bit_elements() {
        let hw = devices::rtx_pro_6000();
        let deep_unstaged =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 2), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        let f16_item = float_work_item(
            ElemType::Float(FloatKind::F16),
            MatmulLayout::Row,
            MatmulLayout::Col,
        );
        assert!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &f16_item, &deep_unstaged)
                .next()
                .is_some()
        );
        let e4m3_item = float_work_item(
            ElemType::Float(FloatKind::E4M3),
            MatmulLayout::Row,
            MatmulLayout::Col,
        );
        assert_eq!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &e4m3_item, &deep_unstaged).count(),
            0
        );
    }

    /// Stage-deep unstaged plans require a target whose lane map covers the instruction and plane
    /// width; targets without one decline.
    #[test]
    fn stage_deep_unstaged_operands_require_target_lane_map() {
        let deep_unstaged =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 2), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        let f16_item = float_work_item(
            ElemType::Float(FloatKind::F16),
            MatmulLayout::Row,
            MatmulLayout::Col,
        );
        assert!(
            CubeStagedMatmulMicrokernel::candidates(
                &devices::rtx_pro_6000(),
                &f16_item,
                &deep_unstaged
            )
            .next()
            .is_some()
        );
        assert_eq!(
            CubeStagedMatmulMicrokernel::candidates(
                &devices::cdna_wave64(),
                &f16_item,
                &deep_unstaged
            )
            .count(),
            0
        );
    }

    /// At `depth == 1`, unstaged plans load one instruction at a time without lane runs, so layouts
    /// not running along `K` and 8-bit operands are still admitted.
    #[test]
    fn single_step_unstaged_operands_do_not_require_lane_runs() {
        let hw = devices::rtx_pro_6000();
        let single_step_unstaged =
            CubeStagedMatmulMicrokernelSettings::stored((2, 2, 1), (2, 2), Pipelining::SINGLE)
                .staging(StagedOperands::Rhs);
        let rhs_row = float_work_item(
            ElemType::Float(FloatKind::F16),
            MatmulLayout::Row,
            MatmulLayout::Row,
        );
        assert!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &rhs_row, &single_step_unstaged)
                .next()
                .is_some()
        );
        let e4m3_item = float_work_item(
            ElemType::Float(FloatKind::E4M3),
            MatmulLayout::Row,
            MatmulLayout::Col,
        );
        assert!(
            CubeStagedMatmulMicrokernel::candidates(&hw, &e4m3_item, &single_step_unstaged)
                .next()
                .is_some()
        );
    }
}
