use super::base::{CubeStagedDrain, CubeStagedMatmulMicrokernel};
use crate::matmul::cube::CubeStagedStore;
use crate::matmul::plane::{PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong, PlaneStep};
use crate::matmul::{MatmulOperands, MatmulRead};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{
    OpenedDestination, OpenedDestinationExpand, ServedDestination, ServedDestinationExpand,
};
use cubecl::tile::ops::matmul::Side;
use cubecl::tile::stage::{
    AsyncStage, AsyncStageExpand, OperandPair, Pipelining, RingRoom, Role, StagedOperands,
    StepContractor, StepContractorExpand,
};
use cubecl::tile::{
    Dimension, Instruction, Region, Scratch, Semiring, StageStorage, Stages, Tile, Walk,
};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube microkernel as its kernel runs it: the decisions resolving it against its box settled,
/// its ring's room counted ([`CubeStagedMatmulResolution`](super::CubeStagedMatmulResolution)).
/// Each plane runs the plane microkernel it holds on its tile of every stage.
///
/// # Assumptions
///
/// - Its room counts each slot at no fewer bytes than its stages declare and gives the ring no
///   more shared memory than the cube leaves it beside what it holds while the stages are live,
///   as resolving counted it.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedMatmulResolved {
    /// What each plane runs on its tile of a stage.
    #[cube(comptime)]
    plane: PlaneFragmentMatmulMicrokernel,
    #[cube(comptime)]
    drain: CubeStagedDrain,
    #[cube(comptime)]
    filling_planes: usize,
    /// Stages in flight while its planes contract one, that one included.
    #[cube(comptime)]
    pipelining: Pipelining,
    #[cube(comptime)]
    scratch: Scratch,
    /// The inputs its stages hold, the other read where it lies.
    #[cube(comptime)]
    staged: StagedOperands,
    #[cube(comptime)]
    store: CubeStagedStore,
    /// How the planes read each operand: as bound, or dequantized at the element they contract,
    /// which a stage the fill decodes holds too.
    #[cube(comptime)]
    reads: MatmulOperands<MatmulRead>,
    /// The room its ring is laid out in, as its kernel selection counted the cube's shared memory
    /// in it.
    #[cube(comptime)]
    room: RingRoom,
}

impl CubeStagedMatmulResolved {
    /// How its planes reach its output once the walk ends.
    pub fn drain(&self) -> CubeStagedDrain {
        self.drain
    }
}

#[cube]
impl CubeStagedMatmulResolved {
    /// One cube's box of the output, `c = a · b` over `run`, its run of `K`: the cube stages the
    /// operands its walk does a step of `K` at a time and every plane contracts its tile out of
    /// each stage with the plane microkernel. `storage` is how the stages hold their cells. The
    /// operands' scales ride `a` and `b`, the stages keeping words of block scales beside the
    /// values; the ones above such words, which the instruction cannot take, leave for the sum and
    /// are applied once, as it is written ([`Tile::factor`]).
    ///
    /// The cube's result is handed to `dest` at `cube` wherever it ends: each plane's fragments
    /// ([`CubeStagedStore::Fragments`]); a box in shared memory laid as the output's, which the
    /// planes drain into and the whole cube, filling planes too, hands over, a storing
    /// destination bulk-storing it ([`CubeStagedStore::Tma`]), the box taking the ring's bytes
    /// beside planes set aside to fill; or, splitting `K`, a slot in shared memory for each
    /// plane, which it replaces with its partial, the cube adding the slots as it hands the sum
    /// over once it has synchronized ([`CubeStagedDrain::Merged`]), opened once the walk has
    /// freed the ring, in its bytes.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
    /// - A cube barrier comes between this call's last read of the shared memory it opens after
    ///   the walk (the slots its planes merge in, the windows its fragments bounce through, the box
    ///   the TMA engine stores) and the next write into that memory, such as the next box's first
    ///   stage fill.
    /// - Under [`CubeStagedDrain::Merged`], every unit lies in exactly one plane of `run`'s
    ///   stage, and the planes' coordinates along the split dimension are distinct and in
    ///   `0..planes`.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's box at `cube` once, every unit of the cube taking part.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] storage: StageStorage,
    ) {
        let walk = comptime!(CubeStagedMatmulResolved {
            plane: self.plane,
            drain: self.drain,
            filling_planes: self.filling_planes,
            pipelining: self.pipelining,
            scratch: self.scratch,
            staged: self.staged,
            store: self.store,
            reads: self.reads,
            room: self.room,
        });
        CubeStagedMatmulResolved::matmul_box::<EA, D>(run, a, b, dest, cube, walk, storage)
    }

    /// `sum += a · b` over `run`, a run of `K` of the box `sum` covers, whose sum is already open:
    /// every plane fills the stages a step of `K` at a time and contracts its tile out of each with
    /// the plane microkernel, and nothing drains.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run` and `storage`.
    ///
    /// # Guarantees
    ///
    /// - The ring's stages are freed when it returns.
    pub fn matmul_sum(
        &self,
        run: Walk,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] storage: StageStorage,
    ) {
        let walk = comptime!(CubeStagedMatmulResolved {
            plane: self.plane,
            drain: self.drain,
            filling_planes: self.filling_planes,
            pipelining: self.pipelining,
            scratch: self.scratch,
            staged: self.staged,
            store: self.store,
            reads: self.reads,
            room: self.room,
        });
        CubeStagedMatmulResolved::sum_walk(run, sum, a, b, walk, storage)
    }
}

#[cube]
impl CubeStagedMatmulResolved {
    /// A zeroed sum over `over`'s box, its planes reading `a` and `b` as `walk` says: opened on
    /// the factor the instruction's rows lie along first, which fills its `A`, in the instruction
    /// the tile layer picks for them.
    pub(crate) fn open_sum<EA: Numeric>(
        over: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> Tile {
        let mut sum = match comptime!(walk.plane.grid().rows_along) {
            PlaneFragmentRowsAlong::M => over.accumulator::<EA>(a, b, Semiring::SumProd),
            PlaneFragmentRowsAlong::N => over.accumulator::<EA>(b, a, Semiring::SumProd),
        };

        sum.zero();
        sum
    }

    /// `input` as the walk's stages hold it: as it lies, its scales kept beside its values, where
    /// the fill copies the inputs as stored and the planes decode them as they load; as it is
    /// where the fill decodes it. A float input carries no scales and stages as before.
    pub(crate) fn as_staged(input: &Tile, #[comptime] walk: CubeStagedMatmulResolved) -> Tile {
        if walk.decoded().is_none() {
            input.scales_kept_beside()
        } else {
            input.clone()
        }
    }

    /// `sum`, walked, bouncing its fragments through the scratch `walk` holds as it drains. The
    /// scratch is opened once the walk has freed its stages, past a cube barrier, so it takes
    /// their bytes rather than its own.
    pub(crate) fn drain_sum(sum: Tile, #[comptime] walk: CubeStagedMatmulResolved) -> Tile {
        if walk.scratch != Scratch::None {
            sync_cube();
        }

        sum.with_scratch(walk.scratch)
    }

    /// The sum of `a · b` over `run`, opened over `over`, returned rather than drained: every
    /// plane fills the stages and contracts them, or planes set aside fill them while the rest
    /// contract.
    fn sum_planes<EA: Numeric>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) -> PlanesSum {
        if walk.filling_planes == 0 {
            Self::every_plane_fills::<EA>(run, a, b, over, walk, storage)
        } else {
            Self::planes_set_aside::<EA>(run, a, b, over, walk, storage)
        }
    }

    /// The sum of `a · b` over `run`, opened over `over`, every plane filling the stages and
    /// contracting them ([`matmul_sum`](Self::matmul_sum)).
    fn every_plane_fills<EA: Numeric>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) -> PlanesSum {
        let (a, a_scale) = a.factor();
        let (b, b_scale) = b.factor();
        let (a, b) = (Self::as_staged(&a, walk), Self::as_staged(&b, walk));
        let sum = Self::open_sum::<EA>(over, &a, &b, walk);

        Self::sum_walk(run, &sum, &a, &b, walk, storage);

        PlanesSum {
            sum: Self::drain_sum(sum, walk).mul(&a_scale).mul(&b_scale),
            role: Role::new_Compute(),
        }
    }

    /// The sum of `a · b` over `run`, opened over `over`, planes set aside to fill the stages:
    /// those walk the slots filling each a lap ahead and do nothing else, and the rest walk them
    /// contracting. The two meet only on each slot's barriers, which is why no fragment bounces
    /// there: a scratch's cube barriers are ones the filling planes never reach. The ring's own
    /// walk has every plane fill, so the contracting planes walk the slots themselves; a plane
    /// group MMA's stage is freed only once the reads it issued complete
    /// ([`Stages::consume_async`]).
    ///
    /// Under the TMA store the ring is freed and the whole cube meets on a cube barrier before
    /// the sum returns, so a box declared next takes the stages' bytes with no plane still
    /// reading them. Every plane opens the sum, so it outlives the walk; a filling plane never
    /// touches its own.
    fn planes_set_aside<EA: Numeric>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) -> PlanesSum {
        let (a, a_scale) = a.factor();
        let (b, b_scale) = b.factor();
        let (a, b) = (Self::as_staged(&a, walk), Self::as_staged(&b, walk));
        let sum = Self::open_sum::<EA>(over, &a, &b, walk);

        let mut stages = Stages::smem_factors(
            &run,
            &a,
            &b,
            walk.staged,
            walk.contracted(),
            storage,
            walk.pipelining,
            comptime!(Some(walk.room)),
            walk.decoded(),
        );

        // Both sets drive the same ring, so both count its laps alike: a stage a slot a lap, the
        // last lap short wherever the walk ends. Beside filling planes every stage in flight
        // waits in a slot of its own.
        let ring = stages.ring();
        let depth = comptime!(ring.slot_count);
        let total = run.total();
        let laps = total.div_ceil(depth);

        match stages.role() {
            Role::Fill => {
                for lap in 0..laps {
                    #[unroll]
                    for slot in 0..depth {
                        let index = lap * depth + slot;
                        if index < total {
                            stages.fill(slot, &run.region(index));
                        }
                    }
                }
            }
            Role::Compute => {
                let instruction = sum.sum_instruction();
                if comptime!(instruction == Instruction::Wgmma) {
                    let issue = PlaneGroupStages {
                        sum: sum.clone(),
                        walk,
                    };

                    stages.consume_async::<PlaneGroupStages>(&run, &issue);
                } else {
                    for lap in 0..laps {
                        #[unroll]
                        for slot in 0..depth {
                            let index = lap * depth + slot;
                            if index < total {
                                let stage = run.region(index);
                                let sum_stage = sum.at(&stage);
                                stages.consume(slot, &stage, |a_stage, b_stage| {
                                    Self::contract_stage(
                                        &stage, &sum_stage, a_stage, b_stage, walk,
                                    );
                                });
                            }
                        }
                    }
                }
            }
        }

        Self::free_ring_for_box(&stages, walk);

        PlanesSum {
            sum: sum.mul(&a_scale).mul(&b_scale),
            role: stages.role(),
        }
    }

    /// Under the TMA store, the ring freed and the cube met on a barrier, so the box declared next
    /// takes the stages' bytes with no plane still reading them.
    fn free_ring_for_box(stages: &Stages<OperandPair>, #[comptime] walk: CubeStagedMatmulResolved) {
        // One branch holding two statements: split out, the pair would name nothing of its own.
        if comptime!(walk.store == CubeStagedStore::Tma) {
            stages.free();
            sync_cube();
        }
    }

    /// `c = a · b` over `run`, its `planes` along `along` each contracting their slice of every
    /// step: every plane fills the stages, and once the walk has freed them each plane replaces
    /// its own slot in shared memory, opened in the stages' bytes, with its partial. The cube
    /// adds the slots as it hands their sum to `dest` at `cube`.
    #[allow(clippy::too_many_arguments)]
    fn merge_planes<EA: Numeric, D: ServedDestination>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] along: Dimension,
        #[comptime] planes: NonZeroUsize,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        let c = dest.tile().at(cube);
        let stage = run.region(0);
        let sum = Self::every_plane_fills::<EA>(run, a, b, &c, walk, storage);
        let accumulator = c.smem_slots_accumulation::<EA>(planes.get());
        // A unit lies in one plane of the stage, whose place along the split is its slot among
        // the writers.
        for plane in stage {
            accumulator.drain(&sum.sum, plane.coord(along));
        }
        accumulator.source().consumed_by::<D>(dest, cube);
    }

    /// `c = a · b` over `run`, drained into a box in shared memory laid as `c` and handed to
    /// `dest` at `cube`, which a storing destination over a tensor map bulk-stores: the box
    /// declared after the walk where planes are set aside to fill, so it takes the ring's bytes,
    /// before it otherwise.
    fn store_by_tma<EA: Numeric, D: ServedDestination>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        if walk.filling_planes > 0 {
            Self::stage_after_walk::<EA, D>(run, a, b, dest, cube, walk, storage)
        } else {
            Self::stage_before_walk::<EA, D>(run, a, b, dest, cube, walk, storage)
        }
    }

    fn stage_after_walk<EA: Numeric, D: ServedDestination>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        let c = dest.tile().at(cube);
        let sum = Self::sum_planes::<EA>(run, a, b, &c, walk, storage);
        let staged = c.smem_box();
        sum.drained_into(&staged);
        staged.consumed_by::<D>(dest, cube);
    }

    fn stage_before_walk<EA: Numeric, D: ServedDestination>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        let staged = dest.tile().at(cube).smem_box();
        Self::sum_planes::<EA>(run, a, b, &staged, walk, storage).drained_into(&staged);
        staged.consumed_by::<D>(dest, cube);
    }

    /// One stage contracted into `sum_stage`, the sum's window of it: every plane runs the plane
    /// microkernel on its window of `stage`, the cube's region of the stage, out of `a_stage` and
    /// `b_stage`, the stage's operands.
    fn contract_stage(
        stage: &Region,
        sum_stage: &Tile,
        a_stage: &Tile,
        b_stage: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let microkernel = comptime!(walk.plane);
        for plane in stage {
            microkernel.runtime().matmul(
                &plane,
                &sum_stage.at(&plane),
                &a_stage.at(&plane),
                &b_stage.at(&plane),
                None,
                walk.reads,
                walk.pipelining.fragments,
            );
        }
    }

    /// The body of [`matmul`](Self::matmul), its decisions `walk`.
    fn matmul_box<EA: Numeric, D: ServedDestination>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        let c = dest.tile().at(cube);

        match (walk.drain, walk.store) {
            (CubeStagedDrain::EachPlane, CubeStagedStore::Fragments) => {
                Self::sum_planes::<EA>(run, a, b, &c, walk, storage).consumed_by::<D>(dest, cube);
            }
            (CubeStagedDrain::EachPlane, CubeStagedStore::Tma) => {
                Self::store_by_tma::<EA, D>(run, a, b, dest, cube, walk, storage);
            }
            (CubeStagedDrain::Merged { along, planes }, CubeStagedStore::Fragments) => {
                Self::merge_planes::<EA, D>(run, a, b, dest, cube, along, planes, walk, storage);
            }
            (CubeStagedDrain::Merged { .. }, CubeStagedStore::Tma) => {
                comptime!(panic!(
                    "a resolved cube merging its planes along K stores by its fragments"
                ));
            }
        }
    }

    /// The body of [`matmul_sum`](Self::matmul_sum), its decisions `walk`.
    fn sum_walk(
        run: Walk,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) {
        let mut stages = Stages::smem_factors(
            &run,
            a,
            b,
            walk.staged,
            walk.contracted(),
            storage,
            walk.pipelining,
            comptime!(Some(walk.room)),
            walk.decoded(),
        );

        let contractor = CubeStagedStepContractor::new(sum, walk);
        stages.walk_steps::<CubeStagedStepContractor>(run, contractor);

        stages.free();
    }
}

impl CubeStagedMatmulResolved {
    /// `microkernel`, resolved, its ring laid out in `room`.
    pub(crate) fn new(microkernel: &CubeStagedMatmulMicrokernel, room: RingRoom) -> Self {
        Self {
            plane: *microkernel.plane(),
            drain: microkernel.drain(),
            filling_planes: microkernel.fill().filling_planes,
            pipelining: microkernel.pipelining(),
            scratch: microkernel.scratch(),
            staged: microkernel.staged(),
            store: microkernel.store(),
            reads: microkernel.reads(),
            room,
        }
    }

    /// The dimension the contraction sums its inputs along, which their stages are laid out by:
    /// its planes' `K`.
    fn contracted(&self) -> Dimension {
        self.plane.dimensions().k
    }

    /// The side of the product its stages do not hold, read where it lies.
    ///
    /// # Panics
    ///
    /// Where its stages hold both inputs: the walk contracts each stage whole there, and asks for
    /// no unstaged side.
    fn unstaged_side(&self) -> Side {
        match self.staged {
            StagedOperands::Lhs => Side::Rhs,
            StagedOperands::Rhs => Side::Lhs,
            StagedOperands::Both => {
                panic!("a walk staging both inputs contracts each stage whole")
            }
        }
    }

    /// The element the fill decodes its packed inputs into, which their stages hold: `None` where
    /// it stages every input as it lies.
    fn decoded(&self) -> Option<ElemType> {
        self.reads.lhs.staged().or(self.reads.rhs.staged())
    }
}

/// What a cube's planes contract of each stage of the walk ([`StepContractor`]): the stage
/// whole, each plane through the plane microkernel; or, where the stages hold one operand and
/// the other is read where it lies, each plane's steps of `K` one at a time, unrolled, so the
/// walk can load a step's unstaged factor into fragments a step ahead.
#[derive(CubeType)]
struct CubeStagedStepContractor {
    sum: Tile,
    #[cube(comptime)]
    walk: CubeStagedMatmulResolved,
}

#[cube]
impl CubeStagedStepContractor {
    fn new(sum: &Tile, #[comptime] walk: CubeStagedMatmulResolved) -> CubeStagedStepContractor {
        CubeStagedStepContractor {
            sum: sum.clone(),
            walk,
        }
    }
}

#[cube]
impl CubeStagedStepContractor {
    /// The steps [`steps`](StepContractor::steps) counts, out of `a` and `b` placed at `stage`.
    fn steps_of(&self, stage: &Region, a: &Tile, b: &Tile) -> Sequence<PlaneStep> {
        let sum_stage = self.sum.at(stage);
        let mut steps = Sequence::<PlaneStep>::new();
        for plane in stage.walk().unrolled() {
            let (sum, a, b) = (sum_stage.at(&plane), a.at(&plane), b.at(&plane));
            for step in plane.walk().unrolled() {
                steps.push(PlaneStep::new(&step, &sum, &a, &b, self.walk.reads));
            }
        }
        steps
    }
}

#[cube]
impl StepContractor for CubeStagedStepContractor {
    /// The stage at `stage`, `a_stage · b_stage`, contracted whole.
    fn contract_stage(&self, stage: &Region, a_stage: &Tile, b_stage: &Tile) {
        let sum_stage = self.sum.at(stage);
        CubeStagedMatmulResolved::contract_stage(stage, &sum_stage, a_stage, b_stage, self.walk);
    }

    /// The steps of `K` this unit's planes take of the stage at `stage`, in order.
    fn steps(&self, stage: &Region) -> comptime_type!(usize) {
        let mut count = comptime!(0usize);
        for plane in stage.walk().unrolled() {
            for _ in plane.walk().unrolled() {
                comptime!(count += 1);
            }
        }
        comptime!(count)
    }

    /// The factor read where it lies of step `index`, loaded into its fragments.
    fn load(&self, stage: &Region, a: &Tile, b: &Tile, #[comptime] index: usize) -> Tile {
        let steps = self.steps_of(stage, a, b);
        let step = steps.index(index);
        let unstaged = comptime!(self.walk.unstaged_side());
        step.sum.factor_fragments(&step.lhs, &step.rhs, unstaged)
    }

    /// Step `index` contracted, its unstaged factor's fragments `held`.
    fn contract(&self, stage: &Region, a: &Tile, b: &Tile, #[comptime] index: usize, held: &Tile) {
        let steps = self.steps_of(stage, a, b);
        let step = steps.index(index);
        let unstaged = comptime!(self.walk.unstaged_side());
        let mut sum = step.sum.clone();
        match unstaged {
            Side::Lhs => {
                let rhs = step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Rhs);
                sum.mma(held, &rhs)
            }
            Side::Rhs => {
                let lhs = step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Lhs);
                sum.mma(&lhs, held)
            }
        }
    }
}

/// What a cube's compute planes issue on each stage of a plane group MMA's walk: every plane
/// group's MMAs of the stage into `sum`, whose completion frees the stage once they are done with
/// it ([`Stages::consume_async`]).
#[derive(CubeType)]
struct PlaneGroupStages {
    sum: Tile,
    #[cube(comptime)]
    walk: CubeStagedMatmulResolved,
}

#[cube]
impl AsyncStage for PlaneGroupStages {
    fn issue(&self, region: &Region, lhs: &Tile, rhs: &Tile) -> Pending<()> {
        let sum_stage = self.sum.at(region);
        CubeStagedMatmulResolved::contract_stage(region, &sum_stage, lhs, rhs, self.walk);
        self.sum.commit()
    }

    fn done(&self) -> Pending<()> {
        self.sum.commit()
    }
}

/// A cube's finished sum, its scales riding it, and whether this plane holds a share of it.
#[derive(CubeType)]
struct PlanesSum {
    sum: Tile,
    role: Role,
}

impl core::fmt::Debug for PlanesSum {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlanesSum").finish_non_exhaustive()
    }
}

#[cube]
impl PlanesSum {
    fn drained_into(self, into: &Tile) {
        match self.role {
            Role::Compute => self.sum.drained_into(into),
            Role::Fill => {}
        }
    }

    fn consumed_by<D: ServedDestination>(self, dest: &D, cube: &Region) {
        let mut opened = dest.open(cube, &self.sum);
        match self.role {
            Role::Compute => opened.consume(cube, &self.sum),
            Role::Fill => {}
        }
        opened.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::cube::CubeStagedMatmulMicrokernelSettings;
    use crate::matmul::{
        MatmulBlocks, MatmulDestination, MatmulDimensions, MatmulLayout, MatmulReading, MatmulRows,
        MatmulWorkItem,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::{K, KI};
    use cubek_std::microkernel::{Microkernel, OperandSource};

    /// The walk contracts the dimension its planes contract, the one the host sizes its stages
    /// by: `K` over a plain product, `KI` inside the blocks of a block-split one.
    #[test]
    fn the_walk_contracts_what_its_planes_contract() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let plain = MatmulWorkItem {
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
        let packings = MatmulOperands {
            rhs: Some(Packing {
                operand: Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4),
                scheme: tile_order::nvfp4_scheme(),
            }),
            ..MatmulOperands::all(None)
        };
        let in_blocks = MatmulWorkItem {
            elements: MatmulOperands {
                lhs: f16,
                rhs: ElemType::Float(FloatKind::E2M1),
                out: f16,
            },
            blocks: Some(MatmulBlocks {
                packings,
                m: 512,
                n: 4096,
                k: 4096,
            }),
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            ..plain
        };
        let room = RingRoom {
            stage_bytes: 0,
            budget_bytes: 0,
        };
        for (item, contracted) in [(plain, K), (in_blocks, KI)] {
            let cube = CubeStagedMatmulMicrokernel::best(
                &hw,
                &item,
                &CubeStagedMatmulMicrokernelSettings::DEFAULT,
            )
            .expect("the device offers the default cube");
            let walk = CubeStagedMatmulResolved::new(&cube, room);
            assert_eq!(walk.contracted(), contracted);
        }
    }
}
