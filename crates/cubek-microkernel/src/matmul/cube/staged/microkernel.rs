use super::base::{CubeStagedDrain, CubeStagedMatmulMicrokernel};
use crate::matmul::cube::CubeStagedStore;
use crate::matmul::plane::{PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong, PlaneStep};
use crate::matmul::{MatmulOperands, MatmulRead};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::{
    OpenedDestination, OpenedDestinationExpand, ServedDestination, ServedDestinationExpand,
};
use cubecl::tile::ops::matmul::Side;
use cubecl::tile::procedural::{Constant, Procedural};
use cubecl::tile::stage::{
    AsyncStage, AsyncStageExpand, OperandPair, Pipelining, RingRoom, Role, StagedOperands,
    StepContractor, StepContractorExpand,
};
use cubecl::tile::{
    Dimension, Instruction, Region, Scratch, Semiring, Space, StageStorage, Stages, Tile, Walk,
};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::layout::stored::Packing;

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
    /// How its planes reach its output once the walk ends.
    #[cube(comptime)]
    drain: CubeStagedDrain,
    /// Planes set aside to fill its stages, beside the ones that contract.
    #[cube(comptime)]
    filling_planes: usize,
    /// Stages in flight while its planes contract one, that one included.
    #[cube(comptime)]
    pipelining: Pipelining,
    /// The window each plane's fragments bounce through as its sum drains.
    #[cube(comptime)]
    scratch: Scratch,
    /// The inputs its stages hold, the other read where it lies.
    #[cube(comptime)]
    staged: StagedOperands,
    /// Who stores its box of the output.
    #[cube(comptime)]
    store: CubeStagedStore,
    /// How the planes read each operand: as bound, or dequantized at the element they contract,
    /// which a stage the fill decodes holds too.
    #[cube(comptime)]
    reads: MatmulOperands<MatmulRead>,
    /// The power of two each input's fill divides its decoded values by, so that the largest fits
    /// the element its stage holds, and its sum multiplies back.
    #[cube(comptime)]
    fill_shift_log2: MatmulOperands<i32>,
    /// Whether each input is a packed operand whose raw codes are staged unscaled into an 8-bit
    /// float stage and whose block scales are applied to each step's partial sum instead.
    #[cube(comptime)]
    block_scaled: MatmulOperands<bool>,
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

    /// The dimension the contraction sums its inputs along, which their stages are laid out by:
    /// its planes' `K`.
    pub fn contracted(&self) -> Dimension {
        self.plane.dimensions().k
    }

    /// Whether either input applies its block scales to each step's partial sum rather than during
    /// stage fill.
    pub fn has_block_scale(&self) -> bool {
        self.block_scaled.lhs || self.block_scaled.rhs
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
        let walk = self.decisions();
        CubeStagedMatmulResolved::matmul_box::<EA, D>(run, a, b, dest, cube, walk, storage)
    }

    /// The sum of `a · b` over `run`, a run of `K` of the box `over` covers, opened over `over`
    /// and returned rather than drained: every plane fills the stages a step of `K` at a time and
    /// contracts its tile out of each with the plane microkernel. The inputs' outermost scales,
    /// which the instruction cannot take, ride the sum it returns ([`Tile::factor`]).
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `over` and `storage`.
    /// - `a` and `b` are the inputs as bound, neither factored nor staged: it takes their
    ///   outermost scales out and stages them as its walk holds them.
    ///
    /// # Guarantees
    ///
    /// - The ring's stages are freed when it returns, and the sum is ready to drain, its
    ///   fragments bouncing through the walk's scratch where it holds one.
    pub fn matmul_sum<EA: Numeric>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] storage: StageStorage,
    ) -> Tile {
        CubeStagedMatmulResolved::scaled_sum::<EA>(run, a, b, over, self.decisions(), storage)
    }
}

#[cube]
impl CubeStagedMatmulResolved {
    /// The decisions it was compiled with, as one value known before its kernel compiles.
    fn decisions(&self) -> comptime_type!(CubeStagedMatmulResolved) {
        comptime!(CubeStagedMatmulResolved {
            plane: self.plane,
            drain: self.drain,
            filling_planes: self.filling_planes,
            pipelining: self.pipelining,
            scratch: self.scratch,
            staged: self.staged,
            store: self.store,
            reads: self.reads,
            fill_shift_log2: self.fill_shift_log2,
            block_scaled: self.block_scaled,
            room: self.room,
        })
    }

    /// A zeroed sum over `over`'s box, its planes reading `a` and `b` as `walk` says: opened on
    /// the factor the instruction's rows lie along first, which fills its `A`, in the instruction
    /// the tile layer picks for them.
    fn open_sum<EA: Numeric>(
        over: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> Tile {
        let decoded = walk.reads.decoded_stage();
        let mut sum = match walk.plane.grid().rows_along {
            PlaneFragmentRowsAlong::M => {
                over.accumulator_with_decoded::<EA>(a, b, Semiring::SumProd, decoded)
            }
            PlaneFragmentRowsAlong::N => {
                over.accumulator_with_decoded::<EA>(b, a, Semiring::SumProd, decoded)
            }
        };

        sum.zero();
        sum
    }

    /// `input` as the walk's stages hold it ([`as_staged`](Self::as_staged)), the outer scale the
    /// sum takes for it, and the per-block scale applied during contraction when `block_scaled` is
    /// set (one everywhere otherwise).
    fn staged_factor(
        input: &Tile,
        #[comptime] fill_shift_log2: i32,
        #[comptime] block_scaled: bool,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> StagedFactor {
        let (values, scale) = input.factor();
        let outer_scale = times_power_of_two(&scale, fill_shift_log2);
        if block_scaled {
            Self::stage_unscaled(&values, outer_scale, walk)
        } else {
            Self::stage_scaled(&values, outer_scale, fill_shift_log2, walk)
        }
    }

    /// Stages a packed input's raw codes unscaled and keeps its block scales for contraction.
    fn stage_unscaled(
        values: &Tile,
        outer_scale: Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> StagedFactor {
        let (codes, block_scale) = values.factor();
        StagedFactor {
            staged: Self::as_staged(&codes, walk),
            outer_scale,
            block_scale,
        }
    }

    /// Stages `values` with `fill_shift_log2` applied during fill and no contraction block scale.
    fn stage_scaled(
        values: &Tile,
        outer_scale: Tile,
        #[comptime] fill_shift_log2: i32,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> StagedFactor {
        let shifted = times_power_of_two(values, -fill_shift_log2);
        StagedFactor {
            staged: Self::as_staged(&shifted, walk),
            outer_scale,
            block_scale: power_of_two::<f32>(0),
        }
    }

    /// `input` as the walk's stages hold it: as it lies, its scales kept beside its values, where
    /// the fill copies the inputs as stored and the planes decode them as they load; as it is
    /// where the fill decodes it. A float input carries no scales and stages as before.
    fn as_staged(input: &Tile, #[comptime] walk: CubeStagedMatmulResolved) -> Tile {
        if walk.reads.decoded_stage().is_none() {
            input.scales_kept_beside()
        } else {
            input.clone()
        }
    }

    /// `sum`, walked, bouncing its fragments through the scratch `walk` holds as it drains. The
    /// scratch is opened once the walk has freed its stages, past a cube barrier, so it takes
    /// their bytes rather than its own.
    fn drain_sum(sum: Tile, #[comptime] walk: CubeStagedMatmulResolved) -> Tile {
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
    ) -> PlanesSumDrainer {
        if walk.filling_planes == 0 {
            Self::every_plane_fills::<EA>(run, a, b, over, walk, storage)
        } else {
            Self::planes_set_aside::<EA>(run, a, b, over, walk, storage)
        }
    }

    /// The sum of `a · b` over `run`, opened over `over`, every plane filling the stages and
    /// contracting them ([`scaled_sum`](Self::scaled_sum)).
    fn every_plane_fills<EA: Numeric>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) -> PlanesSumDrainer {
        PlanesSumDrainer {
            sum: Self::scaled_sum::<EA>(run, a, b, over, walk, storage),
            role: Role::new_Compute(),
        }
    }

    /// The body of [`matmul_sum`](Self::matmul_sum), its decisions `walk`: the inputs factored and
    /// staged as the walk holds them ([`as_staged`](Self::as_staged)).
    fn scaled_sum<EA: Numeric>(
        run: Walk,
        a: &Tile,
        b: &Tile,
        over: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
        #[comptime] storage: StageStorage,
    ) -> Tile {
        let a = Self::staged_factor(a, walk.fill_shift_log2.lhs, walk.block_scaled.lhs, walk);
        let b = Self::staged_factor(b, walk.fill_shift_log2.rhs, walk.block_scaled.rhs, walk);
        let block_scale = if walk.block_scaled.lhs {
            a.block_scale.clone()
        } else {
            b.block_scale.clone()
        };
        let sum = Self::open_sum::<EA>(over, &a.staged, &b.staged, walk);

        Self::sum_walk(run, &sum, &a.staged, &b.staged, &block_scale, walk, storage);

        Self::drain_sum(sum, walk)
            .mul(&a.outer_scale)
            .mul(&b.outer_scale)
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
    ) -> PlanesSumDrainer {
        let a = Self::staged_factor(a, walk.fill_shift_log2.lhs, walk.block_scaled.lhs, walk);
        let b = Self::staged_factor(b, walk.fill_shift_log2.rhs, walk.block_scaled.rhs, walk);
        let block_scale = if walk.block_scaled.lhs {
            a.block_scale.clone()
        } else {
            b.block_scale.clone()
        };
        let sum = Self::open_sum::<EA>(over, &a.staged, &b.staged, walk);

        let mut stages = Stages::smem_factors(
            &run,
            &a.staged,
            &b.staged,
            walk.staged,
            walk.contracted(),
            storage,
            walk.pipelining,
            comptime!(Some(walk.room)),
            walk.reads.decoded_stage(),
        );

        match stages.role() {
            Role::Fill => Self::fill_laps(&run, &mut stages),
            Role::Compute => Self::contract_laps(&run, &mut stages, &sum, &block_scale, walk),
        }

        match walk.store {
            CubeStagedStore::Tma => Self::free_ring_for_box(&stages),
            CubeStagedStore::Fragments => {}
        }

        PlanesSumDrainer {
            sum: sum.mul(&a.outer_scale).mul(&b.outer_scale),
            role: stages.role(),
        }
    }

    /// A filling plane's walk of the ring: each slot filled a lap ahead of its read. Both sets
    /// drive the same ring, so both count its laps alike: a stage a slot a lap, the last lap short
    /// wherever the walk ends. Beside filling planes every stage in flight waits in a slot of its
    /// own.
    fn fill_laps(run: &Walk, stages: &mut Stages<OperandPair>) {
        let ring = stages.ring();
        let depth = comptime!(ring.slot_count);
        let total = run.total();
        for lap in 0..total.div_ceil(depth) {
            #[unroll]
            for slot in 0..depth {
                Self::fill_slot(run, stages, lap * depth + slot, total, slot);
            }
        }
    }

    /// Stage `index` of `total` filled into `slot`, where the walk reaches it.
    fn fill_slot(
        run: &Walk,
        stages: &mut Stages<OperandPair>,
        index: usize,
        total: usize,
        #[comptime] slot: usize,
    ) {
        if index < total {
            stages.fill(slot, &run.region(index));
        }
    }

    /// A contracting plane's walk of the ring: a plane group MMA issues each stage and the ring
    /// frees it once the reads it issued complete ([`Stages::consume_async`]); any other
    /// instruction contracts the slots in the laps the filling planes fill them in.
    fn contract_laps(
        run: &Walk,
        stages: &mut Stages<OperandPair>,
        sum: &Tile,
        block_scale: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let instruction = sum.sum_instruction();
        if comptime!(instruction == Instruction::Wgmma) {
            Self::issue_stages(run, stages, sum, walk)
        } else {
            Self::consume_laps(run, stages, sum, block_scale, walk)
        }
    }

    /// Every stage of the ring issued as a plane group's MMAs into `sum`.
    fn issue_stages(
        run: &Walk,
        stages: &mut Stages<OperandPair>,
        sum: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let issue = PlaneGroupAsyncStage {
            sum: sum.clone(),
            walk,
        };
        stages.consume_async::<PlaneGroupAsyncStage>(run, &issue);
    }

    /// Every slot of the ring contracted into `sum` in turn, lap by lap as
    /// [`fill_laps`](Self::fill_laps) fills them.
    fn consume_laps(
        run: &Walk,
        stages: &mut Stages<OperandPair>,
        sum: &Tile,
        block_scale: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let ring = stages.ring();
        let depth = comptime!(ring.slot_count);
        let total = run.total();
        for lap in 0..total.div_ceil(depth) {
            #[unroll]
            for slot in 0..depth {
                Self::consume_slot(
                    run,
                    stages,
                    sum,
                    block_scale,
                    lap * depth + slot,
                    total,
                    slot,
                    walk,
                );
            }
        }
    }

    /// Stage `index` of `total` contracted out of `slot` into `sum`, where the walk reaches it.
    #[allow(clippy::too_many_arguments)]
    fn consume_slot(
        run: &Walk,
        stages: &mut Stages<OperandPair>,
        sum: &Tile,
        block_scale: &Tile,
        index: usize,
        total: usize,
        #[comptime] slot: usize,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        if index < total {
            Self::contract_slot(&run.region(index), stages, sum, block_scale, slot, walk);
        }
    }

    /// The stage at `stage`, waiting in `slot`, contracted into `sum`'s window of it.
    fn contract_slot(
        stage: &Region,
        stages: &mut Stages<OperandPair>,
        sum: &Tile,
        block_scale: &Tile,
        #[comptime] slot: usize,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let sum_stage = sum.at(stage);
        stages.consume(slot, stage, |a_stage, b_stage| {
            Self::contract_stage(stage, &sum_stage, a_stage, b_stage, block_scale, walk);
        });
    }

    /// The ring freed and the cube met on a barrier, so the box the TMA store declares next takes
    /// the stages' bytes with no plane still reading them.
    fn free_ring_for_box(stages: &Stages<OperandPair>) {
        stages.free();
        sync_cube();
    }

    /// `c = a · b` over `run`, its `planes` along `along` each contracting their slice of every
    /// step: every plane fills the stages, and once the walk has freed them each plane replaces
    /// its own slot in shared memory, opened in the stages' bytes, with its partial. The cube
    /// adds the slots as it hands their sum to `dest` at `cube`, storing the box by its fragments:
    /// resolving declines a box the TMA engine stores beside planes split along `K`
    /// ([`CubeStagedBoxDecline::SplitAlongK`](crate::matmul::cube::CubeStagedBoxDecline::SplitAlongK)).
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
        let sum = Self::scaled_sum::<EA>(run, a, b, &c, walk, storage);
        let accumulator = c.smem_slots_accumulation::<EA>(planes.get());
        // A unit lies in one plane of the stage, whose place along the split is its slot among
        // the writers.
        for plane in stage {
            accumulator.drain(&sum, plane.coord(along));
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
        sum.drain_into(&staged);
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
        Self::sum_planes::<EA>(run, a, b, &staged, walk, storage).drain_into(&staged);
        staged.consumed_by::<D>(dest, cube);
    }

    /// One stage contracted into `sum_stage`, the sum's window of it: every plane runs the plane
    /// microkernel on its window of `stage`, the cube's region of the stage, out of `a_stage` and
    /// `b_stage`, the stage's operands, applying `block_scale` per step when `walk` stages raw
    /// packed codes unscaled.
    fn contract_stage(
        stage: &Region,
        sum_stage: &Tile,
        a_stage: &Tile,
        b_stage: &Tile,
        block_scale: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        if comptime!(walk.has_block_scale()) {
            Self::contract_scaled_stage(stage, sum_stage, a_stage, b_stage, block_scale, walk);
        } else {
            Self::contract_plain_stage(stage, sum_stage, a_stage, b_stage, walk);
        }
    }

    /// One stage contracted with no per-step block scale.
    fn contract_plain_stage(
        stage: &Region,
        sum_stage: &Tile,
        a_stage: &Tile,
        b_stage: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let microkernel = walk.plane;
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

    /// One stage contracted with `block_scale` applied to each step's partial sum.
    fn contract_scaled_stage(
        stage: &Region,
        sum_stage: &Tile,
        a_stage: &Tile,
        b_stage: &Tile,
        block_scale: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) {
        let microkernel = walk.plane;
        let scale_stage = block_scale.at(stage);
        for plane in stage {
            microkernel.runtime().matmul_scaled(
                &plane,
                &sum_stage.at(&plane),
                &a_stage.at(&plane),
                &b_stage.at(&plane),
                &scale_stage.at(&plane),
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

        match walk.drain {
            CubeStagedDrain::EachPlane => match walk.store {
                CubeStagedStore::Fragments => {
                    Self::sum_planes::<EA>(run, a, b, &c, walk, storage).drain_to::<D>(dest, cube)
                }
                CubeStagedStore::Tma => {
                    Self::store_by_tma::<EA, D>(run, a, b, dest, cube, walk, storage)
                }
            },
            CubeStagedDrain::Merged { along, planes } => {
                Self::merge_planes::<EA, D>(run, a, b, dest, cube, along, planes, walk, storage)
            }
        }
    }

    /// `sum += a · b` over `run`, the inputs factored and staged as `walk` holds them: the stages
    /// walked a step of `K` at a time and freed, nothing drained.
    fn sum_walk(
        run: Walk,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        block_scale: &Tile,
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
            walk.reads.decoded_stage(),
        );

        let contractor = CubeStagedStepContractor::new(sum, block_scale, walk);
        stages.walk_steps::<CubeStagedStepContractor>(run, contractor);

        stages.free();
    }
}

impl CubeStagedMatmulResolved {
    /// `microkernel`, resolved over inputs packed as `packings`, its ring laid out in `room`.
    pub(crate) fn new(
        microkernel: &CubeStagedMatmulMicrokernel,
        packings: MatmulOperands<Option<Packing>>,
        room: RingRoom,
    ) -> Self {
        let decoded = microkernel.reads().decoded_stage();
        let block_scaled = packings.map(|_, packing| {
            packing.zip(decoded).is_some_and(|(_, into)| {
                matches!(into, ElemType::Float(FloatKind::E4M3 | FloatKind::E5M2))
            })
        });
        let fill_shift_log2 = packings.map(|operand, packing| {
            if block_scaled.get(operand) {
                0
            } else {
                packing
                    .zip(decoded)
                    .map_or(0, |(packing, into)| packing.overflow_log2_in(into))
            }
        });
        Self {
            plane: *microkernel.plane(),
            drain: microkernel.drain(),
            filling_planes: microkernel.fill().filling_planes,
            pipelining: microkernel.pipelining(),
            scratch: microkernel.scratch(),
            staged: microkernel.staged(),
            store: microkernel.store(),
            reads: microkernel.reads(),
            fill_shift_log2,
            block_scaled,
            room,
        }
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
}

/// `tile` times `2^log2`.
#[cube]
fn times_power_of_two(tile: &Tile, #[comptime] log2: i32) -> Tile {
    if log2 == 0 {
        tile.clone()
    } else {
        tile.mul(&power_of_two::<f32>(log2))
    }
}

/// A tile that is `2^log2` everywhere, along no dimension.
#[cube]
fn power_of_two<T: Float>(#[comptime] log2: i32) -> Tile {
    Procedural::new::<T, Constant<T>>(
        comptime!(Space::new(&[])),
        Constant::<T> {
            value: T::new(comptime!(2f64.powi(log2))),
        },
    )
    .tile::<T>()
}

/// One input factored for staging: the tile stages hold, the outer scale applied to the final sum,
/// and the per-block scale applied during contraction when raw codes are staged unscaled.
#[derive(CubeType)]
struct StagedFactor {
    staged: Tile,
    outer_scale: Tile,
    block_scale: Tile,
}

/// What a cube's planes contract of each stage of the walk ([`StepContractor`]): the stage
/// whole, each plane through the plane microkernel; or, where the stages hold one operand and
/// the other is read where it lies, each plane's steps of `K` one at a time, unrolled, so the
/// walk can load a step's unstaged factor into fragments a step ahead.
#[derive(CubeType)]
struct CubeStagedStepContractor {
    sum: Tile,
    block_scale: Tile,
    #[cube(comptime)]
    walk: CubeStagedMatmulResolved,
}

#[cube]
impl CubeStagedStepContractor {
    fn new(
        sum: &Tile,
        block_scale: &Tile,
        #[comptime] walk: CubeStagedMatmulResolved,
    ) -> CubeStagedStepContractor {
        CubeStagedStepContractor {
            sum: sum.clone(),
            block_scale: block_scale.clone(),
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

    /// The per-step block scale windows corresponding to [`steps_of`](Self::steps_of).
    fn step_scales_of(&self, stage: &Region) -> Sequence<Tile> {
        let scale_stage = self.block_scale.at(stage);
        let mut scales = Sequence::<Tile>::new();
        for plane in stage.walk().unrolled() {
            let scale = scale_stage.at(&plane);
            for step in plane.walk().unrolled() {
                scales.push(scale.at(&step));
            }
        }
        scales
    }

    /// Contracts step `index` with no per-step block scale.
    fn contract_plain_step(
        &self,
        stage: &Region,
        a: &Tile,
        b: &Tile,
        #[comptime] index: usize,
        held: &Tile,
    ) {
        let steps = self.steps_of(stage, a, b);
        let step = steps.index(index);
        let unstaged = comptime!(self.walk.unstaged_side());
        let mut sum = step.sum.clone();
        match unstaged {
            Side::Lhs => sum.mma(
                held,
                &step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Rhs),
            ),
            Side::Rhs => sum.mma(
                &step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Lhs),
                held,
            ),
        }
    }

    /// Contracts step `index`, scaling its partial sum by the step's block scale.
    fn contract_scaled_step(
        &self,
        stage: &Region,
        a: &Tile,
        b: &Tile,
        #[comptime] index: usize,
        held: &Tile,
    ) {
        let steps = self.steps_of(stage, a, b);
        let step = steps.index(index);
        let scales = self.step_scales_of(stage);
        let scale = scales.index(index);
        let unstaged = comptime!(self.walk.unstaged_side());
        let mut sum = step.sum.clone();
        match unstaged {
            Side::Lhs => sum.mma_scaled(
                held,
                &step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Rhs),
                scale,
            ),
            Side::Rhs => sum.mma_scaled(
                &step.sum.factor_fragments(&step.lhs, &step.rhs, Side::Lhs),
                held,
                scale,
            ),
        }
    }
}

#[cube]
impl StepContractor for CubeStagedStepContractor {
    /// The stage at `stage`, `a_stage · b_stage`, contracted whole.
    fn contract_stage(&self, stage: &Region, a_stage: &Tile, b_stage: &Tile) {
        let sum_stage = self.sum.at(stage);
        CubeStagedMatmulResolved::contract_stage(
            stage,
            &sum_stage,
            a_stage,
            b_stage,
            &self.block_scale,
            self.walk,
        );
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
        if comptime!(self.walk.has_block_scale()) {
            self.contract_scaled_step(stage, a, b, index, held);
        } else {
            self.contract_plain_step(stage, a, b, index, held);
        }
    }
}

/// What a cube's compute planes issue on each stage of a plane group MMA's walk: every plane
/// group's MMAs of the stage into `sum`, whose completion frees the stage once they are done with
/// it ([`Stages::consume_async`]).
#[derive(CubeType)]
struct PlaneGroupAsyncStage {
    sum: Tile,
    #[cube(comptime)]
    walk: CubeStagedMatmulResolved,
}

#[cube]
impl AsyncStage for PlaneGroupAsyncStage {
    fn issue(&self, region: &Region, lhs: &Tile, rhs: &Tile) -> Pending<()> {
        let sum_stage = self.sum.at(region);
        CubeStagedMatmulResolved::contract_plain_stage(region, &sum_stage, lhs, rhs, self.walk);
        self.sum.commit()
    }

    fn done(&self) -> Pending<()> {
        self.sum.commit()
    }
}

/// What drains a cube's finished sum, its scales riding it: a plane that contracted drains its
/// share, and a plane set aside to fill holds none.
#[derive(CubeType)]
struct PlanesSumDrainer {
    sum: Tile,
    role: Role,
}

impl core::fmt::Debug for PlanesSumDrainer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlanesSumDrainer").finish_non_exhaustive()
    }
}

#[cube]
impl PlanesSumDrainer {
    /// The sum drained into the box `into`, this plane's share of it where it holds one.
    fn drain_into(self, into: &Tile) {
        match self.role {
            Role::Compute => self.sum.drained_into(into),
            Role::Fill => {}
        }
    }

    /// The sum handed to `dest` at `cube`, which every plane opens and closes, this plane's share
    /// consumed where it holds one.
    fn drain_to<D: ServedDestination>(self, dest: &D, cube: &Region) {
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
    use cubek_std::layout::stored::Operand;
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
            let walk = CubeStagedMatmulResolved::new(&cube, item.packings(), room);
            assert_eq!(walk.contracted(), contracted);
        }
    }

    /// Resolving a packed input into an 8-bit float stage marks it block-scaled with zero fill
    /// shift, while resolving the same packed input into a 16-bit stage leaves block-scaling off.
    #[test]
    fn resolved_walk_marks_fp8_packed_stage_block_scaled_with_zero_fill_shift() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        let hw = devices::rtx_pro_6000();
        let (e4m3, f16, f32) = (
            ElemType::Float(FloatKind::E4M3),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0));
        let packings = MatmulOperands {
            rhs: Some(Packing {
                operand: Operand::packed(K, 4, K, 32, 4),
                scheme,
            }),
            ..MatmulOperands::all(None)
        };
        let item_with = |lhs| MatmulWorkItem {
            elements: MatmulOperands {
                lhs,
                rhs: e4m3,
                out: ElemType::Float(FloatKind::BF16),
            },
            sum: f32,
            layouts: MatmulOperands {
                lhs: MatmulLayout::Row,
                rhs: MatmulLayout::Col,
                out: MatmulLayout::Row,
            },
            blocks: Some(MatmulBlocks {
                packings,
                m: 128,
                n: 128,
                k: 512,
            }),
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let room = RingRoom {
            stage_bytes: 0,
            budget_bytes: 0,
        };
        let settings = CubeStagedMatmulMicrokernelSettings::DEFAULT;

        let fp8_item = item_with(e4m3);
        let fp8_cube = CubeStagedMatmulMicrokernel::candidates(&hw, &fp8_item, &settings)
            .find(|c| c.decoded() == Some(e4m3))
            .expect("rtx_pro_6000 should admit e4m3 decoded stage");
        let fp8_walk = CubeStagedMatmulResolved::new(&fp8_cube, fp8_item.packings(), room);
        assert!(fp8_walk.has_block_scale());
        assert!(!fp8_walk.block_scaled.lhs && fp8_walk.block_scaled.rhs);
        assert_eq!(fp8_walk.fill_shift_log2.rhs, 0);

        let f16_item = item_with(f16);
        let f16_cube = CubeStagedMatmulMicrokernel::candidates(&hw, &f16_item, &settings)
            .find(|c| c.decoded() == Some(f16))
            .expect("rtx_pro_6000 should admit f16 decoded stage");
        let f16_walk = CubeStagedMatmulResolved::new(&f16_cube, f16_item.packings(), room);
        assert!(!f16_walk.has_block_scale());
    }
}
