use super::base::{CubeMeet, CubeShuffleMatmulMicrokernel};
use crate::matmul::plane::{
    PlaneFragmentRowsAlong, plane_shuffle_dual_role_microkernel, plane_shuffle_microkernel,
};
use crate::matmul::{MatmulOperands, MatmulRead};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{LastArrival, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::matmul_dimensions::{K, S};

/// A cube shuffle microkernel as its kernel runs it: only what its device body reads of the
/// [`CubeShuffleMatmulMicrokernel`] it comes from ([`resolved`](CubeShuffleMatmulMicrokernel::resolved)),
/// so its kernel compiles once for every product that microkernel serves alike.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulResolved {
    /// The software matmul its planes' sum opens as; `None` where they hold fragments, whose
    /// instruction the tile layer picks.
    #[cube(comptime)]
    software_matmul: Option<SoftwareMatmul>,
    /// How its planes add their partial sums into one.
    #[cube(comptime)]
    meet: CubeMeet,
    /// The dimension its planes split `K` along: `K` itself, or a packed rhs's scale blocks.
    #[cube(comptime)]
    split: Dimension,
    /// Planes sharing one run of columns, each on its own slice of every step of `K`.
    #[cube(comptime)]
    planes_along_k: NonZeroUsize,
    /// The dimension a fragment plane's instruction lays its rows along.
    #[cube(comptime)]
    rows_along: PlaneFragmentRowsAlong,
    /// Column roles a cube computes in turn (`1` for a plain product, `2` for paired roles staged
    /// into a shared-memory box for a region consumer).
    #[cube(comptime)]
    roles: usize,
}

#[cube]
impl CubeShuffleMatmulResolved {
    /// One cube's run of the output: `c = a · b` over `cube`, its planes each summing their slice
    /// of every step in `EA`, adding their partials into one accumulator in shared memory as
    /// they meet, and the total handed to `dest` (serving `E`) at `cube` once the cube has
    /// synchronized, so a half-precision cell rounds once. What `factor` takes out of the
    /// operands, nothing for operands decoded as they are read, is applied as each plane adds its
    /// partial. The units read each operand as `reads` says.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `cube`, and `cube` is a region of its
    ///   microkernel's [`statement_for_roles`](CubeShuffleMatmulMicrokernel::statement_for_roles)'s
    ///   tiling.
    /// - Where its planes meet atomically, the device adds an `EA` atomically in shared memory.
    /// - A cube barrier comes between this call's last read of its accumulator and the next
    ///   write into that shared memory.
    /// - When `reused` is `false`, this call runs at most once per cube and no shared memory was
    ///   allocated and freed earlier in the same cube.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's run at `cube` once (after a cube barrier for a single role, or
    ///   staged whole in shared memory for `dest`'s consumer when `roles > 1`).
    pub fn matmul<E: Numeric, EA: Numeric, D: ServedDestination>(
        &self,
        cube: &Region,
        dest: &D,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
        #[comptime] reused: bool,
    ) {
        cube_shuffle_microkernel::<E, EA, D>(cube, dest, a, b, self.decisions(), reads, reused)
    }

    /// One cube's portion of an output box shared across cubes along `K` ([`LastArrival`]): its
    /// planes split each step of `run` along `K`, sum in `EA`, reduce across planes in
    /// shared-memory slots, and hand the box's partial on through `merge` to `dest`.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run` and `merge`, under a partitioning
    ///   built from
    ///   [`statement_for_shared_k`](CubeShuffleMatmulMicrokernel::statement_for_shared_k).
    /// - `run` holds at least one cube K-step.
    ///
    /// # Guarantees
    ///
    /// - Synchronizes the cube (`sync_cube`) after handing on so shared-memory slots and arrival
    ///   barriers are safe to reuse on the next box of the cube's portion.
    pub fn matmul_portion<'a, EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        merge: LastArrival<'a>,
        dest: &D,
        #[comptime] reads: MatmulOperands<MatmulRead>,
    ) {
        meet_portion_in_slots::<EA, D>(run, a, b, merge, dest, self.decisions(), reads);
        sync_cube();
    }
}

#[cube]
impl CubeShuffleMatmulResolved {
    /// Its knobs, as one value known before its kernel compiles.
    fn decisions(&self) -> comptime_type!(CubeShuffleMatmulResolved) {
        comptime!(CubeShuffleMatmulResolved {
            software_matmul: self.software_matmul,
            meet: self.meet,
            split: self.split,
            planes_along_k: self.planes_along_k,
            rows_along: self.rows_along,
            roles: self.roles,
        })
    }
}

impl CubeShuffleMatmulResolved {
    /// What `microkernel`'s body reads of it over `roles` column roles.
    pub(crate) fn new(microkernel: &CubeShuffleMatmulMicrokernel, roles: usize) -> Self {
        Self {
            software_matmul: microkernel.software_matmul(),
            meet: microkernel.meet(),
            split: microkernel.split(),
            planes_along_k: microkernel.planes_along_k(),
            rows_along: microkernel.rows_along(),
            roles,
        }
    }
}

/// The body of [`CubeShuffleMatmulResolved::matmul`]: for a single role its planes meet as
/// `microkernel` says directly into `dest`; for multiple roles each role reuses one shared
/// accumulator and drains into a whole-box shared-memory buffer handed to `dest`.
#[cube]
fn cube_shuffle_microkernel<E: Numeric, EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    match comptime!((microkernel.roles, microkernel.meet)) {
        (1, CubeMeet::Atomic) => meet_atomically::<EA, D>(cube, dest, a, b, microkernel, reads),
        (1, CubeMeet::InSlots) => {
            meet_in_slots::<E, EA, D>(cube, dest, a, b, microkernel, reads, reused)
        }
        (2, CubeMeet::InSlots) => {
            meet_dual_roles_in_slots::<EA, D>(cube, dest, a, b, microkernel, reads, reused)
        }
        _ => meet_roles::<EA, D>(cube, dest, a, b, microkernel, reads),
    }
}

/// The cube's run over multiple column roles: allocates one whole-box shared-memory buffer over
/// `cube`, loops rolled over each role reusing one shared accumulator per role, drains each role
/// into its slice of the box, and hands the completed box to `dest`.
#[cube]
fn meet_roles<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let staged = dest.tile().at(cube).smem_box();
    for role in cube.walk() {
        let mut staged_role = staged.at(&role).restricted(S, 0usize);
        let a_role = a.at(&role);
        let (a_role, a_scale) = a_role.factor();
        let b_role = b.at(&role);
        let (b_role, b_scale) = b_role.factor();
        match microkernel.meet {
            CubeMeet::Atomic => meet_role_atomically::<EA>(
                &role,
                &mut staged_role,
                &a_role,
                &a_scale,
                &b_role,
                &b_scale,
                microkernel,
                reads,
            ),
            CubeMeet::InSlots => meet_role_in_slots::<EA>(
                &role,
                &mut staged_role,
                &a_role,
                &a_scale,
                &b_role,
                &b_scale,
                microkernel,
                reads,
            ),
        }
    }
    // Synchronize all writers' staged role writes before handing `staged` to `dest`.
    sync_cube();
    staged.consumed_by::<D>(dest, cube);
}

/// One role of a multi-role cube, its planes adding their partials atomically into one shared
/// accumulator and copying the reduced role into `staged_role`.
#[cube]
fn meet_role_atomically<EA: Numeric>(
    role: &Region,
    staged_role: &mut Tile,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let mut accumulator = staged_role.smem_accumulation::<EA>();
    let mut sum = open_sum::<EA>(
        accumulator.sink(),
        a,
        b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    for step in role {
        plane_shuffle_microkernel(&step, &sum, a, b, reads, microkernel.rows_along);
    }

    accumulator
        .sink_mut()
        .dequantize_from(&sum.mul(a_scale).mul(b_scale));

    sync_cube();

    staged_role.copy_from(accumulator.source());
    // Wait until every unit finishes reading `accumulator` before the next role reuses it.
    sync_cube();
}

/// One role of a multi-role cube, each plane landing its partial in its own slot and copying the
/// summed role into `staged_role`.
#[cube]
fn meet_role_in_slots<EA: Numeric>(
    role: &Region,
    staged_role: &mut Tile,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let accumulator = staged_role.smem_slots_accumulation::<EA>(microkernel.planes_along_k.get());
    let staged_ref = staged_role.clone();
    let mut sum = open_sum::<EA>(
        &staged_ref,
        a,
        b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    let steps = role.walk();

    // A plane's place along the split, which is its slot among the writers.
    let writer = steps.position(microkernel.split);
    for step in steps {
        plane_shuffle_microkernel(&step, &sum, a, b, reads, microkernel.rows_along);
    }

    accumulator.drain(&sum.mul(a_scale).mul(b_scale), writer);
    staged_role.copy_from(accumulator.source());
}

/// Two paired column roles sharing one `K`-walk and one LHS load per step, draining sequentially
/// through one reused shared-memory slot accumulator into the whole-box `staged` buffer before
/// handing it to `dest`.
#[cube]
fn meet_dual_roles_in_slots<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    let staged = dest.tile().at(cube).smem_box();
    let roles = cube.walk();
    let role_0 = roles.region(0usize);
    let role_1 = roles.region(1usize);

    let mut staged_0 = staged.at(&role_0).restricted(S, 0usize);
    let mut staged_1 = staged.at(&role_1).restricted(S, 0usize);

    let a_role = a.at(&role_0);
    let (a_role, a_scale) = a_role.factor();
    let b_0 = b.at(&role_0);
    let (b_0, b_0_scale) = b_0.factor();
    let b_1 = b.at(&role_1);
    let (b_1, b_1_scale) = b_1.factor();

    let accumulator =
        staged_0.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), reused);
    let staged_0_ref = staged_0.clone();
    let staged_1_ref = staged_1.clone();
    let mut sum_0 = open_sum::<EA>(
        &staged_0_ref,
        &a_role,
        &b_0,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    let mut sum_1 = open_sum::<EA>(
        &staged_1_ref,
        &a_role,
        &b_1,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum_0.zero();
    sum_1.zero();

    let steps = role_0.walk();
    let writer = steps.position(microkernel.split);
    for step in steps {
        plane_shuffle_dual_role_microkernel(
            &step,
            &sum_0,
            &sum_1,
            &a_role,
            &b_0,
            &b_1,
            reads,
            microkernel.rows_along,
        );
    }

    accumulator.drain(&sum_0.mul(&a_scale).mul(&b_0_scale), writer);
    staged_0.copy_from(accumulator.source());
    // Wait until every unit finishes reading `accumulator` for role 0 before role 1 overwrites it.
    sync_cube();
    accumulator.drain(&sum_1.mul(&a_scale).mul(&b_1_scale), writer);
    staged_1.copy_from(accumulator.source());
    // Synchronize all writers' final role writes before handing `staged` to `dest`.
    sync_cube();

    staged.consumed_by::<D>(dest, cube);
}

/// The cube's run, its planes adding their partials atomically into one accumulator, which the
/// cube hands to `dest` at `cube` once it has synchronized.
#[cube]
fn meet_atomically<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let mut accumulator = c.smem_accumulation::<EA>();
    let mut sum = open_sum::<EA>(
        accumulator.sink(),
        &a,
        &b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    for step in cube {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads, microkernel.rows_along);
    }

    accumulator
        .sink_mut()
        .dequantize_from(&sum.mul(&a_scale).mul(&b_scale));

    sync_cube();

    accumulator.source().consumed_by::<D>(dest, cube);
}

/// The cube's run, each of its planes along `microkernel.split` landing its partial in a slot of
/// its own, which the output adds in plane order as the cube hands it to `dest` at `cube`.
#[cube]
fn meet_in_slots<E: Numeric, EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let width = c.vector_size();
    // Float rhs (`split == K`) sums directly at `c`'s vector width (1 for col rhs, `rhs`'s
    // vector width for row rhs), so its accumulator matches `c` without scalar staging.
    if comptime!(width == 1 || (microkernel.software_matmul.is_some() && microkernel.split == K)) {
        meet_in_slots_direct::<EA, D>(
            cube,
            &c,
            dest,
            &a,
            &a_scale,
            &b,
            &b_scale,
            microkernel,
            reads,
            reused,
        );
    } else {
        meet_in_slots_staged::<E, EA, D>(
            cube,
            &c,
            dest,
            &a,
            &a_scale,
            &b,
            &b_scale,
            microkernel,
            reads,
            reused,
        );
    }
}

/// Direct `meet_in_slots` path: drains directly into `c`'s slots accumulator at `c`'s vector
/// width and hands it to `dest`.
#[cube]
fn meet_in_slots_direct<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    c: &Tile,
    dest: &D,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    let accumulator =
        c.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), reused);
    let (sum, writer) = accumulate_cube_sum::<EA>(cube, c, a, b, microkernel, reads);
    accumulator.drain(&sum.mul(a_scale).mul(b_scale), writer);
    accumulator.source().consumed_by::<D>(dest, cube);
}

/// Vectorized `meet_in_slots` path: drains into a scalar shared-memory box and hands it to `dest`
/// at `dest`'s vector width.
#[cube]
fn meet_in_slots_staged<E: Numeric, EA: Numeric, D: ServedDestination>(
    cube: &Region,
    c: &Tile,
    dest: &D,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    let mut staged = c.smem_box();
    let accumulator =
        staged.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), reused);
    let (sum, writer) = accumulate_cube_sum::<EA>(cube, &staged, a, b, microkernel, reads);
    accumulator.drain(&sum.mul(a_scale).mul(b_scale), writer);
    staged.copy_from(accumulator.source());
    sync_cube();
    hand_staged_to_dest::<E, D>(&staged, dest, cube);
}

/// Accumulates `a · b` over `cube` into a fresh sum opened on `over` and returns `(sum, writer)`
/// ready to drain into a slots accumulator.
#[cube]
fn accumulate_cube_sum<EA: Numeric>(
    cube: &Region,
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) -> (Tile, usize) {
    let mut sum = open_sum::<EA>(
        over,
        a,
        b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    let steps = cube.walk();
    let writer = steps.position(microkernel.split);
    for step in steps {
        plane_shuffle_microkernel(&step, &sum, a, b, reads, microkernel.rows_along);
    }

    (sum, writer)
}

/// One cube's portion of a box shared along `K`, each plane summing its slice of every K-step in
/// `run`, meeting in shared-memory slots, and handing the box's partial on through `merge`.
#[cube]
fn meet_portion_in_slots<'a, EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    merge: LastArrival<'a>,
    dest: &D,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let slot = merge.tile();
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let width = slot.vector_size();
    if comptime!(width == 1) {
        meet_portion_in_slots_direct::<EA, D>(
            run,
            &slot,
            &a,
            &a_scale,
            &b,
            &b_scale,
            merge,
            dest,
            microkernel,
            reads,
        );
    } else {
        meet_portion_in_slots_staged::<EA, D>(
            run,
            &slot,
            &a,
            &a_scale,
            &b,
            &b_scale,
            merge,
            dest,
            microkernel,
            reads,
        );
    }
}

/// Scalar-width `meet_portion_in_slots` path: drains directly into `slot`'s accumulator and hands
/// it on through `merge`.
#[cube]
fn meet_portion_in_slots_direct<'a, EA: Numeric, D: ServedDestination>(
    run: Walk,
    slot: &Tile,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    merge: LastArrival<'a>,
    dest: &D,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let writer = run.region(0usize).walk().position(microkernel.split);
    let accumulator =
        slot.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), true);
    let sum = accumulate_run_sum::<EA>(run, slot, a, b, microkernel, reads);
    accumulator.drain(&sum.mul(a_scale).mul(b_scale), writer);
    merge.hand_on::<D>(accumulator.source(), dest);
}

/// Vectorized `meet_portion_in_slots` path: drains into a scalar shared-memory box and hands it on
/// through `merge` at `merge`'s vector width.
#[cube]
fn meet_portion_in_slots_staged<'a, EA: Numeric, D: ServedDestination>(
    run: Walk,
    slot: &Tile,
    a: &Tile,
    a_scale: &Tile,
    b: &Tile,
    b_scale: &Tile,
    merge: LastArrival<'a>,
    dest: &D,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let writer = run.region(0usize).walk().position(microkernel.split);
    let mut staged = slot.smem_box();
    let accumulator =
        staged.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), true);
    let sum = accumulate_run_sum::<EA>(run, &staged, a, b, microkernel, reads);
    accumulator.drain(&sum.mul(a_scale).mul(b_scale), writer);
    staged.copy_from(accumulator.source());
    sync_cube();
    hand_staged_to_last_arrival::<EA, D>(&staged, &merge, dest);
}

/// Accumulates `a · b` over `run`'s K-steps into a fresh sum opened on `over`.
#[cube]
fn accumulate_run_sum<EA: Numeric>(
    run: Walk,
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) -> Tile {
    let mut sum = open_sum::<EA>(
        over,
        a,
        b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    for step in run {
        for plane_step in step.walk() {
            plane_shuffle_microkernel(&plane_step, &sum, a, b, reads, microkernel.rows_along);
        }
    }

    sum
}

/// Hands a dense scalar shared-memory box `staged` (holding `E`) to `dest` at `cube` at `dest`'s
/// vector width, re-viewing it in place when [`Tile::widened`] matches that width and re-packing
/// into a strided shared tile otherwise.
#[cube]
fn hand_staged_to_dest<E: Numeric, D: ServedDestination>(staged: &Tile, dest: &D, cube: &Region) {
    let target = dest.tile();
    let width = target.vector_size();
    let widened = staged.widened();
    let widened_width = widened.vector_size();
    if comptime!(widened_width == width) {
        widened.consumed_by::<D>(dest, cube);
    } else {
        repack_staged::<E>(staged, &target).consumed_by::<D>(dest, cube);
    }
}

/// Hands a dense scalar shared-memory box `staged` (holding `EA`) to `merge` at `merge`'s vector
/// width, re-viewing it in place when [`Tile::widened`] matches that width and re-packing into a
/// strided shared tile otherwise.
#[cube]
fn hand_staged_to_last_arrival<'a, EA: Numeric, D: ServedDestination>(
    staged: &Tile,
    merge: &LastArrival<'a>,
    dest: &D,
) {
    let target = merge.tile();
    let width = target.vector_size();
    let widened = staged.widened();
    let widened_width = widened.vector_size();
    if comptime!(widened_width == width) {
        merge.hand_on::<D>(&widened, dest);
    } else {
        merge.hand_on::<D>(&repack_staged::<EA>(staged, &target), dest);
    }
}

/// Re-packs a dense scalar shared-memory box `staged` into a strided shared tile matching
/// `target`'s vector width and synchronizes the cube before the caller reads it.
#[cube]
fn repack_staged<E: Numeric>(staged: &Tile, target: &Tile) -> Tile {
    let width = target.vector_size();
    let mut packed = Tile::smem::<E>(
        comptime!(staged.space()),
        width,
        comptime!(StageStorage::STRIDED),
        0usize,
    );
    packed.copy_from(staged);
    sync_cube();
    packed
}

/// The sum `over` opens for `a · b`: the register block `block` names, or the plane's fragments
/// where it names none, opened on the factor the instruction's rows lie along first.
#[cube]
fn open_sum<EA: Numeric>(
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
    #[comptime] rows_along: PlaneFragmentRowsAlong,
) -> Tile {
    match block {
        Some(block) => over.register_accumulator::<EA>(a, b, block, Semiring::SumProd),
        None => match rows_along {
            PlaneFragmentRowsAlong::M => over.accumulator::<EA>(a, b, Semiring::SumProd),
            PlaneFragmentRowsAlong::N => over.accumulator::<EA>(b, a, Semiring::SumProd),
        },
    }
}
