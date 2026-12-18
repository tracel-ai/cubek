use super::base::{CubeMeet, CubeShuffleMatmulMicrokernel};
use crate::matmul::plane::{PlaneFragmentRowsAlong, plane_shuffle_microkernel};
use crate::matmul::{MatmulOperands, MatmulRead};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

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
    /// they meet, and the total handed to `dest` at `cube` once the cube has synchronized, so a
    /// half-precision cell rounds once. What `factor` takes out of the operands, nothing for
    /// operands decoded as they are read, is applied as each plane adds its partial. The units
    /// read each operand as `reads` says.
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
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        cube: &Region,
        dest: &D,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
        #[comptime] reused: bool,
    ) {
        cube_shuffle_microkernel::<EA, D>(cube, dest, a, b, self.decisions(), reads, reused)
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
fn cube_shuffle_microkernel<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] reused: bool,
) {
    if comptime!(microkernel.roles > 1) {
        meet_roles::<EA, D>(cube, dest, a, b, microkernel, reads);
    } else {
        match microkernel.meet {
            CubeMeet::Atomic => meet_atomically::<EA, D>(cube, dest, a, b, microkernel, reads),
            CubeMeet::InSlots => {
                meet_in_slots::<EA, D>(cube, dest, a, b, microkernel, reads, reused)
            }
        }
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
        let mut staged_role = staged.at(&role);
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
    staged.consumed_by::<D>(dest, cube);
}

/// One role of a multi-role cube, its planes adding their partials atomically into one shared
/// accumulator and copying the reduced role into `staged_role`.
#[cube]
#[allow(clippy::too_many_arguments)]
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
}

/// One role of a multi-role cube, each plane landing its partial in its own slot and copying the
/// summed role into `staged_role`.
#[cube]
#[allow(clippy::too_many_arguments)]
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
fn meet_in_slots<EA: Numeric, D: ServedDestination>(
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
    let accumulator =
        c.smem_slots_accumulation_reused::<EA>(microkernel.planes_along_k.get(), reused);
    let mut sum = open_sum::<EA>(
        &c,
        &a,
        &b,
        microkernel.software_matmul,
        microkernel.rows_along,
    );
    sum.zero();

    let steps = cube.walk();

    // A plane's place along the split, which is its slot among the writers.
    let writer = steps.position(microkernel.split);
    for step in steps {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads, microkernel.rows_along);
    }

    accumulator.drain(&sum.mul(&a_scale).mul(&b_scale), writer);
    accumulator.source().consumed_by::<D>(dest, cube);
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
