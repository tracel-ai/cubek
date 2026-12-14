use super::base::{CubeMeet, CubeShuffleMatmulMicrokernel};
use crate::matmul::plane::plane_shuffle_microkernel;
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
    ///   microkernel's [`statement`](crate::matmul::MatmulMicrokernel::statement)'s tiling.
    /// - Where its planes meet atomically, the device adds an `EA` atomically in shared memory.
    /// - A cube barrier comes between this call's last read of its accumulator and the next
    ///   write into that shared memory.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's run at `cube` once, after a cube barrier.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        cube: &Region,
        dest: &D,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
    ) {
        cube_shuffle_microkernel::<EA, D>(cube, dest, a, b, self.decisions(), reads)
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
        })
    }
}

impl CubeShuffleMatmulResolved {
    /// What `microkernel`'s body reads of it.
    pub(crate) fn new(microkernel: &CubeShuffleMatmulMicrokernel) -> Self {
        Self {
            software_matmul: microkernel.software_matmul(),
            meet: microkernel.meet(),
            split: microkernel.split(),
            planes_along_k: microkernel.planes_along_k(),
        }
    }
}

/// The body of [`CubeShuffleMatmulResolved::matmul`]: its planes meet as `microkernel` says. Two
/// levels under the cube: its planes, each walking its run of the steps along the split, then
/// their units. Each plane's drain merges its units' partials across the plane, then adds into
/// the accumulator.
#[cube]
fn cube_shuffle_microkernel<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let block = comptime!(microkernel.software_matmul);
    match comptime!(microkernel.meet) {
        CubeMeet::Atomic => meet_atomically::<EA, D>(cube, dest, a, b, block, reads),
        CubeMeet::InSlots => meet_in_slots::<EA, D>(
            cube,
            dest,
            a,
            b,
            block,
            comptime!(microkernel.split),
            comptime!(microkernel.planes_along_k),
            reads,
        ),
    }
}

/// The cube's run, its planes adding their partials atomically into one accumulator, which the
/// cube hands to `dest` at `cube` once it has synchronized.
#[cube]
fn meet_atomically<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let mut accumulator = c.smem_accumulation::<EA>();
    let mut sum = open_sum::<EA>(accumulator.sink(), &a, &b, block);
    sum.zero();

    for step in cube {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads);
    }

    accumulator
        .sink_mut()
        .dequantize_from(&sum.mul(&a_scale).mul(&b_scale));

    sync_cube();

    accumulator.source().consumed_by::<D>(dest, cube);
}

/// The cube's run, each of its `planes` planes along `split` landing its partial in a slot of its
/// own, which the output adds in plane order as the cube hands it to `dest` at `cube`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn meet_in_slots<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
    #[comptime] split: Dimension,
    #[comptime] planes: NonZeroUsize,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let accumulator = c.smem_slots_accumulation::<EA>(planes.get());
    let mut sum = open_sum::<EA>(&c, &a, &b, block);
    sum.zero();

    let steps = cube.walk();

    // A plane's place along the split, which is its slot among the writers.
    let writer = steps.position(split);
    for step in steps {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads);
    }

    accumulator.drain(&sum.mul(&a_scale).mul(&b_scale), writer);
    accumulator.source().consumed_by::<D>(dest, cube);
}

/// The sum `over` opens for `a · b`: the register block `block` names, or the plane's fragments
/// where it names none.
#[cube]
fn open_sum<EA: Numeric>(
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
) -> Tile {
    match block {
        Some(block) => over.register_accumulator::<EA>(a, b, block, Semiring::SumProd),
        None => over.accumulator::<EA>(a, b, Semiring::SumProd),
    }
}
