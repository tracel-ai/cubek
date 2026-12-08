use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::stage::FragmentLoads;
use cubecl::tile::{Dimension, Instruction, Region, Space, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// One stage of one plane's tile: `a · b` added into `sum`, the operands staged in shared memory,
/// every instruction step of the stage and every fragment of the plane's grid, through the
/// instruction the sum was opened in.
///
/// `plane` is the plane's region of the stage; `sum`, `a` and `b` are already windowed to it.
///
/// `held` is a dimension the plane's steps walk that this product does not name, which each step
/// takes at its first coordinate: where a stage holds two products over one region, as attention's
/// score and value, each walks its own dimensions and holds the other's. Each leaf reads its window
/// of each operand as `reads` says, its fragments loaded as `fragments` says.
#[cube]
pub fn plane_fragment_microkernel(
    plane: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] held: Option<Dimension>,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] fragments: FragmentLoads,
) {
    KWalk::steps(plane, sum, a, b, held, reads, fragments);
}

/// How a plane walks its steps of `K`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KWalk {
    /// Every step unrolled.
    Unrolled,
    /// The steps walk `K` alone: a runtime loop over them.
    Rolled,
    /// The steps also walk the sum's fragments: a runtime loop along this dimension of `K`, each of
    /// its steps' fragments unrolled.
    Routed(Dimension),
}

impl KWalk {
    /// The walk of a product whose steps take `held` at its first coordinate, out of operands
    /// laid over `a` and `b` into a sum over `sum`. `indexable` says both operands can be read at
    /// a runtime offset, which a fragment in registers cannot.
    fn new(held: Option<Dimension>, indexable: bool, a: &Space, b: &Space, sum: &Space) -> Self {
        if !indexable {
            return KWalk::Unrolled;
        }

        let Some(held) = held else {
            return KWalk::Rolled;
        };

        let long = |space: &Space, dimension| {
            space.contains(dimension)
                && (space.is_dynamic(dimension) || space.extent(dimension) > 1)
        };

        let mut contracted = a.dimensions().filter(|&dimension| {
            dimension != held && long(a, dimension) && long(b, dimension) && !long(sum, dimension)
        });
        match (contracted.next(), contracted.next()) {
            (Some(k), None) => KWalk::Routed(k),
            _ => panic!(
                "KWalk: a product holding {held:?} contracts one dimension of {a:?} and {b:?} into \
                 {sum:?}"
            ),
        }
    }
}

#[cube]
impl KWalk {
    /// Every step contracted straight into `sum`, a grid of fragments in one call, which loads
    /// each operand's fragments once. Each step takes `held` at its first coordinate.
    fn steps(
        plane: &Region,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] held: Option<Dimension>,
        #[comptime] reads: MatmulOperands<MatmulRead>,
        #[comptime] fragments: FragmentLoads,
    ) {
        let (a_shared, b_shared) = (a.is_shared(), b.is_shared());
        let instruction = sum.sum_instruction();
        let walk = comptime!(KWalk::new(
            held,
            a_shared && b_shared && instruction != Instruction::Wgmma,
            &a.space(),
            &b.space(),
            &sum.space()
        ));

        match walk {
            KWalk::Unrolled => {
                for step in KWalk::held_steps(plane, held).unrolled() {
                    KWalk::step(&step, sum, a, b, reads, fragments);
                }
            }
            KWalk::Rolled => {
                for step in KWalk::held_steps(plane, held) {
                    KWalk::step(&step, sum, a, b, reads, fragments);
                }
            }
            KWalk::Routed(k) => {
                let depth = KWalk::held_steps(plane, held).total()
                    / KWalk::held_steps(plane, held).routed(k, 0usize).total();
                for k_step in 0..depth {
                    for step in KWalk::held_steps(plane, held).routed(k, k_step).unrolled() {
                        KWalk::step(&step, sum, a, b, reads, fragments);
                    }
                }
            }
        }
    }

    /// The steps `plane`'s walk takes, each at `held`'s first coordinate.
    fn held_steps(plane: &Region, #[comptime] held: Option<Dimension>) -> Walk {
        match held {
            Some(dimension) => plane.walk().routed(dimension, 0usize),
            None => plane.walk(),
        }
    }

    /// One step of [`steps`](Self::steps).
    fn step(
        step: &Region,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
        #[comptime] fragments: FragmentLoads,
    ) {
        let mut step = plane_step(step, sum, a, b, reads);
        step.sum.mma_loading(&step.lhs, &step.rhs, fragments)
    }
}

/// One step of a plane's walk of `K`: the accumulator's window at it and the factors it
/// contracts, each read as `reads` says.
#[derive(CubeType)]
pub(crate) struct PlaneStep {
    pub sum: Tile,
    pub lhs: Tile,
    pub rhs: Tile,
}

/// The [`PlaneStep`] at `step` of a plane contracting `a · b` into `sum`.
#[cube]
pub(crate) fn plane_step(
    step: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) -> PlaneStep {
    let sum = sum.at(step);
    let rhs = MatmulRead::leaf(&sum, &b.at(step), reads.rhs);
    let lhs = MatmulRead::leaf(&sum, &a.at(step), reads.lhs);
    PlaneStep { sum, lhs, rhs }
}
