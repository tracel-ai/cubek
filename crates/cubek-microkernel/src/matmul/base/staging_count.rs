use crate::matmul::{MatmulOperand, MatmulOperands, MatmulStage, MatmulWorkItem};
use cubecl::tile::Space;
use cubecl::tile::launch::Delivery;
use cubecl::tile::stage::Prefetch;
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, StageFill, StageRing};

/// How a kernel's cubes stage their boxes through `K`, as the component that places the stage's
/// reads states it: a staged cube for its ring, a routine for its own planes' or units' steps.
///
/// The value that component builds in its `estimate`; [`count`](Self::count) sets the estimate's
/// staging from it, written once for every one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulStagingCount {
    /// Elements of `K` one stage covers.
    pub depth: usize,
    /// Stages a cube holds at once.
    pub stages_in_flight: u32,
    /// Elements of each operand a plane touches contiguously over the cube's walk: a line a later
    /// stage finishes reading is one the cache still holds.
    pub runs: MatmulOperands<usize>,
    /// Times one cube reads each element of its box of each operand: once where it stages the box
    /// for all its units, once per unit that reads it where each reads its own; for the output,
    /// the passes a cube makes over it.
    pub readers: MatmulOperands<u64>,
    /// Atomic adds into shared memory one cube issues as it drains.
    pub drain_atomics: u64,
    /// The engine that fills the stages: the units' own loads unless the cube chooses another.
    pub delivery: Delivery,
    /// Where the next stage waits while this one is contracted: the ring's.
    pub prefetch: Prefetch,
    /// What the fill computes on what it reads before the stage holds it: a copy unless the
    /// cube's operands say otherwise.
    pub fill: StageFill,
}

impl MatmulStagingCount {
    /// What a cube staging the space `cube_space` through `ring` a step of `stage` at a time
    /// counts, bound in the order `orders` says: both operands read once a cube, in runs along
    /// their contiguous dimension over the whole walk, and the output written once in runs of
    /// `out_run` elements, its stages filled by the units' own loads copying what they read,
    /// prefetched as the ring says.
    pub fn new(
        cube_space: &Space,
        stage: &MatmulStage,
        orders: MatmulOperands<BindingOrder>,
        ring: &StageRing,
        out_run: usize,
    ) -> Self {
        Self {
            depth: stage.extent(K),
            stages_in_flight: ring.stages_in_flight.get() as u32,
            runs: MatmulOperands {
                lhs: stage.walk_run(cube_space, MatmulOperand::Lhs, orders),
                rhs: stage.walk_run(cube_space, MatmulOperand::Rhs, orders),
                out: out_run,
            },
            readers: MatmulOperands {
                lhs: 1,
                rhs: 1,
                out: 1,
            },
            drain_atomics: 0,
            delivery: Delivery::SyncPerUnit,
            prefetch: ring.prefetch,
            fill: StageFill::AsStored,
        }
    }

    /// Set `estimate`'s staging to what one cube staging the space `cube_space` this way
    /// moves and computes for `item`: it reads its box's rows of the lhs and columns of the rhs
    /// over the `K` its stages cover, as many times over as each has readers, and passes over its
    /// box of the output as many times as the output has readers. A box the problem's edge cuts
    /// short is still read, computed and written whole, since that is what its cube spends.
    pub fn count(&self, item: &MatmulWorkItem, cube_space: &Space, estimate: &mut KernelEstimate) {
        let boxes = self.boxes(cube_space);
        let stream = |operand: MatmulOperand| {
            let size = item.elements.get(operand).size();
            GlobalStream {
                bytes: self.readers.get(operand) * boxes.get(operand) * size as u64,
                run_bytes: self.runs.get(operand) * size,
            }
        };
        let reads = vec![stream(MatmulOperand::Lhs), stream(MatmulOperand::Rhs)];
        let writes = vec![stream(MatmulOperand::Out)];
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (boxes.lhs * cube_space.extent(N) as u64) as f64,
            reads,
            writes,
            stages: self.stages(cube_space),
            stages_in_flight: self.stages_in_flight,
            drain_atomics: self.drain_atomics,
            delivery: self.delivery,
            prefetch: self.prefetch,
            fill: self.fill,
        });
    }

    /// Values of each operand one cube walks over the space `cube_space`, each read once: its box's
    /// rows of the lhs and columns of the rhs over the `K` its stages cover, and its box of the
    /// output.
    pub fn boxes(&self, cube_space: &Space) -> MatmulOperands<u64> {
        let (rows, columns) = (cube_space.extent(M) as u64, cube_space.extent(N) as u64);
        let depth = self.stages(cube_space) * self.depth as u64;
        MatmulOperands {
            lhs: rows * depth,
            rhs: depth * columns,
            out: rows * columns,
        }
    }
}

impl MatmulStagingCount {
    /// Stages one cube walks over the `K` of the space `cube_space`.
    fn stages(&self, cube_space: &Space) -> u64 {
        cube_space.extent(K).div_ceil(self.depth.max(1)) as u64
    }
}
