use crate::matmul::{MatmulOperand, MatmulOperands, MatmulStage, MatmulWorkItem};
use cubecl::tile::Space;
use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::stage::{FragmentLoads, Pipelining, RingShape};
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream};

/// How a kernel's cubes stage their boxes through `K`, as the component that places the stage's
/// reads states it: a staged cube for its ring, a routine for its own planes' or units' steps.
///
/// The value that component builds in its `estimate`; [`staging`](Self::staging) is the estimate's
/// staging it counts, written once for every one of them.
///
/// # Assumptions
///
/// - Every space its functions take names `M`, `N` and `K`, each whole or split into its blocks
///   and their inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulStagingCount {
    /// Elements of `K` one stage covers.
    pub depth: usize,
    /// Slots a cube's ring holds in shared memory.
    pub slot_count: u32,
    /// Stages in flight while one is contracted, that one included.
    pub pipelining: Pipelining,
    /// Elements of each operand a plane touches contiguously over the cube's walk: a line a later
    /// stage finishes reading is one the cache still holds.
    pub runs: MatmulOperands<usize>,
    /// Times one cube reads each element of its box of each operand: once where it stages the box
    /// for all its units, once per unit that reads it where each reads its own; for the output,
    /// the passes a cube makes over it.
    pub readers: MatmulOperands<u64>,
    /// Atomic adds into shared memory one cube issues as it drains.
    pub drain_atomics: u64,
    /// The engine of the loads the units wait on: the units' own unless the cube's operands are
    /// moved by another.
    pub engine: CopyEngine,
    /// What the units compute on what they read before contracting it, as the staging states it
    /// ([`CubeStaging::fill`]): a copy unless the cube's operands say otherwise.
    pub fill: MoveFill,
    /// Distinct bytes of each backing operand across the launch, when known.
    pub operand_bytes: MatmulOperands<Option<u64>>,
}

impl MatmulStagingCount {
    /// What a cube staging the space `cube_space` through a ring laid out as `ring` a step of
    /// `stage` at a time counts, bound in the order `orders` says: both operands read once a cube,
    /// in runs along their contiguous dimension over the whole walk, and the output written once
    /// in runs of `out_run` elements, its stages filled by the units' own loads copying what they
    /// read.
    ///
    /// # Assumptions
    ///
    /// - `ring` holds at least one stage in flight.
    ///
    /// # Panics
    ///
    /// On a ring holding no stage in flight.
    pub fn new(
        cube_space: &Space,
        stage: &MatmulStage,
        orders: MatmulOperands<BindingOrder>,
        ring: RingShape,
        out_run: usize,
    ) -> Self {
        Self {
            depth: MatmulStage::spanned(stage.space(), K),
            slot_count: ring.slot_count as u32,
            pipelining: Pipelining {
                in_flight_stage_count: core::num::NonZeroUsize::new(ring.in_flight)
                    .expect("a ring holds a stage in flight"),
                fragments: FragmentLoads::Whole,
            },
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
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            operand_bytes: MatmulOperands::all(None),
        }
    }

    /// What one cube staging the space `cube_space` this way moves and computes for `item`: it
    /// reads its box's rows of the lhs and columns of the rhs over the `K` its stages cover, as
    /// many times over as each has readers, and passes over its box of the output as many times
    /// as the output has readers. A box the problem's edge cuts short is still read, computed and
    /// written whole, since that is what its cube spends.
    pub fn staging(&self, item: &MatmulWorkItem, cube_space: &Space) -> CubeStaging {
        let boxes = self.boxes(cube_space);
        let stream = |operand: MatmulOperand| {
            let size = item.elements.get(operand).size();
            GlobalStream {
                bytes: self.readers.get(operand) * boxes.get(operand) * size as u64,
                run_bytes: self.runs.get(operand) * size,
                operand_bytes: self.operand_bytes.get(operand),
            }
        };
        let reads = vec![stream(MatmulOperand::Lhs), stream(MatmulOperand::Rhs)];
        let writes = vec![stream(MatmulOperand::Out)];
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: 2.0 * (boxes.lhs * MatmulStage::spanned(cube_space, N) as u64) as f64,
            reads,
            writes,
            stages: self.stages(cube_space),
            slot_count: self.slot_count,
            drain_atomics: self.drain_atomics,
            pipelining: self.pipelining,
            engine: self.engine,
            fill: self.fill,
        }
    }

    /// Values of each operand one cube walks over the space `cube_space`, each read once: its box's
    /// rows of the lhs and columns of the rhs over the `K` its stages cover, and its box of the
    /// output.
    pub fn boxes(&self, cube_space: &Space) -> MatmulOperands<u64> {
        let [rows, columns] =
            [M, N].map(|dimension| MatmulStage::spanned(cube_space, dimension) as u64);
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
        MatmulStage::spanned(cube_space, K).div_ceil(self.depth.max(1)) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{
        MatmulDestination, MatmulDimensions, MatmulLayout, MatmulReading, MatmulRows,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::matmul_dimensions::{KB, KI, MB, MI, NB, NI};
    use cubek_std::microkernel::OperandSource;

    /// A space whose blocks split every dimension stages as the same space unsplit does: the same
    /// boxes, runs and stages: a row lhs read in runs of the whole of `K` the cube walks and a row
    /// rhs in runs of the stage's two blocks of `N`, where reading `M`, `N` or `K` alone would find
    /// none, and their insides alone one block.
    #[test]
    fn a_block_split_space_stages_as_its_unsplit_space() {
        let f16 = ElemType::Float(FloatKind::F16);
        let staging = |space: &Space, stage: &Space, dimensions| {
            let stage = MatmulStage::new(stage.clone(), dimensions);
            let ring = RingShape {
                in_flight: 1,
                slot_count: 2,
                held: false,
            };
            let orders = MatmulOperands::all(BindingOrder::Stated);
            let item = MatmulWorkItem {
                elements: MatmulOperands::all(f16),
                sum: ElemType::Float(FloatKind::F32),
                layouts: MatmulOperands::all(MatmulLayout::Row),
                blocks: None,
                rows: MatmulRows::Tiled,
                destination: MatmulDestination::Buffer,
                dimensions,
                reading: MatmulReading::AsStored,
                sources: MatmulOperands::all(OperandSource::Direct),
            };
            MatmulStagingCount::new(space, &stage, orders, ring, 1).staging(&item, space)
        };
        let plain = staging(
            &Space::new(&[(M, 16), (N, 64), (K, 256)]),
            &Space::new(&[(M, 16), (N, 64), (K, 32)]),
            MatmulDimensions::MNK,
        );
        let split = staging(
            &Space::new(&[(MB, 1), (MI, 16), (NB, 2), (NI, 32), (KB, 8), (KI, 32)]),
            &Space::new(&[(MB, 1), (MI, 16), (NB, 2), (NI, 32), (KB, 1), (KI, 32)]),
            MatmulDimensions::INSIDE_BLOCKS,
        );
        assert_eq!(split, plain);
        assert_eq!(plain.reads[0].run_bytes, 256 * f16.size());
        assert_eq!(plain.reads[1].run_bytes, 64 * f16.size());
    }
}
