use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::stage::Pipelining;
use cubecl::tune::Work;

/// A kernel's performance, estimated: what the kernel a routine prepared asks of a device,
/// counted from its own walk, before any device is known.
///
/// One vocabulary for every routine of every family, so kernels of different routines are
/// compared on the same quantities. It starts from the kernel's grid (its `From<&Grid>`), and
/// each part has one owner, which sets it whole: the problem its [`demand`](Self::demand), the
/// component placing the stage's reads its [`staging`](Self::staging), the microkernel holding
/// the work in its units its [`work`](Self::work). A routine sets what it owns and hands the
/// estimate to its microkernel, which does the same, as the kernel hands down its walk.
///
/// Counts only: every rate, latency and capacity is the device's. A part left unset is a routine
/// that forgot its own.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelEstimate {
    /// Cubes the grid spawns; `None` where the count is only known at launch.
    pub cubes: Option<u64>,
    /// What one cube holds of its worker.
    pub cube: CubeFootprint,
    /// What the problem asks for, whichever routine runs it: its arithmetic, and the bytes its
    /// operands hold, what a kernel reading each byte once would move. The same [`Work`] an
    /// autotune table's roofline is drawn from.
    pub demand: Option<Work>,
    pub staging: Option<CubeStaging>,
    pub work: Option<UnitWork>,
}

/// What one cube holds of its worker, from the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeFootprint {
    pub units: u32,
    /// Bytes of shared memory.
    pub shared_memory: usize,
}

/// How one cube walks its work through global memory: in stages, each loaded while the stages
/// before it compute, then drained.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStaging {
    /// Arithmetic operations one cube performs, the cells it covers past the problem's edge
    /// included.
    pub operations: f64,
    /// What one cube reads over its walk.
    pub reads: Vec<GlobalStream>,
    /// What one cube writes once its walk ends.
    pub writes: Vec<GlobalStream>,
    /// Stages one cube walks.
    pub stages: u64,
    /// Slots its ring holds in shared memory ([`RingShape::slot_count`]): one where it loads a
    /// stage only once the last is computed, more where stages loaded ahead wait in slots.
    ///
    /// [`RingShape::slot_count`]: cubecl::tile::stage::RingShape::slot_count
    pub slot_count: u32,
    /// Atomic adds into shared memory one cube issues as it drains.
    pub drain_atomics: u64,
    /// Bytes one cube reads from shared memory over its walk: every plane's reads of what the
    /// cube staged, each byte counted once for every plane that reads it, however many of the
    /// plane's units it reaches at once.
    pub shared_reads: u64,
    /// Bytes one cube writes into shared memory over its walk: what it stages there, and what
    /// its units exchange through it.
    pub shared_writes: u64,
    /// Stages in flight while one is computed, the computed one included: what interleaves the
    /// loads with the work. One for every kernel that stages nothing.
    pub pipelining: Pipelining,
    /// The engine of the loads the units wait on: the units where they fill any operand of the
    /// stage ([`StagedOperand::stage_engine`]), and for every kernel that stages nothing.
    ///
    /// [`StagedOperand::stage_engine`]: crate::microkernel::StagedOperand::stage_engine
    pub engine: CopyEngine,
    /// What the fill computes on what it reads before the stage holds it, its operands'
    /// costliest ([`StagedOperand::stage_fill`]): as stored for every kernel that stages nothing.
    ///
    /// [`StagedOperand::stage_fill`]: crate::microkernel::StagedOperand::stage_fill
    pub fill: MoveFill,
}

impl CubeStaging {
    /// The share of the time a worker's streams of work could hide behind one another that this
    /// walk's loads let them hide ([`engine`](Self::engine), [`pipelining`](Self::pipelining)):
    /// an engine moving memory to memory runs beside the units' arithmetic; the units' own loads
    /// overlap only as far as the scheduler and the compiler interleave them, and a stage loaded
    /// ahead into registers is one the compiler is told to load ahead.
    ///
    /// Provisional: the two loads by units are fit on f16 matmuls of one NVIDIA (L4) and one AMD
    /// (Radeon 8060S) device, every [`fill`](Self::fill) with the one stored as it is; the
    /// engines are not yet measured and stand at full overlap, one stage in flight included,
    /// whose loads are waited as soon as they are issued.
    pub fn overlap(&self) -> f64 {
        match (self.engine, self.pipelining.stage_count()) {
            // The units issue a matrix load's reads themselves, as they issue their own copies.
            (CopyEngine::Units | CopyEngine::LoadMatrix, 1) => 0.3,
            (CopyEngine::Units | CopyEngine::LoadMatrix, _) => 0.9,
            (CopyEngine::AsyncCopy | CopyEngine::Tma, _) => 1.0,
        }
    }
}

/// Bytes one cube moves through one operand, and the stretch of them a plane touches contiguously.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalStream {
    pub bytes: u64,
    /// Consecutive bytes a plane touches over the cube's walk: what a memory transaction is filled
    /// from, a line a later stage finishes reading counted as filled.
    pub run_bytes: usize,
}

/// What one unit holds of the work and how it computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitWork {
    /// The instructions it runs on, which decide the rate.
    pub instruction: ArithmeticInstruction,
    /// 32-bit registers it keeps its work in: a lower bound, counting what the microkernel keeps
    /// live and not what the compiler adds around it.
    pub registers: u32,
}

impl UnitWork {
    /// 32-bit registers one unit addresses: what it holds past them, the compiler spills to
    /// memory.
    pub const ADDRESSED_REGISTERS: u32 = 256;

    /// Whether it holds more registers than a unit addresses, so that the compiler spills some.
    pub fn spills(&self) -> bool {
        self.registers > Self::ADDRESSED_REGISTERS
    }

    /// This work and `other` held by one unit at once, as a microkernel built from two runs them
    /// one after the other within each step: their registers added, on the instruction both run.
    pub fn beside(self, other: UnitWork) -> UnitWork {
        debug_assert_eq!(
            self.instruction, other.instruction,
            "work held beside other work runs on the same instruction"
        );
        UnitWork {
            instruction: self.instruction,
            registers: self.registers + other.registers,
        }
    }
}

/// Which of the device's arithmetic rates a kernel runs at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithmeticInstruction {
    /// Vector fused multiply-adds, one unit at a time.
    Vector,
    /// A matrix instruction a plane issues together.
    Matrix,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staging(engine: CopyEngine, pipelining: Pipelining) -> CubeStaging {
        CubeStaging {
            operations: 0.0,
            reads: Vec::new(),
            writes: Vec::new(),
            stages: 1,
            slot_count: 1,
            drain_atomics: 0,
            shared_reads: 0,
            shared_writes: 0,
            pipelining,
            engine,
            fill: MoveFill::AsStored,
        }
    }

    #[test]
    fn loads_by_units_one_stage_at_a_time_overlap_least() {
        let single = staging(CopyEngine::Units, Pipelining::SINGLE).overlap();
        let double = staging(CopyEngine::Units, Pipelining::DOUBLE).overlap();
        assert!(single < double);
    }

    #[test]
    fn loads_by_units_overlap_alike_past_one_stage() {
        assert_eq!(
            staging(CopyEngine::Units, Pipelining::TRIPLE).overlap(),
            staging(CopyEngine::Units, Pipelining::DOUBLE).overlap()
        );
    }

    #[test]
    fn an_engine_overlaps_fully() {
        assert_eq!(staging(CopyEngine::Tma, Pipelining::SINGLE).overlap(), 1.0);
        assert_eq!(
            staging(CopyEngine::AsyncCopy, Pipelining::DOUBLE).overlap(),
            1.0
        );
    }
}
