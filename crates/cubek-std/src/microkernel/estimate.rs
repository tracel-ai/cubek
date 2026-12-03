use crate::microkernel::StageFill;
use cubecl::tile::launch::Delivery;
use cubecl::tile::stage::Prefetch;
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
    /// Stages one cube holds at once: one where it loads a stage only once the last is computed,
    /// more where it loads ahead.
    pub stages_in_flight: u32,
    /// Atomic adds into shared memory one cube issues as it drains.
    pub drain_atomics: u64,
    /// Bytes one cube reads from shared memory over its walk: every plane's reads of what the
    /// cube staged, each byte counted once for every plane that reads it, however many of the
    /// plane's units it reaches at once.
    pub shared_reads: u64,
    /// Bytes one cube writes into shared memory over its walk: what it stages there, and what
    /// its units exchange through it.
    pub shared_writes: u64,
    /// The engine that moves what the cube reads into its stages, or into its units' registers
    /// where it stages nothing: the units' own loads for every kernel that does not choose, and
    /// for a stage whose fill decodes an operand the engine would land only as stored.
    pub delivery: Delivery,
    /// Where the next stage waits while this one computes.
    pub prefetch: Prefetch,
    /// What the fill computes on what it reads before the stage holds it: the first decoding
    /// operand's fill, else a conversion where any operand converts, else a copy
    /// ([`StageFill::of_stage`]); as stored for every kernel that stages nothing.
    pub fill: StageFill,
}

impl CubeStaging {
    /// The share [`overlap`](Self::overlap) gives a walk whose units load each stage into its
    /// slot: fit on f16 matmuls of an NVIDIA L4 and an AMD Radeon 8060S.
    pub const UNITS_INTO_SLOTS_OVERLAP: f64 = 0.3;

    /// The share [`overlap`](Self::overlap) gives a walk whose units load the next stage into
    /// registers, or a step's loads a step ahead: fit with
    /// [`UNITS_INTO_SLOTS_OVERLAP`](Self::UNITS_INTO_SLOTS_OVERLAP) on the same devices, a step
    /// ahead standing with registers.
    pub const UNITS_AHEAD_OVERLAP: f64 = 0.9;

    /// The share [`overlap`](Self::overlap) gives a walk an engine fills, which runs beside the
    /// units' arithmetic: not yet measured, at full overlap.
    pub const ENGINE_OVERLAP: f64 = 1.0;

    /// The share of the time a worker's streams of work could hide behind one another that this
    /// walk's loads let them hide ([`delivery`](Self::delivery), [`prefetch`](Self::prefetch)):
    /// an engine moving memory to memory runs beside the units' arithmetic; the units' own loads
    /// overlap only as far as the scheduler and the compiler interleave them, and a stage
    /// prefetched into registers, or a step's loads issued a step ahead, is one the compiler is
    /// told to load ahead.
    ///
    /// Provisional: every [`fill`](Self::fill) stands with the one stored as it is, until the
    /// shares are fit per delivery, prefetch and fill.
    pub fn overlap(&self) -> f64 {
        match (self.delivery, self.prefetch) {
            (Delivery::SyncPerUnit, Prefetch::InSlots) => Self::UNITS_INTO_SLOTS_OVERLAP,
            (Delivery::SyncPerUnit, Prefetch::InRegisters | Prefetch::StepAhead) => {
                Self::UNITS_AHEAD_OVERLAP
            }
            (Delivery::AsyncPerUnit | Delivery::Tma, _) => Self::ENGINE_OVERLAP,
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

    fn staging(delivery: Delivery, prefetch: Prefetch) -> CubeStaging {
        CubeStaging {
            operations: 0.0,
            reads: Vec::new(),
            writes: Vec::new(),
            stages: 1,
            stages_in_flight: 1,
            drain_atomics: 0,
            shared_reads: 0,
            shared_writes: 0,
            delivery,
            prefetch,
            fill: StageFill::AsStored,
        }
    }

    #[test]
    fn loads_by_units_into_slots_overlap_least() {
        let slots = staging(Delivery::SyncPerUnit, Prefetch::InSlots).overlap();
        let registers = staging(Delivery::SyncPerUnit, Prefetch::InRegisters).overlap();
        assert!(slots < registers);
    }

    #[test]
    fn a_step_ahead_overlaps_as_registers_do() {
        assert_eq!(
            staging(Delivery::SyncPerUnit, Prefetch::StepAhead).overlap(),
            staging(Delivery::SyncPerUnit, Prefetch::InRegisters).overlap()
        );
    }

    #[test]
    fn an_engine_overlaps_fully() {
        assert_eq!(
            staging(Delivery::Tma, Prefetch::InSlots).overlap(),
            CubeStaging::ENGINE_OVERLAP
        );
    }
}
