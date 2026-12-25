use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::stage::Pipelining;
use cubecl::tune::Work;

/// The share of the time a worker's streams could hide that a walk the units fill hides while it
/// holds one stage in flight, or at any depth while it decodes what it reads.
const UNITS_ONE_STAGE_OVERLAP: f64 = 0.3;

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
    /// plane's units it reaches at once. In a walk the units fill, a packed operand the planes
    /// decode as they load its fragments is counted at the element they decode it into, reflecting
    /// the per-plane decode work.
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
    /// What the units compute on what they read before contracting it, its operands' costliest:
    /// what the fill computes before the stage holds it ([`StagedOperand::stage_fill`]), or a
    /// decode the planes run as they load the fragments of an operand the stage holds as stored.
    /// As stored for every kernel that stages nothing.
    ///
    /// [`StagedOperand::stage_fill`]: crate::microkernel::StagedOperand::stage_fill
    pub fill: MoveFill,
}

impl CubeStaging {
    /// The share of the time a worker's streams of work could hide behind one another that this
    /// walk's loads let them hide ([`engine`](Self::engine), [`pipelining`](Self::pipelining),
    /// [`fill`](Self::fill)): an engine moving memory to memory runs beside the units' arithmetic;
    /// the units' own loads overlap only as far as the scheduler and the compiler interleave them,
    /// and a stage loaded ahead into registers is one the compiler is told to load ahead. A walk
    /// the units fill and decode hides as one stage does at any depth: they decode each stage
    /// between its loads and its store, or each fragment as they load it, in the stream of
    /// instructions the contraction issues from, so a stage loaded ahead hides its loads' latency
    /// and none of its decode. A walk an engine fills stays at full overlap whatever its units
    /// decode.
    ///
    /// Provisional: the two loads by units are fit on f16 matmuls of one NVIDIA (L4) and one AMD
    /// (Radeon 8060S) device, a fill stored as it is. A decode by the units is fit on NVFP4
    /// weights: of the Radeon 8060S, whose rings of two and three stages ran no faster than their
    /// prediction at one stage; and of the Radeon AI PRO R9700, whose rings decoding in their fill
    /// ran, at one stage's overlap, within a tenth of the ratio to their prediction its
    /// single-stage boxes ran at, and whose boxes the planes decode at the fragments ran 1.6 to 5
    /// times that ratio. Every other device the units decode on (other RDNA3 parts, wgpu and Metal
    /// devices, NVIDIA's fills by units) and every other decoded format (MXFP4's blocks of 32,
    /// 8-bit codes) take one stage's overlap unmeasured. The engines are not yet measured and stand
    /// at full overlap, one stage in flight included, whose loads are waited as soon as they are
    /// issued.
    pub fn overlap(&self) -> f64 {
        match (
            self.filled_by_units(),
            self.fill,
            self.pipelining.stage_count(),
        ) {
            (false, _, _) => 1.0,
            (true, MoveFill::Decoded { .. }, _) | (true, _, 1) => UNITS_ONE_STAGE_OVERLAP,
            (true, _, _) => 0.9,
        }
    }

    /// Whether the units' own loads fill its stages, rather than an engine moving memory to
    /// memory.
    pub fn filled_by_units(&self) -> bool {
        // The units issue a matrix load's reads themselves, as they issue their own copies.
        matches!(self.engine, CopyEngine::Units | CopyEngine::LoadMatrix)
    }
}

/// Bytes one cube moves through one operand, the stretch of them a plane touches contiguously,
/// and the distinct bytes of the backing operand across the launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalStream {
    pub bytes: u64,
    /// Consecutive bytes a plane touches over the cube's walk: what a memory transaction is filled
    /// from, a line a later stage finishes reading counted as filled.
    pub run_bytes: usize,
    /// Distinct bytes of the backing operand this stream addresses across the whole launch; `None`
    /// when unknown, so predictors fall back to aggregate `demand.bytes`.
    pub operand_bytes: Option<u64>,
}

impl GlobalStream {
    /// A stream moving `bytes` per cube in contiguous runs of `run_bytes`, with no backing operand
    /// size stated.
    ///
    /// # Guarantees
    ///
    /// - Sets `operand_bytes` to `None`, so predictors fall back to aggregate demand until
    ///   [`with_operand_bytes`](Self::with_operand_bytes) supplies the backing operand size.
    pub const fn new(bytes: u64, run_bytes: usize) -> Self {
        Self {
            bytes,
            run_bytes,
            operand_bytes: None,
        }
    }

    /// This stream with `operand_bytes` as the distinct size of its backing operand across the
    /// launch.
    pub const fn with_operand_bytes(self, operand_bytes: u64) -> Self {
        Self {
            operand_bytes: Some(operand_bytes),
            ..self
        }
    }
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
    /// Packed dot products of 8-bit integers, one unit at a time.
    PackedDot,
    /// Packed dot products of 8-bit integers for `packed_dot_count` of every
    /// `packed_dot_count + vector_count` operations, and vector arithmetic for the others, one unit
    /// at a time: a kernel of two products, the first of which alone is rounded.
    PackedDotAndVector {
        packed_dot_count: u32,
        vector_count: u32,
    },
    /// A matrix instruction a plane issues together.
    Matrix,
}

/// Predicted execution time for a single kernel launch, decomposed by hardware resource, in
/// nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize)]
pub struct PredictedTime {
    /// Combined predicted wall time of the launch after accounting for stream overlap, in
    /// nanoseconds.
    pub total_ns: f64,
    /// Predicted arithmetic time at the device's compute rate, in nanoseconds.
    pub compute_ns: f64,
    /// Predicted global memory transfer time at the device's memory bandwidth, in nanoseconds.
    pub memory_ns: f64,
    /// Predicted shared memory transfer time at the device's shared memory bandwidth, in
    /// nanoseconds.
    pub shared_memory_ns: f64,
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
    fn a_fill_the_units_decode_overlaps_as_one_stage_at_any_depth() {
        let single = staging(CopyEngine::Units, Pipelining::SINGLE).overlap();
        for engine in [CopyEngine::Units, CopyEngine::LoadMatrix] {
            for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE] {
                let decoding = CubeStaging {
                    fill: MoveFill::Decoded { value_bits: 4 },
                    ..staging(engine, pipelining)
                };
                assert!(decoding.filled_by_units());
                assert_eq!(decoding.overlap(), single);
            }
        }
    }

    /// A unit-filled walk that converts (rather than decodes) keeps multi-stage overlap.
    #[test]
    fn a_converted_unit_fill_keeps_multi_stage_overlap() {
        let converted = CubeStaging {
            fill: MoveFill::Converted,
            ..staging(CopyEngine::Units, Pipelining::DOUBLE)
        };
        assert_eq!(converted.overlap(), 0.9);
    }

    /// An engine moving the stages overlaps fully whatever the units decode, unmeasured.
    #[test]
    fn an_engine_overlaps_fully_whatever_the_units_decode() {
        for engine in [CopyEngine::AsyncCopy, CopyEngine::Tma] {
            let decoding = CubeStaging {
                fill: MoveFill::Decoded { value_bits: 4 },
                ..staging(engine, Pipelining::DOUBLE)
            };
            assert!(!decoding.filled_by_units());
            assert_eq!(decoding.overlap(), 1.0);
        }
    }

    #[test]
    fn an_engine_overlaps_fully() {
        assert_eq!(staging(CopyEngine::Tma, Pipelining::SINGLE).overlap(), 1.0);
        assert_eq!(
            staging(CopyEngine::AsyncCopy, Pipelining::DOUBLE).overlap(),
            1.0
        );
    }

    #[test]
    fn global_stream_builders_set_operand_bytes() {
        let plain = GlobalStream::new(512, 128);
        assert_eq!(
            plain,
            GlobalStream {
                bytes: 512,
                run_bytes: 128,
                operand_bytes: None,
            }
        );
        assert_eq!(
            plain.with_operand_bytes(4096),
            GlobalStream {
                bytes: 512,
                run_bytes: 128,
                operand_bytes: Some(4096),
            }
        );
    }
}
