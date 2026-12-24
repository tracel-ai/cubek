use super::plan::CubeStagedIntegerPlan;
use super::resolved::{
    CubeStagedIntegerMatmulResolution, CubeStagedIntegerMatmulResolved, CubeStagedIntegerWalk,
};
use super::settings::CubeStagedIntegerMatmulMicrokernelSettings;
use crate::matmul::cube::MatmulCubeSpace;
use crate::matmul::cube::staged_registers::BoxSide;
use crate::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulRows, MatmulStage, MatmulStagingCount,
    MatmulStatement, MatmulWorkItem,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::quant::scheme::{QuantStore, QuantValue};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::{RingFill, RingRoom, RingShape};
use cubecl::tile::{Dimension, Space, StageStorage};
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::KB;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, RingLayout, StagedOperand,
    UnitWork,
};
use cubek_std::{Hardware, UNIT_REGISTERS};

/// The element the words of packed codes are read in.
const WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// A box of the output one cube owns, the 8-bit codes of both operands staged as they are stored
/// for its units, each summing the block of cells it is dealt in its registers.
///
/// A unit takes four products in one packed integer dot product, sums a scale block of them in an
/// integer and brings the sum under its two scales once, so it computes on no value an input is
/// decoded into and a stage holds a quarter of what one of floats does. It asks for no matrix
/// instruction and no plane operation, only barriers and shared memory; a device without the
/// instruction runs the same sum out of others.
///
/// It serves two inputs both stored in 8-bit integers along `K`, and quantizes none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerMatmulMicrokernel {
    plan: CubeStagedIntegerPlan,
}

impl CubeStagedIntegerMatmulMicrokernel {
    /// Signed 8-bit integers one word holds: the values of `K` one of its steps along `K` covers in
    /// the space its statement plans on.
    pub const VALUES_PER_WORD: usize = 4;

    /// What a work item holding every row whole is declined with.
    pub const ROWS_HELD_WHOLE: Decline = Decline::Unserved {
        why: "a cube staging codes for its units cuts the rows into boxes",
    };

    /// What a work item with a float input is declined with.
    pub const FLOAT_INPUT: Decline = Decline::Unserved {
        why: "a cube staging codes for its units multiplies integers, so it serves two inputs its \
              caller quantized, and no float one",
    };

    /// What a work item whose inputs hold other values than 8-bit integers is declined with.
    pub const OTHER_THAN_8_BIT_INTEGERS: Decline = Decline::Unserved {
        why: "the packed integer dot product multiplies signed 8-bit integers, four to a u32 word",
    };

    /// What a work item whose inputs lie otherwise than in rows of words along `K` is declined with.
    pub const WORDS_ACROSS_K: Decline = Decline::Unserved {
        why: "a cube staging codes for its units reads both inputs in rows of whole words along \
              K, each under a scale a block of whole words",
    };

    /// The dimensions its routine's cubes take their boxes along.
    pub fn box_dimensions(&self) -> Vec<Dimension> {
        self.plan.box_dimensions()
    }

    /// The units one plane of its cubes is launched as wide as.
    pub fn plane_width(&self) -> usize {
        self.plan.plane_width()
    }

    /// This microkernel as `hw` runs it for `item`, one of its stages covering `stage`.
    ///
    /// # Guarantees
    ///
    /// - A slot is counted at no fewer bytes than its stages declare at any width an operand binds
    ///   at, and the ring at one for every stage in flight.
    pub fn resolve(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        stage: &MatmulStage,
    ) -> CubeStagedIntegerMatmulResolution {
        let storage = self.plan.storage(stage.space());
        let stage_bytes = MatmulOperand::INPUTS
            .into_iter()
            .map(|operand| {
                let source = item.sources.get(operand);
                let codes = self.staged_codes(stage, operand);
                let scales = self.staged_scales(stage, operand);
                codes.bytes(hw, source, &storage) * stage.blocks_of(operand)
                    + scales.bytes(hw, source, &StageStorage::STRIDED)
            })
            .sum();
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw.shared_memory_budget(),
        };
        CubeStagedIntegerMatmulResolution {
            walk: CubeStagedIntegerMatmulResolved::new(CubeStagedIntegerWalk {
                block: self.plan.block,
                output: [self.plan.dimensions.m, self.plan.dimensions.n],
                pipelining: self.plan.pipelining,
                room,
            }),
            storage,
            ring: RingLayout::new(room, self.plan.pipelining, RingFill::Unheld),
        }
    }
}

impl core::fmt::Display for CubeStagedIntegerMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for CubeStagedIntegerMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeStagedIntegerMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str = "a cube staging codes for its units asks nothing of the device's \
                                   instructions";

    /// Its [`RACED`](CubeStagedIntegerMatmulMicrokernelSettings::RACED) boxes, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// Tiled rows, and two inputs in rows of whole `u32` words of signed 8-bit integers along `K`.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        if item.rows != MatmulRows::Tiled {
            return Err(Self::ROWS_HELD_WHOLE);
        }
        let packings = item.packings();
        let (Some(lhs), Some(rhs)) = (packings.lhs, packings.rhs) else {
            return Err(Self::FLOAT_INPUT);
        };
        if ![lhs, rhs].iter().all(holds_8_bit_integers) {
            return Err(Self::OTHER_THAN_8_BIT_INTEGERS);
        }
        match in_words(item) {
            Some(_) => Ok(()),
            None => Err(Self::WORDS_ACROSS_K),
        }
    }

    fn candidates(
        _hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        in_words(item)
            .and_then(|blocks| CubeStagedIntegerPlan::new(settings, item, blocks))
            .map(|plan| Self { plan })
            .into_iter()
    }

    fn vectorize(&self, _: &MatmulCubeSpace, vectorization: &mut Vectorization<MatmulOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
        }
    }

    /// Its ring: both operands' words and scales read once a cube and staged as they are stored,
    /// every plane reading its rows and columns of them back; and its units' vector arithmetic.
    ///
    /// # Assumptions
    ///
    /// - `cube_space` counts `K` in words, as the microkernel's statement does.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let stage = self.stage_of(cube_space);
        let in_flight = self.plan.pipelining.stage_count();
        let ring = RingShape {
            in_flight,
            slot_count: in_flight,
            held: false,
        };
        let columns = MatmulStage::spanned(stage.space(), self.plan.dimensions.n);
        let count =
            MatmulStagingCount::new(&cube_space.space, &stage, self.plan.orders(), ring, columns);
        let words = count.boxes(&cube_space.space);
        let mut staging = count.staging(item, &cube_space.space);
        let [lhs, rhs] = [
            (MatmulOperand::Lhs, words.lhs),
            (MatmulOperand::Rhs, words.rhs),
        ]
        .map(|(operand, words)| self.bytes_of_words(operand, words));
        for (stream, bytes) in staging.reads.iter_mut().zip([lhs, rhs]) {
            stream.bytes = bytes;
        }
        let planes = |side: &BoxSide| (side.plane_count * side.block_plane_count) as u64;
        staging.operations *= Self::VALUES_PER_WORD as f64;
        staging.shared_writes = lhs + rhs;
        staging.shared_reads = lhs * planes(&self.plan.columns) + rhs * planes(&self.plan.rows);
        estimate.staging = Some(staging);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.plan.registers_per_unit().min(UNIT_REGISTERS),
        });
    }
}

impl MatmulMicrokernel for CubeStagedIntegerMatmulMicrokernel {
    fn statement(&self) -> MatmulStatement {
        self.plan.statement()
    }
}

impl CubeStagedIntegerMatmulMicrokernel {
    /// The words of `operand` one stage holds of one of its scale blocks.
    fn staged_codes(&self, stage: &MatmulStage, operand: MatmulOperand) -> StagedOperand {
        let dimensions = operand.dims().map(|dim| self.plan.dimensions.of(dim));
        let space = stage.space().subspace(&dimensions);
        StagedOperand::new(WORD, space, self.plan.dimensions.k).with_scales_beside()
    }

    /// The scales of `operand` one stage holds, a row of them a row of its words.
    fn staged_scales(&self, stage: &MatmulStage, operand: MatmulOperand) -> StagedOperand {
        let (element, rows) = match operand {
            MatmulOperand::Lhs => (self.plan.block.row_scale, self.plan.dimensions.m),
            _ => (self.plan.block.column_scale, self.plan.dimensions.n),
        };
        let space = stage.space().subspace(&[rows, KB]);
        StagedOperand::new(element, space, KB).with_scales_beside()
    }

    /// Bytes `word_count` words of `operand` hold with their scales.
    fn bytes_of_words(&self, operand: MatmulOperand, word_count: u64) -> u64 {
        let scale = match operand {
            MatmulOperand::Lhs => self.plan.block.row_scale,
            _ => self.plan.block.column_scale,
        };
        let scale_count = word_count / self.plan.scale_word_count as u64;
        word_count * WORD.size() as u64 + scale_count * scale.size() as u64
    }

    /// The box one stage holds of `cube_space`.
    fn stage_of(&self, cube_space: &MatmulCubeSpace) -> MatmulStage {
        let extents: Vec<_> = cube_space
            .space
            .extents()
            .map(|(dimension, extent)| match dimension {
                KB => (dimension, self.plan.stage_block_count.get()),
                dimension => (dimension, extent),
            })
            .collect();
        MatmulStage::new(Space::new(&extents), self.plan.dimensions)
    }
}

/// The product's space with `K` counted in words, each of its inputs read a whole word at a time.
fn in_words(item: &MatmulWorkItem) -> Option<MatmulBlocks> {
    item.blocks.and_then(|blocks| blocks.in_words())
}

/// Whether `packing` holds signed 8-bit integers in `u32` words.
fn holds_8_bit_integers(packing: &Packing) -> bool {
    matches!(packing.scheme.value, QuantValue::Q8S | QuantValue::Q8F)
        && matches!(packing.scheme.store, QuantStore::PackedU32(_))
}
