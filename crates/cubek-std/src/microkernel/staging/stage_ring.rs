use crate::Hardware;
use crate::microkernel::{StageFill, StagedOperand};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Prefetch;

/// How a walk through shared memory holds its stages: a staged cube's, or each plane's own,
/// whatever operands it stages.
///
/// One stage in flight fills a stage and contracts it, two cube barriers a step. Two fill the next
/// stage before contracting this one, at twice the shared memory. Where the next stage waits while
/// this one is contracted is [`prefetch`](Self::prefetch). The tile DSL drives every depth through
/// one schedule each, so neither is a kernel of its own. Who fills the stages is the microkernel's
/// own question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageRing {
    /// Stages the ring holds at once.
    pub stages_in_flight: NonZeroUsize,
    /// Where the next stage's loads wait while this one is contracted: in its own slot, the
    /// whole fill running before the contraction of the stage before it (the tile DSL's
    /// `Stages::pipelined`), or in registers, each unit reading its share of the next stage before
    /// the contraction and writing it into its slot after (the tile DSL's `Stages::prefetched`).
    pub prefetch: Prefetch,
}

impl StageRing {
    /// A stage filled and then contracted.
    pub const SINGLE: Self = Self {
        stages_in_flight: NonZeroUsize::new(1).unwrap(),
        prefetch: Prefetch::InSlots,
    };

    /// The next stage filled while this one is contracted.
    pub const DOUBLE: Self = Self {
        stages_in_flight: NonZeroUsize::new(2).unwrap(),
        prefetch: Prefetch::InSlots,
    };

    /// The next two stages filled while this one is contracted: what a fill that runs beside the
    /// contraction, the TMA engine's, keeps ahead of it.
    pub const TRIPLE: Self = Self {
        stages_in_flight: NonZeroUsize::new(3).unwrap(),
        prefetch: Prefetch::InSlots,
    };

    /// One stage, the next held in registers while it is contracted.
    pub const SINGLE_THROUGH_REGISTERS: Self = Self {
        stages_in_flight: NonZeroUsize::new(1).unwrap(),
        prefetch: Prefetch::InRegisters,
    };

    /// Two stages, the next held in registers while this one is contracted.
    pub const DOUBLE_THROUGH_REGISTERS: Self = Self {
        stages_in_flight: NonZeroUsize::new(2).unwrap(),
        prefetch: Prefetch::InRegisters,
    };

    /// One stage of the one operand staged, the other operand, read where it lies, loaded a step
    /// ahead of the contraction reading it.
    pub const SINGLE_STEP_AHEAD: Self = Self {
        stages_in_flight: NonZeroUsize::new(1).unwrap(),
        prefetch: Prefetch::StepAhead,
    };

    /// This ring with the next stage waiting in its own slot.
    pub fn in_slots(self) -> Self {
        Self {
            prefetch: Prefetch::InSlots,
            ..self
        }
    }

    /// Bytes of shared memory the ring holds, one stage holding `stage_bytes`.
    pub fn bytes(&self, stage_bytes: usize) -> usize {
        self.stages_in_flight.get() * stage_bytes
    }

    /// Times a walk through the ring expands the body it runs on each stage, so the copies of
    /// whatever shared memory that body declares: once a slot in the laps that fill ahead and
    /// once a slot in the last, except for one slot filled in place, which has no laps ahead.
    pub fn bodies(&self) -> usize {
        match (self.prefetch, self.stages_in_flight.get()) {
            (Prefetch::InSlots | Prefetch::StepAhead, 1) => 1,
            (_, slots) => 2 * slots,
        }
    }

    /// The ring that fills stages of `operands` on a cube of `units` units: this one, prefetching
    /// into its slots where the tile DSL would refuse to hold the next stage in registers. A
    /// decline is made at expansion, where it is a launch that writes nothing; so every setting
    /// runs on every problem, and where it resolves to another's ring it compiles that one's
    /// launch.
    ///
    /// Asked before the operands' widths are settled, so each operand's share is its most over
    /// every width it could bind at: the powers of two up to the widest line `hw` reads.
    ///
    /// An operand whose fill converts it ([`StageFill::Converted`]) is not carried by the register
    /// prefetch: its ring prefetches into its slots. One whose fill decodes a packed input
    /// ([`StageFill::Decoded`]) is, counted as the packed words and scale words the tile DSL
    /// holds of it.
    ///
    /// The tile DSL holds one stage ahead in registers, so a ring of more than two stages would
    /// leave the slots past the second idle; and it holds at most [`Prefetch::fits_registers`] registers a
    /// unit of every operand's stage ([`StagedOperand::most_prefetched`]). It holds the next stage
    /// in registers only of stages of both operands, and leads the steps of the operand read
    /// where it lies only out of one stage of the other.
    pub fn resolve(self, hw: &Hardware, operands: &[StagedOperand], units: usize) -> Self {
        if operands
            .iter()
            .any(|operand| operand.fill == StageFill::Converted)
        {
            return self.in_slots();
        }
        let held = operands
            .iter()
            .map(|operand| operand.most_prefetched(hw, units))
            .sum();
        let fits = Prefetch::fits_registers(held);
        let (depth, staged) = (self.stages_in_flight.get(), operands.len());
        let admitted = match self.prefetch {
            Prefetch::InSlots => true,
            Prefetch::InRegisters => depth <= 2 && staged == 2 && fits,
            Prefetch::StepAhead => depth == 1 && staged == 1 && fits,
        };
        match admitted {
            true => self,
            false => self.in_slots(),
        }
    }
}

/// Nothing for a single stage filled in its slot, so the settings that hold one keep their names.
impl core::fmt::Display for StageRing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.stages_in_flight.get() {
            1 => {}
            stages => write!(f, " stages_in_flight={stages}")?,
        }
        match self.prefetch {
            Prefetch::InSlots => Ok(()),
            Prefetch::InRegisters => write!(f, " prefetch=registers"),
            Prefetch::StepAhead => write!(f, " prefetch=step-ahead"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices;
    use crate::matmul_dimensions::{K, M, N};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Space};

    /// A small stage of both operands of a product in `f16`, which fits in registers.
    fn small_stage() -> [StagedOperand; 2] {
        let operand = |dimensions: [(Dimension, usize); 2]| StagedOperand {
            element: ElemType::Float(FloatKind::F16),
            space: Space::new(&dimensions),
            innermost: dimensions[1].0,
            fill: StageFill::AsStored,
            contraction: None,
        };
        [operand([(M, 16), (K, 16)]), operand([(K, 16), (N, 16)])]
    }

    /// The register prefetch does not carry an operand its fill converts, so its ring keeps the
    /// slots.
    #[test]
    fn an_operand_converted_by_its_fill_prefetches_into_its_slots() {
        let [lhs, rhs] = small_stage();
        let converted = [
            StagedOperand {
                fill: StageFill::Converted,
                ..lhs
            },
            rhs,
        ];
        assert_eq!(
            StageRing::DOUBLE_THROUGH_REGISTERS.resolve(&devices::m2_pro(), &converted, 128),
            StageRing::DOUBLE
        );
    }

    /// The register prefetch carries an operand its fill decodes, so its ring keeps the registers,
    /// on a GPU of each plane width and on a CPU.
    #[test]
    fn an_operand_decoded_by_its_fill_prefetches_in_registers() {
        let [lhs, rhs] = small_stage();
        let decoded = [lhs, rhs.decoded_by_fill(4)];
        for hw in [
            devices::m2_pro(),
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::h100(),
            devices::cpu_12(),
        ] {
            assert_eq!(
                StageRing::DOUBLE_THROUGH_REGISTERS.resolve(&hw, &decoded, 128),
                StageRing::DOUBLE_THROUGH_REGISTERS,
                "{hw:?}"
            );
        }
    }

    /// A decoded operand counts its packed words and a scale word a line, as the tile DSL holds
    /// them: far less than the values it is decoded into.
    #[test]
    fn a_decoded_operand_counts_its_words_and_scale_words() {
        let [_, rhs] = small_stage();
        let hw = devices::strix_halo();
        let decoded = rhs.clone().decoded_by_fill(4);
        assert!(decoded.most_prefetched(&hw, 32) < rhs.most_prefetched(&hw, 32));
    }

    /// The tile DSL holds one stage ahead in registers and refuses a deeper ring at expansion,
    /// where the decline is a launch that writes nothing: a deeper ring keeps its depth and
    /// prefetches into its slots instead.
    #[test]
    fn a_ring_deeper_than_two_prefetches_into_its_slots() {
        let deep = |prefetch| StageRing {
            stages_in_flight: NonZeroUsize::new(3).unwrap(),
            prefetch,
        };
        let resolved = deep(Prefetch::InRegisters).resolve(&devices::m2_pro(), &small_stage(), 128);
        assert_eq!(resolved, deep(Prefetch::InSlots));
        assert_eq!(
            StageRing::DOUBLE_THROUGH_REGISTERS.resolve(&devices::m2_pro(), &small_stage(), 128),
            StageRing::DOUBLE_THROUGH_REGISTERS
        );
    }

    /// What the tile DSL's walks expand: one body for a single slot filled in place, and two a slot
    /// otherwise. The first three are what the hypercube attention backward's compiled kernels
    /// hold in shared memory, on CUDA.
    #[test]
    fn a_walk_expands_its_body_once_a_slot_ahead_and_once_a_slot_last() {
        assert_eq!(StageRing::SINGLE.bodies(), 1);
        assert_eq!(StageRing::SINGLE_THROUGH_REGISTERS.bodies(), 2);
        assert_eq!(StageRing::DOUBLE.bodies(), 4);
        assert_eq!(StageRing::DOUBLE_THROUGH_REGISTERS.bodies(), 4);
    }

    /// The tile DSL leads the steps of the operand read where it lies only out of one stage of the
    /// other, decoded or as stored: the ring keeps its lead for one staged operand and fills its
    /// slot for two.
    #[test]
    fn a_step_ahead_ring_leads_one_staged_operand() {
        let [lhs, rhs] = small_stage();
        let hw = devices::strix_halo();
        assert_eq!(
            StageRing::SINGLE_STEP_AHEAD.resolve(&hw, &[rhs.clone().decoded_by_fill(4)], 128),
            StageRing::SINGLE_STEP_AHEAD
        );
        assert_eq!(
            StageRing::SINGLE_STEP_AHEAD.resolve(&hw, &[lhs, rhs], 128),
            StageRing::SINGLE
        );
    }

    /// A lead of steps holds one stage: a deeper ring fills its slots.
    #[test]
    fn a_step_ahead_ring_deeper_than_one_fills_its_slots() {
        let [_, rhs] = small_stage();
        let deep = StageRing {
            stages_in_flight: NonZeroUsize::new(2).unwrap(),
            prefetch: Prefetch::StepAhead,
        };
        assert_eq!(
            deep.resolve(&devices::strix_halo(), &[rhs], 128),
            StageRing::DOUBLE
        );
    }

    /// The tile DSL holds the next stage in registers only of stages of both operands: with one
    /// read where it lies, the ring fills its slots.
    #[test]
    fn a_register_ring_of_one_staged_operand_fills_its_slots() {
        let [_, rhs] = small_stage();
        assert_eq!(
            StageRing::SINGLE_THROUGH_REGISTERS.resolve(&devices::strix_halo(), &[rhs], 128),
            StageRing::SINGLE
        );
    }

    /// A lead of steps expands its body once, as its one slot filled in place does.
    #[test]
    fn a_step_ahead_ring_expands_its_body_once() {
        assert_eq!(StageRing::SINGLE_STEP_AHEAD.bodies(), 1);
    }

    /// A setting names its lead of steps.
    #[test]
    fn a_step_ahead_ring_names_its_lead() {
        assert_eq!(
            StageRing::SINGLE_STEP_AHEAD.to_string(),
            " prefetch=step-ahead"
        );
    }
}
