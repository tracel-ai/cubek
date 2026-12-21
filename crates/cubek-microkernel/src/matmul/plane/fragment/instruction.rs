use crate::matmul::plane::PlaneFragmentRowsAlong;
use crate::matmul::{MatmulDim, MatmulDimensions, MatmulLayout, MatmulOperands};
use cubecl::features::{MmaConfig, WgmmaConfig};
use cubecl::ir::{ElemType, TargetProperties};
use cubecl::tile::launch::Decline;
use cubecl::tile::ops::matmul::MmaIo;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{BlockScaledOperands, Dimension, Instruction, MmaOperands, StepCost};
use cubecl::wgmma::PLANE_GROUP_UNITS;
use cubek_std::layout::BindingOrder;
use cubek_std::microkernel::ArithmeticInstruction;
use cubek_std::{BlockScaledMma, Hardware};

/// What a plane's fragments contract through: one of the device's matrix instructions, reached
/// by either transport, the one the tile layer picks for it.
///
/// Each is a tile of `m × n × k` the plane's units hold between them, which the plane
/// microkernel's settings multiply into the tile one plane owns, so a setting means the same
/// whichever instruction it multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFragmentInstruction {
    /// A matrix instruction of the device, through cubecl's fragment operations (`wmma` on CUDA;
    /// on HIP, cubecl's LLVM lowering to the AMDGPU `wmma` intrinsics).
    Cmma { shape: MmaConfig },
    /// A matrix instruction of the device, through the tile DSL's own fragment transport, as the
    /// tile DSL chooses it ([`MmaIo::default`]): an operand through `ldmatrix` where the device
    /// offers it and the stage serves it, and every unit its own cells elsewhere and for the store.
    /// `operands` says what it reads: values as they are, or packed codes under their block scales
    /// as they lie, through the device's block-scaled instruction of that form.
    Mma {
        shape: MmaConfig,
        operands: MmaOperands,
    },
    /// The device's plane group MMA (Hopper's `wgmma.mma_async`): a group of four planes contracts
    /// one `64 × n` tile together, `config.k` of `K` a step, reading both operands straight out
    /// of a stage the TMA engine landed, and accumulating asynchronously. `n` is the plane
    /// microkernel's columns times the form's granularity.
    Wgmma { config: WgmmaConfig, n: usize },
}

impl PlaneFragmentInstruction {
    /// Units in each plane of the group that issues a plane group MMA: the only plane width its
    /// MMA runs at.
    pub fn plane_group_plane_units() -> usize {
        PLANE_GROUP_UNITS / Self::plane_group_planes()
    }

    /// The instruction's `m × n × k` laid with its rows along `rows`: its own where they lie
    /// along `m`, its rows' and columns' edges exchanged where they lie along `n`.
    pub fn shape_along(self, rows: PlaneFragmentRowsAlong) -> [(MatmulDim, usize); 3] {
        let [(_, m), (_, n), k] = self.shape();
        match rows {
            PlaneFragmentRowsAlong::M => [(MatmulDim::M, m), (MatmulDim::N, n), k],
            PlaneFragmentRowsAlong::N => [(MatmulDim::M, n), (MatmulDim::N, m), k],
        }
    }

    /// The instruction's `m × n × k`, over the whole plane.
    pub fn shape(self) -> [(MatmulDim, usize); 3] {
        match self {
            Self::Cmma { shape } | Self::Mma { shape, .. } => [
                (MatmulDim::M, shape.m as usize),
                (MatmulDim::N, shape.n as usize),
                (MatmulDim::K, shape.k as usize),
            ],
            Self::Wgmma { config, n } => [
                (MatmulDim::M, config.m as usize),
                (MatmulDim::N, n),
                (MatmulDim::K, config.k as usize),
            ],
        }
    }

    /// Planes that issue one instruction together: the plane group MMA's group, one elsewhere. The
    /// plane group MMA runs only where planes are
    /// [`plane_group_plane_units`](Self::plane_group_plane_units) wide
    /// ([`PlaneFragmentMatmulMicrokernel`](super::PlaneFragmentMatmulMicrokernel)'s candidates).
    pub fn planes(self) -> usize {
        match self {
            Self::Wgmma { .. } => Self::plane_group_planes(),
            Self::Cmma { .. } | Self::Mma { .. } => 1,
        }
    }

    /// Units one plane runs the instruction on: the width the device issues a matrix instruction
    /// at.
    ///
    /// # Errors
    ///
    /// A device that does not commit to one width.
    pub fn units(self, hw: &Hardware) -> Result<u32, Decline> {
        hw.plane_dim()
    }

    /// The instruction as the tile DSL names it: what the tile layer picks for a plane's
    /// fragment of this shape, where this is the tile layer's pick.
    pub fn tile_instruction(self) -> Instruction {
        match self {
            Self::Cmma { .. } => Instruction::Cmma,
            Self::Mma { operands, .. } => Instruction::Mma {
                io: MmaIo::default(),
                operands,
            },
            Self::Wgmma { .. } => Instruction::Wgmma,
        }
    }

    /// What the instruction spends where its sum is drained on `target`: a cmma fragment whose
    /// compiler hides which unit holds a cell bounces its sum through shared memory one call's
    /// cell at a time ([`Instruction::hides_cell_positions`]); the others' units write their own
    /// cells, in lines no wider than the tile writes out of their registers
    /// ([`Instruction::widest_line`]). The cost of a plane that states its instruction; a plane
    /// that states its Step asks the tile
    /// ([`ProductStep::cost`](cubecl::tile::ProductStep::cost)).
    pub fn cost(self, target: &TargetProperties) -> StepCost {
        let instruction = self.tile_instruction();
        let (bounced_cell, widest_line) = match self {
            Self::Cmma { shape } => cmma_drain(instruction, shape, target),
            Self::Mma { .. } | Self::Wgmma { .. } => (None, [1, 1]),
        };
        StepCost {
            bounced_cell,
            widest_line,
        }
    }

    /// Which of the device's arithmetic rates the instruction runs at.
    pub fn arithmetic(self) -> ArithmeticInstruction {
        ArithmeticInstruction::Matrix
    }

    /// The order this instruction reads operands laid out as `layouts` in: a col operand in its
    /// buffer's order where the fragment loads it col-major, so the stage is filled along the
    /// operand's own lines. Both matrix transports load `A` and `B` either way; a plane group MMA
    /// loads only `B` col-major. The others as the product names them.
    ///
    /// Measured on an L4 for a weight gradient's `f32` col lhs at tf32: staged in the product's
    /// order, a unit reads one value at a time across the lhs's lines, and the cmma candidates
    /// lose to the unit routines.
    pub fn orders(self, layouts: MatmulOperands<MatmulLayout>) -> MatmulOperands<BindingOrder> {
        let lhs = match (self, layouts.lhs) {
            (Self::Cmma { .. } | Self::Mma { .. }, MatmulLayout::Col) => {
                BindingOrder::InBufferOrder
            }
            (Self::Cmma { .. } | Self::Mma { .. } | Self::Wgmma { .. }, _) => BindingOrder::Stated,
        };
        let rhs = match (self, layouts.rhs) {
            (Self::Cmma { .. } | Self::Mma { .. } | Self::Wgmma { .. }, MatmulLayout::Col) => {
                BindingOrder::InBufferOrder
            }
            (Self::Cmma { .. } | Self::Mma { .. } | Self::Wgmma { .. }, _) => BindingOrder::Stated,
        };
        MatmulOperands {
            lhs,
            rhs,
            ..MatmulOperands::all(BindingOrder::Stated)
        }
    }

    /// The tile a fragment loads from a stage the instruction reads: the instruction's shape, its
    /// rows along `rows`, and one of every batch dimension in `batches`, so a fragment loads one
    /// contiguous tile where the stage is blocked.
    pub fn stage_tile(
        self,
        batches: &[Dimension],
        dimensions: MatmulDimensions,
        rows: PlaneFragmentRowsAlong,
    ) -> Vec<(Dimension, usize)> {
        batches
            .iter()
            .map(|&dimension| (dimension, 1))
            .chain(dimensions.name(self.shape_along(rows)))
            .collect()
    }

    /// The tile of a stage the instruction reads where one TMA box lands each operand's stage
    /// whole, `depth` of `K` deep: a tile of the instruction along `m` and `n`, the whole stage
    /// deep along `K`, so the tiles stack whole rows one after another as a box lands them, its
    /// rows along `rows`, and one of every batch dimension in `batches`.
    pub fn landed_stage_tile(
        self,
        batches: &[Dimension],
        dimensions: MatmulDimensions,
        depth: usize,
        rows: PlaneFragmentRowsAlong,
    ) -> Vec<(Dimension, usize)> {
        let [m, n, _] = self.shape_along(rows);
        batches
            .iter()
            .map(|&dimension| (dimension, 1))
            .chain(dimensions.name([m, n, (MatmulDim::K, depth)]))
            .collect()
    }

    /// Whether this is a block-scaled instruction
    /// ([`block_scaled_mma`](cubek_std::block_scaled_mma)): one that reads packed codes and their
    /// scales as they lie.
    pub fn block_scaled(self) -> bool {
        self.form().is_some()
    }

    /// Whether it contracts a fragment deeper than its own step of `K`, one step after another
    /// into the same sum ([`PlaneFragmentDepth::Stage`](super::PlaneFragmentDepth::Stage)): the
    /// manual `mma` over plain operands alone. The block-scaled instruction reads one step's
    /// codes and scales as they lie, and the device offers it at one depth.
    pub fn contracts_deeper_fragments(self) -> bool {
        matches!(
            self,
            Self::Mma {
                operands: MmaOperands::Plain,
                ..
            }
        )
    }

    /// The form a block-scaled instruction's operands take: each input's codes, the scales' type
    /// and their block. `None` for any other.
    pub fn form(self) -> Option<BlockScaledOperands> {
        match self {
            Self::Mma { operands, .. } => operands.block_scaled(),
            Self::Cmma { .. } | Self::Wgmma { .. } => None,
        }
    }

    /// Values of `k` covered by one 32-bit word of `form`'s packed block scales.
    pub fn scale_word_values(form: BlockScaledOperands) -> usize {
        form.block_value_count * (u32::BITS as usize / ElemType::Float(form.scales).size_bits())
    }

    /// Whether a stored word of `form`'s block scales feeds one or more whole steps of this
    /// instruction: each step reads `k / block_value_count` scales (1 for MXFP8, 2 for MXFP4,
    /// 4 for NVFP4), dividing the scales packed into one 32-bit word.
    pub fn scale_word_is_a_step(self, form: BlockScaledOperands) -> bool {
        let [_, _, (_, k)] = self.shape();
        let word_values = Self::scale_word_values(form);
        word_values > 0 && k.is_multiple_of(form.block_value_count) && word_values.is_multiple_of(k)
    }

    /// Whether a contraction `k` deep reads `form`'s scales a word at a time: a word of them feeds
    /// whole steps ([`scale_word_is_a_step`](Self::scale_word_is_a_step)) and `k` is whole words
    /// of them, so a row of scales is whole 32-bit words and the last read stays inside it.
    pub fn reads_scale_words_over(self, form: BlockScaledOperands, k: usize) -> bool {
        self.scale_word_is_a_step(form) && k.is_multiple_of(Self::scale_word_values(form))
    }

    /// The plain manual-mma instruction of `shape`.
    pub fn mma(shape: MmaConfig) -> Self {
        Self::Mma {
            shape,
            operands: MmaOperands::Plain,
        }
    }

    /// The device's block-scaled instruction `instruction`, through the manual-mma transport.
    pub fn block_scaled_mma(instruction: BlockScaledMma) -> Self {
        Self::Mma {
            shape: instruction.shape,
            operands: MmaOperands::BlockScaled(instruction.form),
        }
    }
}

impl PlaneFragmentInstruction {
    /// Planes in the group that issues one plane group MMA together
    /// ([`ComputeScope::MMA_PLANE_GROUP`]).
    fn plane_group_planes() -> usize {
        ComputeScope::MMA_PLANE_GROUP
            .planes()
            .expect("a plane group spans whole planes")
    }
}

/// What draining a cmma fragment of `shape` through `instruction` spends on `target`: the call's
/// cell it bounces through shared memory where the compiler hides which unit holds a cell, and the
/// widest line its units write.
fn cmma_drain(
    instruction: Instruction,
    shape: MmaConfig,
    target: &TargetProperties,
) -> (Option<[usize; 2]>, [usize; 2]) {
    let cell = [shape.m as usize, shape.n as usize];
    (
        instruction.hides_cell_positions(target).then_some(cell),
        instruction.widest_line(target, cell, shape.cd_type),
    )
}

impl core::fmt::Display for PlaneFragmentInstruction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let [(_, m), (_, n), (_, k)] = self.shape();
        let name = match self {
            Self::Cmma { .. } => "cmma",
            Self::Mma { .. } => "mma",
            Self::Wgmma { .. } => "wgmma",
        };
        write!(f, "{name}={m}x{n}x{k}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    /// Rows along `n` exchange the instruction's edges along `m` and `n`, so a plane's tile and its
    /// stages' tiles follow: a `16 × 8` instruction is eight rows of the product by sixteen of its
    /// columns.
    #[test]
    fn rows_along_n_exchange_the_instructions_edges() {
        let f16 = ElemType::Float(FloatKind::F16);
        let mma = PlaneFragmentInstruction::mma(MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        });
        assert_eq!(
            mma.shape_along(PlaneFragmentRowsAlong::M),
            [(MatmulDim::M, 16), (MatmulDim::N, 8), (MatmulDim::K, 16)]
        );
        assert_eq!(
            mma.shape_along(PlaneFragmentRowsAlong::N),
            [(MatmulDim::M, 8), (MatmulDim::N, 16), (MatmulDim::K, 16)]
        );
    }
}
