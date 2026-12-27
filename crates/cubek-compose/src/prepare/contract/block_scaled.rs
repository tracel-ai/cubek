//! Shared block-scaled MMA step derivation and validation ([`BlockScaledStep`]) for staged
//! contraction preparers.

use cubecl::tile::launch::Decline;
use cubecl::tile::{BaseRegion, Space};
use cubek_microkernel::matmul::plane::{PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::{Hardware, block_scaled_for};

/// Declined when a cube-staged launch reading two packed inputs as stored has a plane step that is
/// not a whole number of block-scaled product steps.
pub const MATMUL_BLOCK_SCALED_STEP_UNWHOLE: Decline = Decline::Unserved {
    why: "a block-scaled product read as stored is staged in whole steps of its instruction's \
          region, a word of scales and a load of each input, and this plane's step is not",
};

/// Declined off TMA when a block-scaled launch reads scale words directly and a packed input keeps
/// multi-row scales in tiles (or an instruction step reads fewer scales than one packed word).
pub const MATMUL_SCALE_WORDS_IN_TILES: Decline = Decline::Unserved {
    why: "scale words are read in rows, and this input keeps its block scales in tiles",
};

/// The [`BaseRegion`] step of a block-scaled product read as stored on one device: the least box
/// every load of both packed inputs fills whole under the device's largest matching block-scaled
/// instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockScaledStep {
    /// Minimum whole-step region along `M`, `N`, and `K`.
    pub region: BaseRegion,
}

impl BlockScaledStep {
    /// Derives the [`BlockScaledStep`] of a block-scaled product over `inputs` on `hw`, or `None`
    /// when `hw` offers no matching block-scaled instruction.
    pub fn resolve(hw: &Hardware, inputs: &MatmulOperands<Option<Packing>>) -> Option<Self> {
        let (lhs, rhs) = (inputs.lhs?, inputs.rhs?);
        let instruction = block_scaled_for(
            hw,
            (&lhs.scheme, lhs.operand.scale(K)?),
            (&rhs.scheme, rhs.operand.scale(K)?),
        )
        .next()?;
        let operands = inputs.map(|_, packing| packing.map_or(Operand::plain(), |p| p.operand));
        let elements = MatmulOperands {
            lhs: instruction.shape.a_type,
            rhs: instruction.shape.b_type,
            out: instruction.shape.a_type,
        };
        let shape = Space::new(&[
            (M, instruction.shape.m as usize),
            (N, instruction.shape.n as usize),
            (K, instruction.shape.k as usize),
        ]);
        let region = BaseRegion::new(&operands.vector_region(hw, &elements), shape)
            .divided_by(operands.rhs.tma_row(elements.rhs));
        Some(Self { region })
    }

    /// Verifies that `plane`, reading `inputs` as stored on `hw`, steps whole numbers of this
    /// step's [`BaseRegion`] along `M`, `N`, and `K`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_BLOCK_SCALED_STEP_UNWHOLE`] when `plane`'s step is not a whole multiple of
    /// the block-scaled product step, or [`MATMUL_SCALE_WORDS_IN_TILES`] off TMA when an
    /// instruction step reads fewer scales than one packed word and an input keeps its scales in
    /// tiles.
    pub fn check_plane(
        hw: &Hardware,
        inputs: &MatmulOperands<Option<Packing>>,
        plane: &PlaneFragmentMatmulMicrokernel,
        by_tma: bool,
    ) -> Result<(), Decline> {
        let step = Self::resolve(hw, inputs).ok_or(MATMUL_BLOCK_SCALED_STEP_UNWHOLE)?;
        let instruction = plane.instruction();
        let [(_, m), (_, n), (_, k)] = instruction.shape();
        if !by_tma
            && instruction
                .form()
                .is_some_and(|form| k < PlaneFragmentInstruction::scale_word_values(form))
            && MatmulOperand::INPUTS.into_iter().any(|which| {
                inputs
                    .get(which)
                    .as_ref()
                    .and_then(|packing| packing.operand.tile_order())
                    .is_some_and(TileOrder::scales_in_tiles)
            })
        {
            return Err(MATMUL_SCALE_WORDS_IN_TILES);
        }
        let grid = plane.grid();
        let extents = [
            (M, grid.along_m.get() * m),
            (N, grid.along_n.get() * n),
            (K, grid.depth.get() * k),
        ];
        match extents
            .into_iter()
            .all(|(dimension, extent)| extent % step.region.along(dimension) == 0)
        {
            true => Ok(()),
            false => Err(MATMUL_BLOCK_SCALED_STEP_UNWHOLE),
        }
    }
}
