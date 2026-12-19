use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::space::ComputeScope;
use cubek_std::microkernel::Microkernel;

/// The shape of the tile a plane holds along `m` and `n`, and how deep along `K` it walks per
/// stage, in units: steps of the device's matrix unit for the product's elements, its largest
/// square instruction
/// ([`PlaneFragmentMatmulMicrokernel::matrix_unit`](super::PlaneFragmentMatmulMicrokernel::matrix_unit)),
/// each the fewest calls of it every load fills whole ([`BaseRegion`](cubecl::tile::BaseRegion)).
/// So a setting is one tile shape in elements on a device, whichever instruction cuts it. The
/// instruction is not a setting: the tile layer picks it for the product
/// ([`Instruction::for_accumulator`](cubecl::tile::Instruction::for_accumulator)).
///
/// A resolved [`PlaneFragmentMatmulMicrokernel`] states the
/// same fields in its own instruction's calls: the tile cut into fragments.
///
/// A plane group MMA holds one instruction a plane group, `along_n` times its form's granularity
/// wide: there `along_m` is one, and the steps along `n` size the instruction rather than a grid of
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentMatmulMicrokernelSettings {
    pub along_m: NonZeroUsize,
    pub along_n: NonZeroUsize,
    pub depth: NonZeroUsize,
    /// Who holds each of the plane's tiles: the plane itself, or a plane group the tiles are dealt
    /// to whole. A plane group ([`ComputeScope::MMA_PLANE_GROUP`]) holds its tile in the plane
    /// group MMA, which the tile layer picks for it: a routine of its own, whose stages only the
    /// TMA engine lands.
    pub holder: ComputeScope,
    /// How deep along `K` each of its fragments is ([`PlaneFragmentDepth`]).
    pub fragment_depth: PlaneFragmentDepth,
    /// The dimension the instruction's rows, and its accumulator's, lie along
    /// ([`PlaneFragmentRowsAlong`]).
    pub rows_along: PlaneFragmentRowsAlong,
}

/// The dimension a plane's instruction lays its rows along: which factor fills its `A`, the other
/// its `B`. Along `m`, the lhs is `A`, as the product names it. Along `n`, the rhs is: a packed
/// weight decoded into `A` writes each value straight into the register `A` reads it from, and the
/// activation in `B` loads a lane's run of `k` as one row's run, where an `A` takes two rows
/// interleaved a register at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFragmentRowsAlong {
    M,
    N,
}

/// How deep along `K` a plane's fragments are: one instruction step, or every step of a stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFragmentDepth {
    /// One instruction step: the plane walks its steps of `K` through a stage one after another,
    /// each a grid of fragments loaded and contracted.
    Instruction,
    /// Every step of a stage: one grid of fragments as deep as the plane's steps, which the
    /// instruction contracts one step after another into the same sum, each step's registers loaded
    /// out of the stage as an instruction-deep fragment's are. A packed operand decodes in
    /// registers as each fragment loads, which is what lets an NVFP4 input be staged as it is
    /// stored under a 16-bit instruction, or read straight from memory a window of `K` at a time.
    /// Only the manual-mma instruction over plain operands offers it
    /// ([`contracts_deeper_fragments`](super::PlaneFragmentInstruction::contracts_deeper_fragments)).
    Stage,
}

impl PlaneFragmentMatmulMicrokernelSettings {
    pub const DEFAULT: Self = Self::grid(4, 4, 1);

    /// The default two units of `K` deep a stage.
    pub const DEEP: Self = Self::grid(4, 4, 2);

    /// The default with half its units along `m`.
    pub const HALF_ALONG_M: Self = Self::grid(2, 4, 1);

    /// The default with half its units along `m` and along `n`.
    pub const HALF: Self = Self::grid(2, 2, 1);

    /// The default grid, then one deeper and larger, and two smaller ones, which hold fewer
    /// registers and leave more planes room.
    pub const RACED: [Self; 4] = [Self::DEFAULT, Self::DEEP, Self::HALF_ALONG_M, Self::HALF];

    /// `along_m` by `along_n` units a plane, `depth` units of `K` a stage.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn grid(along_m: usize, along_n: usize, depth: usize) -> Self {
        Self {
            along_m: NonZeroUsize::new(along_m).unwrap(),
            along_n: NonZeroUsize::new(along_n).unwrap(),
            depth: NonZeroUsize::new(depth).unwrap(),
            holder: ComputeScope::Plane,
            fragment_depth: PlaneFragmentDepth::Instruction,
            rows_along: PlaneFragmentRowsAlong::M,
        }
    }

    /// `along_m` by `along_n` fragments a plane, each a window `depth` steps of `K` deep: the
    /// grid a plane holds against a packed rhs it reads straight from memory, decoding it as each
    /// fragment loads, which only the instruction contracting fragments a stage deep does
    /// ([`PlaneFragmentDepth::Stage`]).
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn windowed_grid(along_m: usize, along_n: usize, depth: usize) -> Self {
        Self {
            fragment_depth: PlaneFragmentDepth::Stage,
            ..Self::grid(along_m, along_n, depth)
        }
    }

    /// `along_n` fragments a plane along `n` and one along `m`, each a window `depth` steps of `K`
    /// deep ([`windowed_grid`](Self::windowed_grid)).
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn windowed(along_n: usize, depth: usize) -> Self {
        Self::windowed_grid(1, along_n, depth)
    }

    /// This grid with its tiles held by `holder`.
    pub const fn held_by(self, holder: ComputeScope) -> Self {
        Self { holder, ..self }
    }

    /// This grid with its instruction's rows along `rows_along`.
    pub const fn rows_along(self, rows_along: PlaneFragmentRowsAlong) -> Self {
        Self { rows_along, ..self }
    }
}

impl PlaneFragmentMatmulMicrokernelSettings {
    /// Why this grid serves nothing on a device: a grid dealt to plane groups needs what the plane
    /// group MMA runs under, any other what the fragment's `DECLINE` names.
    pub(crate) fn decline(&self) -> &'static str {
        if self.holder == ComputeScope::MMA_PLANE_GROUP {
            PLANE_GROUP_DECLINE
        } else {
            PlaneFragmentMatmulMicrokernel::DECLINE
        }
    }
}

/// Why a grid dealt to plane groups serves nothing on a device.
const PLANE_GROUP_DECLINE: &str = concat!(
    "the plane group MMA needs a device offering its form for the product's elements and a bulk ",
    "tensor copy, planes as wide as a plane group's, a col rhs, one step along m, a form the ",
    "grid's columns span, and stages whose rows are one swizzle span",
);

impl core::fmt::Display for PlaneFragmentMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}x{}x{}", self.along_m, self.along_n, self.depth)?;
        holder_token(f, self.holder)?;
        depth_token(f, self.fragment_depth)?;
        rows_token(f, self.rows_along)
    }
}

/// The token naming who holds the tiles, none for a plane.
fn holder_token(f: &mut core::fmt::Formatter<'_>, holder: ComputeScope) -> core::fmt::Result {
    match holder {
        ComputeScope::Plane => Ok(()),
        ComputeScope::PlaneGroup { planes } => write!(f, " plane_groups={planes}"),
        other => write!(f, " holder={other:?}"),
    }
}

/// The token naming fragments a stage deep, none for one instruction deep.
fn depth_token(f: &mut core::fmt::Formatter<'_>, depth: PlaneFragmentDepth) -> core::fmt::Result {
    match depth {
        PlaneFragmentDepth::Instruction => Ok(()),
        PlaneFragmentDepth::Stage => write!(f, " fragments_through_stage"),
    }
}

/// The token naming rows along `n`, none along `m`.
fn rows_token(
    f: &mut core::fmt::Formatter<'_>,
    rows_along: PlaneFragmentRowsAlong,
) -> core::fmt::Result {
    match rows_along {
        PlaneFragmentRowsAlong::M => Ok(()),
        PlaneFragmentRowsAlong::N => write!(f, " rows_along=n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid dealt to plane groups is declined for what the plane group MMA needs, any other
    /// for what the fragment needs.
    #[test]
    fn a_grid_dealt_to_plane_groups_names_its_own_decline() {
        let grid = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        assert_eq!(
            grid.held_by(ComputeScope::MMA_PLANE_GROUP).decline(),
            PLANE_GROUP_DECLINE
        );
        assert_eq!(grid.decline(), PlaneFragmentMatmulMicrokernel::DECLINE);
    }
}
