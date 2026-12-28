//! Settings and listing for unit-scope whole-`K` matmul ([`UnitWholeKBlock`],
//! [`UnitWholeKMatmulRoutineSettings`]).

use core::num::NonZeroUsize;
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings, UnitContractSettings};
use cubek_std::Hardware;

/// One unit's step, `columns × depth`, counted in reads of the rhs rather than elements, so one
/// setting loads the same bytes a step at every element size and on every device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitWholeKBlock {
    /// The output's columns one unit reads a step.
    pub columns: NonZeroUsize,
    /// The steps of `K` one unit reads a step, their loads issued together.
    pub depth: NonZeroUsize,
}

impl UnitWholeKBlock {
    pub const DEFAULT: Self = Self {
        columns: NonZeroUsize::MIN,
        depth: NonZeroUsize::new(8).unwrap(),
    };

    /// The default's columns, `depth` steps of `K` a step.
    pub const fn deep(depth: usize) -> Self {
        Self {
            depth: NonZeroUsize::new(depth).unwrap(),
            ..Self::DEFAULT
        }
    }
}

impl core::fmt::Display for UnitWholeKBlock {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "block={}x{}", self.columns, self.depth)
    }
}

/// Settings for unit-scope whole-`K` matmul on devices without a committed subgroup width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitWholeKMatmulRoutineSettings {
    pub block: UnitWholeKBlock,
    /// Planes the launch groups in one cube, side by side along `n`.
    pub planes: NonZeroUsize,
    /// Blocks along `n` one plane's units take in turns, however many units the plane has.
    pub blocks_per_plane: NonZeroUsize,
}

impl UnitWholeKMatmulRoutineSettings {
    /// The setting that reads a col rhs, the layout an rhs is most often stored in, fastest.
    pub const DEFAULT: Self = Self {
        block: UnitWholeKBlock::DEFAULT,
        planes: NonZeroUsize::new(4).unwrap(),
        blocks_per_plane: NonZeroUsize::new(8).unwrap(),
    };

    /// Lists every unit whole-`K` setting worth racing on `hw`: empty when `hw` commits to a plane
    /// width (where plane/cube shuffles serve instead), otherwise a star off [`DEFAULT`](Self::DEFAULT).
    pub fn list(hw: &Hardware) -> Vec<Self> {
        if hw.plane_size().is_ok() {
            return Vec::new();
        }
        let lead = Self::DEFAULT;
        let count = |n: usize| NonZeroUsize::new(n).unwrap();
        let blocks = [UnitWholeKBlock::deep(4), UnitWholeKBlock::deep(16)]
            .map(|block| Self { block, ..lead });
        let planes = [1, 8].map(|planes| Self {
            planes: count(planes),
            ..lead
        });
        let shares = [16, 32].map(|blocks| Self {
            blocks_per_plane: count(blocks),
            ..lead
        });
        [lead]
            .into_iter()
            .chain(blocks)
            .chain(planes)
            .chain(shares)
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::WholeK {
                block_col_count: self.block.columns,
                block_depth_count: self.block.depth,
                plane_count: self.planes,
                blocks_per_plane_count: self.blocks_per_plane,
            }),
            ..UnitCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for UnitWholeKMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "unit-whole-k-matmul {} planes={} blocks_per_plane={}",
            self.block, self.planes, self.blocks_per_plane
        )
    }
}
