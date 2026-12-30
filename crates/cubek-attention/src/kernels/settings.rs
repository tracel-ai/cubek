//! The settings and declines of every attention kernel ([`AttentionRoutineSettings`],
//! [`QueryOrder`]).

use crate::strategy::AttentionKernel;
use core::fmt::{Display, Formatter};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubek_compose::settings::{
    CubeStagedDualContractMicrokernelSettings, CubeStagedRegistersDualContractMicrokernelSettings,
    CubeUnstagedDualContractMicrokernelSettings, HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings, UnitDualContractMicrokernelSettings,
};
use cubek_compose::{
    DUAL_CONTRACT_CUBES_UNMET, DUAL_CONTRACT_ONE_CUBE, DUAL_CONTRACT_STAGED_FIXUP_UNREAD,
    DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED, DUAL_CONTRACT_STREAM_SCORE_RUNS,
    DUAL_CONTRACT_STREAM_UNSIZED, INDEX_COMPOSE_UNCOUNTED, STRIDED_CAST_UNCOUNTED,
};

/// What a merge on the last arrival declines on a device where one cube's stores do not reach
/// another within a launch.
pub const HYPERCUBE_CUBES_UNMET: Decline = DUAL_CONTRACT_CUBES_UNMET;

/// What a split-keys hypercube schedule declines when asked to place one cube on a box.
pub const HYPERCUBE_ONE_CUBE: Decline = DUAL_CONTRACT_ONE_CUBE;

/// What the cube staged schedule declines on a packed cache whose keys carry the QJL fix-up.
pub const STAGED_FIXUP_UNREAD: Decline = DUAL_CONTRACT_STAGED_FIXUP_UNREAD;

/// What the cube staged schedule declines when its planes transpose a packed cache along steps.
pub const STAGED_PACKED_TRANSPOSED: Decline = DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED;

/// What the stream schedule declines on a device reporting no worker count.
pub const STREAM_UNSIZED: Decline = DUAL_CONTRACT_STREAM_UNSIZED;

/// What the stream schedule declines when a plane's score spans multiple key-stage runs.
pub const STREAM_SCORE_RUNS: Decline = DUAL_CONTRACT_STREAM_SCORE_RUNS;

/// What page-index composition declines when table entries or blocks per page overflow `u32`.
pub const BLOCK_PAGES_UNCOUNTED: Decline = INDEX_COMPOSE_UNCOUNTED;

/// What query conversion declines when distinct query elements overflow `u32`.
pub const CONVERTED_QUERY_UNCOUNTED: Decline = STRIDED_CAST_UNCOUNTED;

/// The order a launch's cubes take the boxes of queries in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryOrder {
    /// The first box of queries to the first cube launched.
    InOrder,
    /// The last box of queries to the first cube launched: where a later box sees more keys, as
    /// under a causal mask, the heaviest boxes start first and the light ones fill in behind them.
    LastFirst,
}

impl Display for QueryOrder {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InOrder => Ok(()),
            Self::LastFirst => write!(f, " queries=last_first"),
        }
    }
}

/// Knobs for the unit-scope attention schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitAttentionRoutineSettings {
    /// Underlying unit dual-contraction microkernel settings.
    pub microkernel: UnitDualContractMicrokernelSettings,
    /// Planes grouped into a cube.
    pub planes: NonZeroUsize,
}

impl UnitAttentionRoutineSettings {
    /// Its microkernel's default on two planes a cube.
    pub const DEFAULT: Self = Self {
        microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
        planes: NonZeroUsize::new(2).unwrap(),
    };
}

impl Display for UnitAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes={}", self.microkernel, self.planes)
    }
}

/// Knobs for the cube-scope staged attention schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionRoutineSettings {
    /// Underlying cube-staged dual-contraction microkernel settings.
    pub microkernel: CubeStagedDualContractMicrokernelSettings,
    /// Order cubes take query boxes in.
    pub queries: QueryOrder,
}

impl CubeStagedAttentionRoutineSettings {
    /// The cube's lead over plane fragments, its boxes taken in order.
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
        queries: QueryOrder::InOrder,
    };
}

impl Display for CubeStagedAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

/// Knobs for the cube-scope attention schedule staging for its units' registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersAttentionRoutineSettings {
    /// Underlying cube-staged-registers dual-contraction microkernel settings.
    pub microkernel: CubeStagedRegistersDualContractMicrokernelSettings,
    /// Order cubes take query boxes in.
    pub queries: QueryOrder,
}

impl CubeStagedRegistersAttentionRoutineSettings {
    /// The microkernel's default, its boxes taken last first: under a causal mask a later box sees
    /// more keys, so the heaviest start first; without one the order changes nothing.
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedRegistersDualContractMicrokernelSettings::DEFAULT,
        queries: QueryOrder::LastFirst,
    };
}

impl Display for CubeStagedRegistersAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

/// Knobs for the cube-scope shuffle attention schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleAttentionRoutineSettings {
    /// Underlying cube-unstaged dual-contraction microkernel settings.
    pub microkernel: CubeUnstagedDualContractMicrokernelSettings,
    /// Order cubes take query boxes in.
    pub queries: QueryOrder,
}

impl CubeShuffleAttentionRoutineSettings {
    /// The cube's lead over plane shuffles, its boxes taken in order.
    pub const DEFAULT: Self = Self {
        microkernel: CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
        queries: QueryOrder::InOrder,
    };
}

impl Display for CubeShuffleAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

/// Knobs shared by both hypercube-shuffle attention schedules (last-arrival and partial).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeShuffleAttentionRoutineSettings {
    /// Underlying hypercube-unstaged dual-contraction microkernel settings.
    pub microkernel: HypercubeUnstagedDualContractMicrokernelSettings,
    /// Cubes sharing one box, each on its own run of the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl HypercubeShuffleAttentionRoutineSettings {
    /// The plane shuffle's default on thirty-two cubes a box.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(32).unwrap(),
    };
}

impl Display for HypercubeShuffleAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

/// Knobs for the hypercube shuffle whose last cube to arrive merges its box.
pub type HypercubeLastArrivalShuffleAttentionRoutineSettings =
    HypercubeShuffleAttentionRoutineSettings;

/// Knobs for the hypercube shuffle leaving partials for a follow-up merge pass.
pub type HypercubeShufflePartialAttentionRoutineSettings = HypercubeShuffleAttentionRoutineSettings;

/// Knobs for the hypercube fragment schedule whose last cube to arrive merges its box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalFragmentAttentionRoutineSettings {
    /// Underlying hypercube-staged dual-contraction microkernel settings.
    pub microkernel: HypercubeStagedDualContractMicrokernelSettings,
    /// Cubes sharing one box, each on its own interleaved run of the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl HypercubeLastArrivalFragmentAttentionRoutineSettings {
    /// Its microkernel's default on eight cubes a box.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(8).unwrap(),
    };
}

impl Display for HypercubeLastArrivalFragmentAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

/// Knobs for the hypercube fragment schedule leaving partials for a follow-up merge pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeFragmentPartialAttentionRoutineSettings {
    /// Underlying hypercube-staged dual-contraction microkernel settings.
    pub microkernel: HypercubeStagedDualContractMicrokernelSettings,
    /// Cubes sharing one box, each on its own run of the keys.
    pub cubes_along_keys: NonZeroUsize,
}

impl HypercubeFragmentPartialAttentionRoutineSettings {
    /// Its microkernel's default on eight cubes a box.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
        cubes_along_keys: NonZeroUsize::new(8).unwrap(),
    };
}

impl Display for HypercubeFragmentPartialAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_along_keys={}",
            self.microkernel, self.cubes_along_keys
        )
    }
}

/// Knobs for the worker-scaled streaming hypercube fragment schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStreamFragmentAttentionRoutineSettings {
    /// Underlying hypercube-staged dual-contraction microkernel settings.
    pub microkernel: HypercubeStagedDualContractMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeStreamFragmentAttentionRoutineSettings {
    /// Its microkernel's default, one cube a worker.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
        cubes_per_worker: NonZeroUsize::MIN,
    };
}

impl Display for HypercubeStreamFragmentAttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}

/// One attention kernel at one of its settings: what a
/// [`Configured`](crate::AttentionStrategy::Configured) strategy runs, and what a candidate
/// launches.
///
/// # Guarantees
///
/// [`kernel`](Self::kernel) is the kernel whose schedule lists the settings each variant holds,
/// and the settings display as that kernel's name, then their knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionRoutineSettings {
    Unit(UnitAttentionRoutineSettings),
    CubeStaged(CubeStagedAttentionRoutineSettings),
    CubeStagedRegisters(CubeStagedRegistersAttentionRoutineSettings),
    CubeShuffle(CubeShuffleAttentionRoutineSettings),
    HypercubeLastArrivalShuffle(HypercubeLastArrivalShuffleAttentionRoutineSettings),
    HypercubeShufflePartial(HypercubeShufflePartialAttentionRoutineSettings),
    HypercubeLastArrivalFragment(HypercubeLastArrivalFragmentAttentionRoutineSettings),
    HypercubeFragmentPartial(HypercubeFragmentPartialAttentionRoutineSettings),
    HypercubeStreamFragment(HypercubeStreamFragmentAttentionRoutineSettings),
}

impl AttentionRoutineSettings {
    /// The kernel these settings launch.
    pub fn kernel(&self) -> AttentionKernel {
        match self {
            Self::Unit(_) => AttentionKernel::Unit,
            Self::CubeStaged(_) => AttentionKernel::CubeStaged,
            Self::CubeStagedRegisters(_) => AttentionKernel::CubeStagedRegisters,
            Self::CubeShuffle(_) => AttentionKernel::CubeShuffle,
            Self::HypercubeLastArrivalShuffle(_) => AttentionKernel::HypercubeLastArrivalShuffle,
            Self::HypercubeShufflePartial(_) => AttentionKernel::HypercubeShufflePartial,
            Self::HypercubeLastArrivalFragment(_) => AttentionKernel::HypercubeLastArrivalFragment,
            Self::HypercubeFragmentPartial(_) => AttentionKernel::HypercubeFragmentPartial,
            Self::HypercubeStreamFragment(_) => AttentionKernel::HypercubeStreamFragment,
        }
    }
}

/// The kernel's name, then its knobs.
impl Display for AttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let knobs: &dyn Display = match self {
            Self::Unit(settings) => settings,
            Self::CubeStaged(settings) => settings,
            Self::CubeStagedRegisters(settings) => settings,
            Self::CubeShuffle(settings) => settings,
            Self::HypercubeLastArrivalShuffle(settings)
            | Self::HypercubeShufflePartial(settings) => settings,
            Self::HypercubeLastArrivalFragment(settings) => settings,
            Self::HypercubeFragmentPartial(settings) => settings,
            Self::HypercubeStreamFragment(settings) => settings,
        };
        write!(f, "{} {knobs}", self.kernel())
    }
}

impl From<UnitAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: UnitAttentionRoutineSettings) -> Self {
        Self::Unit(settings)
    }
}

impl From<CubeStagedAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeStagedAttentionRoutineSettings) -> Self {
        Self::CubeStaged(settings)
    }
}

impl From<CubeStagedRegistersAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeStagedRegistersAttentionRoutineSettings) -> Self {
        Self::CubeStagedRegisters(settings)
    }
}

impl From<CubeShuffleAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeShuffleAttentionRoutineSettings) -> Self {
        Self::CubeShuffle(settings)
    }
}

impl From<HypercubeLastArrivalFragmentAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeLastArrivalFragmentAttentionRoutineSettings) -> Self {
        Self::HypercubeLastArrivalFragment(settings)
    }
}

impl From<HypercubeFragmentPartialAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeFragmentPartialAttentionRoutineSettings) -> Self {
        Self::HypercubeFragmentPartial(settings)
    }
}

impl From<HypercubeStreamFragmentAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeStreamFragmentAttentionRoutineSettings) -> Self {
        Self::HypercubeStreamFragment(settings)
    }
}
