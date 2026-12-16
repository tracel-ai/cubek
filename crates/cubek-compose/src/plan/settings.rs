//! Per-Routine `Settings` Data Structs (`UnitSettings`, `PlaneSettings`, `CubeSettings`,
//! `HypercubeSettings`) and multi-launch [`PlanSettings`].

use core::fmt;

use cubecl::tile::Dimension;
use cubek_std::microkernel::Residency;

use crate::plan::ContractMicrokernelKind;

/// How multiple cubes merge partial results in `HypercubeRoutine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HypercubeMerge {
    /// Each cube parks its partial; the last arriving cube merges deterministically in order.
    LastArrival,
    /// Each cube accumulates directly into the output with device atomics.
    Atomic,
}

/// How multiple cubes divide work along a reduced dimension in `HypercubeRoutine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HypercubeSchedule {
    /// Fixed number of splits per output tile.
    EvenSplit,
    /// Persistent stream-K `Portion` walk across boundary tiles.
    StreamPortion,
}

/// Per-node microkernel choice inside a Routine's `Settings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeMicrokernelSetting {
    Contract(ContractMicrokernelKind),
    Map,
    Reduce,
    Scan,
    Scatter,
    Extension,
}

/// Tunable settings for `UnitRoutine` (one thread working in registers).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitSettings {
    /// Leaf region extent per dimension.
    pub region_extents: Vec<(Dimension, u32)>,
    /// Microkernel choice per node in the launch.
    pub microkernels: Vec<NodeMicrokernelSetting>,
}

impl fmt::Display for UnitSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unit({:?})", self.region_extents)
    }
}

/// Tunable settings for `PlaneRoutine` (one plane cooperating via shuffles or MMA fragments).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneSettings {
    /// Plane region extent per dimension.
    pub region_extents: Vec<(Dimension, u32)>,
    /// Microkernel choice per node in the launch.
    pub microkernels: Vec<NodeMicrokernelSetting>,
    /// Preferred residency for reused/intermediate tiles (`Registers` or `SharedMemory`).
    pub intermediate_residency: Residency,
}

impl fmt::Display for PlaneSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "plane({:?}, {:?})",
            self.region_extents, self.intermediate_residency
        )
    }
}

/// Tunable settings for `CubeRoutine` (planes in a cube cooperating via shared memory, with 0+
/// staged operands).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeSettings {
    /// Cube region extent per dimension.
    pub region_extents: Vec<(Dimension, u32)>,
    /// Number of compute planes in each cube.
    pub plane_count: u32,
    /// Number of planes cooperating along a split reduced dimension (`1` = unsplit).
    pub planes_along_reduced: u32,
    /// Pipeline stages in flight (`0` = unstaged shared memory, `1..=3` = `Stages` ring depth).
    pub stage_depth: u8,
    /// Dedicated filler planes for warp specialization (`0` = disabled).
    pub filler_planes: u8,
    /// Planes per cooperating plane group (`1` = plain MMA, `4` = WGMMA).
    pub plane_group_size: u8,
    /// Preferred residency for reused/intermediate tiles (`Registers` or `SharedMemory`).
    pub intermediate_residency: Residency,
    /// Microkernel choice per node in the launch.
    pub microkernels: Vec<NodeMicrokernelSetting>,
}

impl fmt::Display for CubeSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cube(planes={} red={} stages={} fillers={} group={} {:?})",
            self.plane_count,
            self.planes_along_reduced,
            self.stage_depth,
            self.filler_planes,
            self.plane_group_size,
            self.intermediate_residency
        )
    }
}

/// Tunable settings for `HypercubeRoutine` (multiple cubes splitting a reduced dimension).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HypercubeSettings {
    /// Number of cube splits along the reduced dimension.
    pub split_count: u32,
    /// Cross-cube partial merge mechanism.
    pub merge: HypercubeMerge,
    /// Even-split vs persistent stream-K `Portion` scheduling.
    pub schedule: HypercubeSchedule,
    /// Inner cube execution settings per partial tile.
    pub cube: CubeSettings,
}

impl fmt::Display for HypercubeSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "hypercube(splits={} {:?} {:?} {})",
            self.split_count, self.merge, self.schedule, self.cube
        )
    }
}

/// Selection of one of the four scope Routines and its `Settings`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RoutineSettings {
    Unit(UnitSettings),
    Plane(PlaneSettings),
    Cube(CubeSettings),
    Hypercube(HypercubeSettings),
}

impl fmt::Display for RoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unit(s) => write!(f, "{s}"),
            Self::Plane(s) => write!(f, "{s}"),
            Self::Cube(s) => write!(f, "{s}"),
            Self::Hypercube(s) => write!(f, "{s}"),
        }
    }
}

/// Complete settings for a single-launch or multi-launch composed plan.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlanSettings {
    /// Index of the chosen fusion cut in `legal_cuts`.
    pub cut_index: u16,
    /// Per-launch routine settings, one per stage in the cut.
    pub launches: Vec<RoutineSettings>,
}

impl fmt::Display for PlanSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cut={} [", self.cut_index)?;
        for (i, launch) in self.launches.iter().enumerate() {
            if i > 0 {
                write!(f, " -> ")?;
            }
            write!(f, "{launch}")?;
        }
        write!(f, "]")
    }
}
