//! Per-routine tunable `Settings` Data Structs (`UnitSettings`, `PlaneSettings`, `CubeSettings`)
//! and multi-launch [`PlanSettings`].

use core::fmt;

use cubecl::tile::Dimension;

use crate::problem::NodeId;

/// Tunable contraction microkernel algorithm choice for plane- and cube-scoped launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContractChoice {
    Shuffle,
    Fragment,
}

/// Structural fusion cut choice for a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CutChoice {
    /// Fuse the entire composition into a single GPU launch.
    SingleLaunch,
    /// Split the composition into two launches immediately before `node`.
    SplitBefore(NodeId),
}

/// Tunable settings for `UnitRoutine` (one unit per cube).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitSettings {
    /// Leaf region extent per dimension (Arrival Usage).
    pub region_extents: Vec<(Dimension, u32)>,
}

impl fmt::Display for UnitSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unit({:?})", self.region_extents)
    }
}

/// Tunable settings for `PlaneRoutine` (one plane per cube).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneSettings {
    /// Plane region extent per dimension (Arrival Usage).
    pub region_extents: Vec<(Dimension, u32)>,
    /// Contraction algorithm used for any `Contract` node in the launch.
    pub contract: ContractChoice,
}

impl fmt::Display for PlaneSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "plane({:?}, {:?})", self.region_extents, self.contract)
    }
}

/// Tunable settings for `CubeRoutine` (multiple planes per cube cooperating via shared memory).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeSettings {
    /// Cube region extent per dimension (Arrival Usage).
    pub region_extents: Vec<(Dimension, u32)>,
    /// Number of compute planes in each cube.
    pub plane_count: u32,
    /// Contraction algorithm used for any `Contract` node in the launch.
    pub contract: ContractChoice,
}

impl fmt::Display for CubeSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cube(planes={} {:?} {:?})",
            self.plane_count, self.contract, self.region_extents
        )
    }
}

/// Selection of one scope routine and its settings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RoutineSettings {
    Unit(UnitSettings),
    Plane(PlaneSettings),
    Cube(CubeSettings),
}

impl fmt::Display for RoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unit(s) => write!(f, "{s}"),
            Self::Plane(s) => write!(f, "{s}"),
            Self::Cube(s) => write!(f, "{s}"),
        }
    }
}

/// Complete settings for a single-launch or two-launch composed plan.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlanSettings {
    /// Structural fusion cut choice.
    pub cut: CutChoice,
    /// Per-launch routine settings, one per stage in `cut` (Position Usage and Arrival Usage).
    pub launches: Vec<RoutineSettings>,
}

impl fmt::Display for PlanSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cut={:?} [", self.cut)?;
        for (i, launch) in self.launches.iter().enumerate() {
            if i > 0 {
                write!(f, " -> ")?;
            }
            write!(f, "{launch}")?;
        }
        write!(f, "]")
    }
}
