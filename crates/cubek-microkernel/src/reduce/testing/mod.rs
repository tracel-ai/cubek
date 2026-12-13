//! What the Component Tests of the reduce microkernels share: the rows they reduce and what those
//! write ([`HostReduce`]), and how one is launched alone ([`MicrokernelLauncher`]).

#[macro_use]
mod cases;
mod both_halves;
mod checker;
mod cube_columns;
mod cube_line;
mod cube_partial;
mod cube_staged;
mod cube_strided;
mod host;
mod hypercube_atomic;
mod hypercube_last_arrival;
mod launch;
mod launcher;
mod plane_columns;
mod plane_line;
mod plane_shuffle;
mod rows;
mod unit_carrier;
mod unit_direct;
mod unit_group_column;
mod unit_lines;
mod unit_partial;
mod unit_partials;
mod unit_region;
mod unit_strided;
mod unit_walk;

pub use both_halves::BothHalvesScopeChecker;
pub use checker::ReduceMicrokernelScopeChecker;
pub use cube_columns::CubeColumnsMicrokernelLauncher;
pub use cube_line::CubeLineMicrokernelLauncher;
pub use cube_partial::CubePartialMicrokernelLauncher;
pub use cube_staged::CubeStagedMicrokernelLauncher;
pub use cube_strided::{CubeStridedMicrokernelLauncher, CubeStridedOverhangMicrokernelLauncher};
pub use host::{F32, HostReduce, ReduceCase, RowShare};
pub use hypercube_atomic::HypercubeAtomicMicrokernelLauncher;
pub use hypercube_last_arrival::HypercubeLastArrivalMicrokernelLauncher;
pub use launch::{
    ComponentLaunch, LaunchedRows, a_plane_a_cube, bound, cube_lanes, empty_estimate, plane_lanes,
};
pub use launcher::MicrokernelLauncher;
pub use plane_columns::PlaneColumnsMicrokernelLauncher;
pub use plane_line::PlaneLineMicrokernelLauncher;
pub use plane_shuffle::PlaneShuffleMicrokernelLauncher;
pub use rows::{LineDirection, Rows};
pub use unit_carrier::UnitCarrierMicrokernelLauncher;
pub use unit_direct::UnitDirectMicrokernelLauncher;
pub use unit_group_column::UnitGroupColumnMicrokernelLauncher;
pub use unit_lines::UnitLinesMicrokernelLauncher;
pub use unit_partial::UnitPartialMicrokernelLauncher;
pub use unit_partials::UnitPartialsMicrokernelLauncher;
pub use unit_region::UnitRegionMicrokernelLauncher;
pub use unit_strided::UnitStridedMicrokernelLauncher;
pub use unit_walk::UnitWalkMicrokernelLauncher;
