//! Output-sink contract and validation vocabulary: [`SinkContract`], [`SinkError`], and
//! [`SinkOutputShape`].

use core::fmt::{Display, Formatter};

use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubecl::{CubeCount, CubeDim};

/// Requirements an external output sink imposes on the launch that feeds it.
///
/// Callers supply any numeric limits (such as [`max_total_unit_count`](Self::max_total_unit_count))
/// explicitly rather than relying on hardcoded backend constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SinkContract {
    /// Whether every unit of every cube must execute the sink handoff under uniform control flow.
    pub requires_uniform_control_flow: bool,
    /// Whether each output cell may be written at most once per launch.
    pub single_write_per_cell: bool,
    /// Whether plane-group-scoped output regions are permitted.
    pub allow_plane_group_region: bool,
    /// Whether the launch's total units per cube must be a whole multiple of the device plane width.
    pub requires_whole_planes: bool,
    /// Additional shared memory reserved by the sink beyond the producer's own footprint, in bytes.
    pub extra_shared_memory_bytes: usize,
    /// Optional upper bound on total launched units (`cube_count * cube_dim`).
    pub max_total_unit_count: Option<u64>,
    /// Optional required cube dispatch order.
    pub required_cube_order: Option<CubeOrder>,
    /// Whether the sink requires explicit region-handoff staging before completion.
    pub require_region_handoff: bool,
}

/// Reason a candidate launch failed to satisfy a [`SinkContract`] or peer-agreement check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SinkError {
    /// The candidate does not support an external sink (or cannot meet its ordering/plane support).
    SinkUnsupported,
    /// The sink requires region handoff, which the candidate does not provide.
    RegionHandoffUnsupported,
    /// The sink requires uniform control flow, which the candidate cannot guarantee.
    NonUniformControlFlow,
    /// The cube's unit count is not a whole multiple of the device's plane width.
    CubeDimNotPlaneMultiple {
        /// Total units in one cube.
        cube_dim_units_count: u32,
        /// Device plane width in units.
        plane_width_units_count: u32,
    },
    /// Total launched units exceed the contract's upper bound.
    TotalUnitsExceeded {
        /// Computed total launched units (`cube_count * cube_dim`).
        total_units_count: u128,
        /// Maximum total units permitted by the sink contract.
        max_total_unit_count: u64,
    },
    /// The contract specifies a unit bound, but the grid uses a dynamic cube count.
    DynamicCubeCountBounded,
    /// The sink forbids plane-group-scoped output regions.
    PlaneGroupOutputForbidden,
    /// Combined producer and sink shared memory exceeds the device budget.
    SharedMemoryExceeded {
        /// Combined shared memory required, in bytes.
        required_bytes: usize,
        /// Device shared memory budget, in bytes.
        budget_bytes: usize,
    },
    /// Peer sinks participating in a collective launch disagree on shape, grid, order, or contract.
    PeerMismatch,
}

impl SinkError {
    /// Converts this sink validation failure into a [`Decline`].
    ///
    /// # Guarantees
    ///
    /// [`PeerMismatch`](Self::PeerMismatch) maps to [`Decline::Broken`]; every other variant maps
    /// to [`Decline::Unserved`].
    pub fn into_decline(self) -> Decline {
        match self {
            Self::SinkUnsupported => Decline::Unserved {
                why: "candidate does not support the requested output sink",
            },
            Self::RegionHandoffUnsupported => Decline::Unserved {
                why: "candidate does not support required sink region handoff",
            },
            Self::NonUniformControlFlow => Decline::Unserved {
                why: "candidate cannot guarantee uniform control flow required by sink",
            },
            Self::CubeDimNotPlaneMultiple { .. } => Decline::Unserved {
                why: "cube unit count is not a whole multiple of the device plane width",
            },
            Self::TotalUnitsExceeded { .. } => Decline::Unserved {
                why: "total launched units exceed sink contract limit",
            },
            Self::DynamicCubeCountBounded => Decline::Unserved {
                why: "dynamic cube count cannot satisfy a bounded sink total-unit limit",
            },
            Self::PlaneGroupOutputForbidden => Decline::Unserved {
                why: "sink forbids plane-group-scoped output regions",
            },
            Self::SharedMemoryExceeded { .. } => Decline::Unserved {
                why: "combined producer and sink shared memory exceeds device budget",
            },
            Self::PeerMismatch => Decline::Broken {
                condition: "peer sinks agree on output shape, grid, cube order, and contract",
                cause: None,
            },
        }
    }
}

impl Display for SinkError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SinkUnsupported => write!(f, "output sink unsupported"),
            Self::RegionHandoffUnsupported => write!(f, "sink region handoff unsupported"),
            Self::NonUniformControlFlow => write!(f, "sink requires uniform control flow"),
            Self::CubeDimNotPlaneMultiple {
                cube_dim_units_count,
                plane_width_units_count,
            } => write!(
                f,
                "cube dim ({cube_dim_units_count} units) is not a multiple of plane width ({plane_width_units_count} units)"
            ),
            Self::TotalUnitsExceeded {
                total_units_count,
                max_total_unit_count,
            } => write!(
                f,
                "total units ({total_units_count}) exceed sink limit ({max_total_unit_count})"
            ),
            Self::DynamicCubeCountBounded => {
                write!(
                    f,
                    "dynamic cube count is forbidden when sink bounds total units"
                )
            }
            Self::PlaneGroupOutputForbidden => write!(f, "sink forbids plane-group output"),
            Self::SharedMemoryExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "required shared memory ({required_bytes} bytes) exceeds budget ({budget_bytes} bytes)"
            ),
            Self::PeerMismatch => write!(f, "peer sinks disagree on output shape or contract"),
        }
    }
}

impl core::error::Error for SinkError {}

/// Immutable output geometry and launch grid published by a prepared sink.
#[derive(Debug, Clone)]
pub struct SinkOutputShape {
    /// Vector width bound at the sink boundary, in elements.
    pub width_count: usize,
    /// Total logical elements produced by the launch.
    pub element_count: usize,
    /// Size of each stored output element, in bytes.
    pub elem_size_bytes: usize,
    /// Units per cube of the prepared launch.
    pub cube_dim: CubeDim,
    /// Grid dimensions of the prepared launch.
    pub cube_count: CubeCount,
    /// Dispatch order of cubes across the output grid.
    pub cube_order: CubeOrder,
}

#[cfg(test)]
mod tests {
    use super::SinkError;

    #[test]
    fn peer_mismatch_maps_to_broken_and_others_to_unserved() {
        assert!(SinkError::PeerMismatch.into_decline().is_broken());

        let unserved = [
            SinkError::SinkUnsupported,
            SinkError::RegionHandoffUnsupported,
            SinkError::NonUniformControlFlow,
            SinkError::CubeDimNotPlaneMultiple {
                cube_dim_units_count: 48,
                plane_width_units_count: 32,
            },
            SinkError::TotalUnitsExceeded {
                total_units_count: 1024,
                max_total_unit_count: 512,
            },
            SinkError::DynamicCubeCountBounded,
            SinkError::PlaneGroupOutputForbidden,
            SinkError::SharedMemoryExceeded {
                required_bytes: 128,
                budget_bytes: 64,
            },
        ];
        for error in unserved {
            assert!(!error.into_decline().is_broken(), "{error:?}");
        }
    }
}
