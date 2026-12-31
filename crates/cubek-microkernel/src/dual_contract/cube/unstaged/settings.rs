use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::plane::PlaneShuffleDualContractMicrokernelSettings;
use core::num::NonZeroUsize;

/// The settings of the plane shuffle on each of its planes, the heads a cube holds and the planes
/// each head's queries and keys are laid over. Its planes read their keys where they lie, so the
/// cube stages nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnstagedDualContractMicrokernelSettings {
    pub plane: PlaneShuffleDualContractMicrokernelSettings,
    /// Heads of the group one cube holds.
    pub heads: NonZeroUsize,
    /// Planes along one head's queries.
    pub planes_along_queries: NonZeroUsize,
    /// Planes along the keys of the same rows, each taking its block of every step.
    pub planes_along_keys: NonZeroUsize,
}

impl CubeUnstagedDualContractMicrokernelSettings {
    /// The lead: four planes of the plane shuffle's default splitting one head's keys, a cube's
    /// worth of planes on every box of rows, where the shuffle alone would leave a cube one plane.
    pub const DEFAULT: Self = Self {
        plane: PlaneShuffleDualContractMicrokernelSettings::DEFAULT,
        heads: NonZeroUsize::new(1).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        planes_along_keys: NonZeroUsize::new(4).unwrap(),
    };

    /// The cube's settings worth trying, this lead first: a star off it, two and eight planes along
    /// a head's keys, eight rows a plane, eight units on a key (at both the lead's and eight planes
    /// along a head's keys), thirty-two units on a key, four keys in flight, four heads a cube, and
    /// two planes along a head's queries.
    pub fn listed(self) -> Vec<Self> {
        let (lead, plane) = (self, self.plane);
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let along_keys = [2, 8].map(|planes| Self {
            planes_along_keys: count(planes),
            ..lead
        });
        let with = |plane| Self { plane, ..lead };
        let rows = with(PlaneShuffleDualContractMicrokernelSettings {
            seq_q: count(8),
            ..plane
        });
        let units_8 = with(PlaneShuffleDualContractMicrokernelSettings {
            units_per_key: count(8),
            ..plane
        });
        let units_8_wide = Self {
            planes_along_keys: count(8),
            ..units_8
        };
        let units = with(PlaneShuffleDualContractMicrokernelSettings {
            units_per_key: count(32),
            ..plane
        });
        let in_flight = with(PlaneShuffleDualContractMicrokernelSettings {
            keys_in_flight: count(4),
            ..plane
        });
        let heads = Self {
            heads: count(4),
            ..lead
        };
        let split = Self {
            planes_along_queries: count(2),
            ..lead
        };
        [lead]
            .into_iter()
            .chain(along_keys)
            .chain([rows, units_8, units_8_wide, units, in_flight, heads, split])
            .collect()
    }
}

impl CubeUnstagedDualContractMicrokernelSettings {
    /// The planes it asks a cube for, before an item's group bounds its heads.
    pub(crate) fn plane_layout(&self) -> CubePlaneLayout {
        CubePlaneLayout::new(
            self.heads,
            self.planes_along_queries,
            self.planes_along_keys,
        )
    }
}

impl core::fmt::Display for CubeUnstagedDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} heads={} planes_along_queries={} planes_along_keys={}",
            self.plane, self.heads, self.planes_along_queries, self.planes_along_keys
        )
    }
}
