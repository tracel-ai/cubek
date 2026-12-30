use crate::dual_contract::cube::CubeUnstagedDualContractMicrokernelSettings;
use crate::dual_contract::plane::PlaneShuffleDualContractMicrokernelSettings;
use core::num::NonZeroUsize;

/// The settings of the unstaged cube every cube of the hypercube runs: its own walk of its run of
/// the keys is a cube's
/// ([`CubeUnstagedDualContractMicrokernel`](crate::dual_contract::cube::CubeUnstagedDualContractMicrokernel)),
/// with every knob a cube has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeUnstagedDualContractMicrokernelSettings {
    pub cube: CubeUnstagedDualContractMicrokernelSettings,
}

impl HypercubeUnstagedDualContractMicrokernelSettings {
    /// The lead: the plane shuffle's default, a plane of one head a cube.
    pub const DEFAULT: Self = Self {
        cube: CubeUnstagedDualContractMicrokernelSettings {
            plane: PlaneShuffleDualContractMicrokernelSettings::DEFAULT,
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
        },
    };

    /// The hypercube's settings worth trying, this lead first: every one of two, four and eight
    /// rows a plane, eight and sixteen units on a key and two and
    /// four keys in flight, a plane a cube; then four planes along a cube's run of the keys over
    /// the same units and keys at two rows, four and eight planes at four rows, and four planes at
    /// eight rows.
    ///
    /// A decode step's rows are its head group: two, four or eight query heads to a key head. A
    /// plane of four rows on a group of two spends half its arithmetic on rows that hold no query.
    ///
    /// Planes along the keys put more reads in flight on a cube without adding slots to merge: a
    /// cube's planes merge into its one slot before it is stored.
    pub fn listed(self) -> Vec<Self> {
        let lead = self;
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let plane =
            |rows, units_per_key, keys_in_flight| PlaneShuffleDualContractMicrokernelSettings {
                seq_q: count(rows),
                units_per_key: count(units_per_key),
                keys_in_flight: count(keys_in_flight),
            };
        let mut layouts = Vec::new();
        for (rows, planes_along_keys) in [(2, 1), (4, 1), (8, 1), (2, 4), (4, 2), (4, 4), (4, 8)] {
            for units_per_key in [8, 16] {
                for keys_in_flight in [2, 4] {
                    layouts.push((
                        plane(rows, units_per_key, keys_in_flight),
                        planes_along_keys,
                    ));
                }
            }
        }
        layouts.push((plane(8, 16, 2), 4));
        layouts
            .into_iter()
            .map(|(plane, planes_along_keys)| Self {
                cube: CubeUnstagedDualContractMicrokernelSettings {
                    plane,
                    planes_along_keys: count(planes_along_keys),
                    ..lead.cube
                },
            })
            .collect()
    }
}

/// Its cube's plane, then what of the cube is not a plane of one head: the heads, the planes along
/// a head's queries and along its keys.
impl core::fmt::Display for HypercubeUnstagedDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.cube.plane, self.cube.plane_layout())
    }
}
