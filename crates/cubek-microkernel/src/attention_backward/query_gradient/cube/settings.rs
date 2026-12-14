use crate::attention::plane::ScoreHolder;
use crate::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernelSettings;
use core::num::NonZeroUsize;

/// The plane microkernel's settings, the heads a cube holds and the planes along each head's
/// queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeQueryGradientMicrokernelSettings {
    pub plane: PlaneQueryGradientMicrokernelSettings,
    /// Heads of the group one cube holds, which read the keys it stages.
    pub heads: NonZeroUsize,
    /// Planes along one head's queries.
    pub planes_along_queries: NonZeroUsize,
}

impl CubeQueryGradientMicrokernelSettings {
    /// The plane microkernel's default, two planes along one head's queries.
    pub const DEFAULT: Self = Self {
        plane: PlaneQueryGradientMicrokernelSettings::DEFAULT,
        heads: NonZeroUsize::new(1).unwrap(),
        planes_along_queries: NonZeroUsize::new(2).unwrap(),
    };

    /// Where its planes keep their score.
    pub fn holder(&self) -> ScoreHolder {
        self.plane.score
    }

    /// The default, then one plane, four planes and two heads a cube, then each plane setting
    /// beyond the default, then a held plane of one query fragment four along the queries, and
    /// one a head over four heads of a group: a narrow plane's stage of keys read by four planes.
    pub(crate) fn listed() -> Vec<Self> {
        let lead = Self::DEFAULT;
        let cubes = [(1, 1), (1, 4), (2, 1)].map(|(heads, planes)| Self {
            heads: NonZeroUsize::new(heads).unwrap(),
            planes_along_queries: NonZeroUsize::new(planes).unwrap(),
            ..lead
        });
        let planes = PlaneQueryGradientMicrokernelSettings::LISTED
            .into_iter()
            .skip(1)
            .map(|plane| Self { plane, ..lead });
        let held_four = [(1, 4), (4, 1)].map(|(heads, planes)| Self {
            plane: PlaneQueryGradientMicrokernelSettings::NARROW_HELD,
            heads: NonZeroUsize::new(heads).unwrap(),
            planes_along_queries: NonZeroUsize::new(planes).unwrap(),
        });
        core::iter::once(lead)
            .chain(cubes)
            .chain(planes)
            .chain(held_four)
            .collect()
    }
}

impl core::fmt::Display for CubeQueryGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} heads={} planes_q={}",
            self.plane, self.heads, self.planes_along_queries
        )
    }
}
