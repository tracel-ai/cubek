use crate::attention::plane::ScoreHolder;
use crate::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernelSettings;
use core::num::NonZeroUsize;

/// The plane microkernel's settings and the planes along a cube's keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeKeyGradientMicrokernelSettings {
    pub plane: PlaneKeyGradientMicrokernelSettings,
    /// Planes along the keys, which read the queries it stages.
    pub planes_along_keys: NonZeroUsize,
}

impl CubeKeyGradientMicrokernelSettings {
    /// The plane microkernel's default, two planes along the keys.
    pub const DEFAULT: Self = Self {
        plane: PlaneKeyGradientMicrokernelSettings::DEFAULT,
        planes_along_keys: NonZeroUsize::new(2).unwrap(),
    };

    /// Where its planes keep their score.
    pub fn holder(&self) -> ScoreHolder {
        self.plane.score
    }

    /// The default, then one plane and four planes a cube, then each plane setting beyond the
    /// default, then a fragment of keys a plane, held, on two, four and eight planes: a cube's box
    /// as wide as two fragments a plane's, each plane's gradients half as many registers; and
    /// stages of eight query fragments, which four planes still share in whole rows of the
    /// instruction.
    pub(crate) fn listed() -> Vec<Self> {
        let lead = Self::DEFAULT;
        let cubes = [1, 4].map(|planes| Self {
            planes_along_keys: NonZeroUsize::new(planes).unwrap(),
            ..lead
        });
        let planes = PlaneKeyGradientMicrokernelSettings::LISTED
            .into_iter()
            .skip(1)
            .map(|plane| Self { plane, ..lead });
        let narrow =
            [(2, 4), (2, 8), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8)].map(|(queries, planes)| {
                Self {
                    plane: PlaneKeyGradientMicrokernelSettings::fragments(1, queries)
                        .score_in_fragments(),
                    planes_along_keys: NonZeroUsize::new(planes).unwrap(),
                }
            });
        core::iter::once(lead)
            .chain(cubes)
            .chain(planes)
            .chain(narrow)
            .collect()
    }
}

impl core::fmt::Display for CubeKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes_kv={}", self.plane, self.planes_along_keys)
    }
}
