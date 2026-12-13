use crate::attention::plane::ScoreHolder;
use crate::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernelSettings;
use crate::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernelSettings;
use core::num::NonZeroUsize;

/// The cube microkernel's settings every cube runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeKeyGradientMicrokernelSettings {
    pub cube: CubeKeyGradientMicrokernelSettings,
}

impl HypercubeKeyGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self {
        cube: CubeKeyGradientMicrokernelSettings::DEFAULT,
    };

    /// Where its planes keep their score.
    pub fn holder(&self) -> ScoreHolder {
        self.cube.holder()
    }

    /// The cube microkernel's listed settings, then wider boxes of keys, each read through windows
    /// and held in fragments: each cube adds into the query's gradient once a stage whatever its
    /// planes, so the more keys a cube holds, the fewer cubes add into each query's. A held box of
    /// one plane meets no other in shared memory.
    pub(crate) fn listed() -> Vec<Self> {
        let wider = [
            (2, 2, 8),
            (1, 1, 4),
            (1, 1, 8),
            (4, 2, 4),
            (2, 4, 4),
            (4, 2, 1),
            (2, 4, 1),
        ]
        .into_iter()
        .flat_map(|(keys, queries, planes)| {
            let plane = PlaneKeyGradientMicrokernelSettings::fragments(keys, queries);
            [plane, plane.score_in_fragments()].map(|plane| CubeKeyGradientMicrokernelSettings {
                plane,
                planes_along_keys: NonZeroUsize::new(planes).unwrap(),
            })
        });
        CubeKeyGradientMicrokernelSettings::listed()
            .into_iter()
            .chain(wider)
            .map(|cube| Self { cube })
            .collect()
    }
}

impl core::fmt::Display for HypercubeKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube)
    }
}
