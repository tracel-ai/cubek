use crate::attention::cube::CubeStagedAttentionMicrokernelSettings;
use crate::attention::plane::{PlaneFragmentAttentionMicrokernelSettings, ScoreHolder};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The settings of the staged cube every cube of the hypercube runs: its own walk of its run of the
/// keys is a cube's
/// ([`CubeStagedAttentionMicrokernel`](crate::attention::cube::CubeStagedAttentionMicrokernel)),
/// with every knob a cube has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedAttentionMicrokernelSettings {
    pub cube: CubeStagedAttentionMicrokernelSettings,
}

impl HypercubeStagedAttentionMicrokernelSettings {
    /// The lead: the cube's plane fragments' default, a plane of one head a
    /// cube, its planes reading the score through their windows, what every device's fragments
    /// run.
    pub const DEFAULT: Self = Self {
        cube: CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings {
                score: ScoreHolder::Window,
                ..PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
            },
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::Strided,
        },
    };

    /// The hypercube's settings worth trying on `hw`, this lead first. Only the stage layouts its
    /// cubes' planes lay as named.
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        Self::fragments_listed(self)
            .into_iter()
            .filter(|settings| settings.cube.laid_as_named(hw))
            .collect()
    }
}

impl HypercubeStagedAttentionMicrokernelSettings {
    /// Its default, then the cube's swizzled boxes of fragments over its heads, the score kept in
    /// the fragments: a cube of the cube routine's at its widest, on a run of the keys; then the
    /// one-by-eight box on two planes along a head's queries, and the one-by-four box over two and
    /// four heads on two slots the copy engine fills. Every one holds one plane along its run, as
    /// a staging cube does; the swizzled ones are listed only where the device reads them so.
    fn fragments_listed(lead: Self) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        let swizzled = [(1, 8), (2, 4), (2, 8)].map(|(rows, keys)| Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(rows, keys),
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // A prompt of few heads leaves the device short of cubes. Two planes along the queries,
        // the keys split four ways across cubes, take Qwen3-0.6B's and Qwen3-1.7B's prompt of 512
        // on an RTX PRO 6000 to 43 µs, from the cube routine's 49 on the same planes and 74 on one.
        let split = Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                planes_along_queries: count(2),
                ..swizzled[0].cube
            },
        };
        // A box of two or four heads on the one-by-four box, its stages on two slots the copy
        // engine fills: the cube routine's widest boxes, which fit beside a cube's partial once
        // the walk hands their stages on. Qwen3-8B's last 8k prompt chunk on an RTX PRO 6000
        // (32/8 heads, 512 queries over 8192 keys) takes 326 µs on four cubes a box, from the
        // cube routine's 406 on a cube a box, which leaves 60 of the device's 188 SMs idle.
        let copied = [(2, 4), (4, 2)].map(|(heads, planes)| Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 4),
                heads: count(heads),
                planes_along_queries: count(planes),
                pipelining: Pipelining::DOUBLE,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // The cube routine's fastest box on a long prompt: one by eight over four heads and two
        // planes along their queries, two stages in flight.
        let wide = Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 8),
                heads: count(4),
                planes_along_queries: count(2),
                pipelining: Pipelining::DOUBLE,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        };
        [lead]
            .into_iter()
            .chain(swizzled)
            .chain([split])
            .chain(copied)
            .chain([wide])
            .collect()
    }
}

/// Its cube's plane, then what of the cube is not a plane of one head: the heads, the planes along
/// a head's queries and along its keys, the stages in flight and the layout.
impl core::fmt::Display for HypercubeStagedAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let cube = &self.cube;
        write!(f, "{}", cube.plane)?;
        for (name, count) in [
            ("heads", cube.heads),
            ("planes_along_queries", cube.planes_along_queries),
            ("planes_along_keys", cube.planes_along_keys),
        ] {
            if count.get() > 1 {
                write!(f, " {name}={count}")?;
            }
        }
        write!(f, "{}{}", cube.pipelining, cube.layout)
    }
}
