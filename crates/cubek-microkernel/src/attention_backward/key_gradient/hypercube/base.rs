use crate::attention::plane::ScoreHolder;
use crate::attention_backward::key_gradient::cube::{
    CubeKeyGradientMicrokernel, CubeKeyGradientMicrokernelSettings,
};
use crate::attention_backward::key_gradient::plane::{
    PlaneKeyGradientMicrokernel, PlaneKeyGradientMicrokernelSettings,
};
use crate::attention_backward::{
    AttentionBackwardOperand, AttentionBackwardWorkItem, BoundProduct, estimate_beside,
};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Level, Levels, Partitioning};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// Every cube of the launch owning a box of keys of one key head, as the cube microkernel does,
/// and adding its share of the query's gradient into one sum every cube that sees those queries
/// adds into: that sum is the hypercube's dependent work.
///
/// Each plane takes every stage with the plane microkernel's step, then contracts
/// `scale · score_gradient · key` for the stage's queries out of the score's gradient the step
/// leaves cast in its window. The planes, which split the stage's keys, meet in shared memory, and
/// the cube adds their sum into the query's gradient atomically, once a stage
/// ([`QueryGradientShare`](crate::attention_backward::key_gradient::cube::QueryGradientShare)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeKeyGradientMicrokernel {
    pub cube: CubeKeyGradientMicrokernel,
    /// The query gradient's fragments: a stage's queries by the whole head dim, walking the
    /// plane's keys.
    pub query_gradient: PlaneFragmentMatmulMicrokernel,
    pub settings: HypercubeKeyGradientMicrokernelSettings,
}

/// The cube microkernel's settings every cube runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeKeyGradientMicrokernelSettings {
    pub cube: CubeKeyGradientMicrokernelSettings,
}

impl HypercubeKeyGradientMicrokernelSettings {
    /// Whether its planes keep their score in fragments, on the manual `mma`.
    pub fn holds_its_score(&self) -> bool {
        self.cube.holds_its_score()
    }

    pub const DEFAULT: Self = Self {
        cube: CubeKeyGradientMicrokernelSettings::DEFAULT,
    };
}

impl core::fmt::Display for HypercubeKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube)
    }
}

impl HypercubeKeyGradientMicrokernel {
    /// The cube microkernel's levels: a cube's planes along its keys, walked through all of `Q`
    /// and every head of the group.
    pub fn tiling(&self) -> Levels {
        self.cube.tiling()
    }

    /// Keys a cube's box holds.
    pub fn seq_kv(&self) -> usize {
        self.cube.seq_kv()
    }

    /// Queries one stage holds.
    pub fn seq_q(&self) -> usize {
        self.cube.seq_q()
    }

    /// Planes a cube holds.
    pub fn plane_count(&self) -> usize {
        self.cube.plane_count()
    }

    /// The score's grid below the cube's planes.
    pub fn score_levels(&self) -> Vec<Level> {
        self.cube.score_levels()
    }

    /// The grid of the gradient against the probabilities below the cube's planes.
    pub fn score_gradient_levels(&self) -> Vec<Level> {
        self.cube.score_gradient_levels()
    }

    /// Bytes of shared memory one cube holds beside its stages, outside its walk: the cube
    /// microkernel's, and, its score held in fragments, the window each step leaves the score's
    /// gradient cast in for the share to read transposed.
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        let left = match self.cube.plane.holder() {
            ScoreHolder::Fragments => self.seq_kv() * self.seq_q() * item.element.size(),
            ScoreHolder::Window => 0,
        };
        self.cube.window_bytes(item) + left
    }

    /// Bytes of shared memory the walk's body opens for a stage's share of the query's gradient:
    /// the fragments every plane's part bounces through, and, where planes split the keys and read
    /// the score through windows, the sum they meet in. A walk holds them once a body it expands ([`StageRing::bodies`]).
    ///
    /// [`StageRing::bodies`]: cubek_std::microkernel::StageRing::bodies
    pub fn share_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        let bounced = self.query_gradient.scratch_bytes(
            &item.summed_query_gradient(item.element),
            self.cube.plane.settings.scratch,
        );
        let met = match self.meets_in_shared() {
            true => self.seq_q() * item.head_dim * item.sum.size(),
            false => 0,
        };
        self.plane_count() * bounced + met
    }

    /// Whether its planes meet in shared memory to sum a stage's share of the query's gradient:
    /// where they split the keys and read the score through windows. Held, the planes add their
    /// own rows and meet on nothing.
    pub fn meets_in_shared(&self) -> bool {
        self.plane_count() > 1 && self.cube.plane.holder() == ScoreHolder::Window
    }
}

/// Its cube's microkernel.
impl core::fmt::Display for HypercubeKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube)
    }
}

impl Microkernel for HypercubeKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = HypercubeKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = Partitioning;

    const DECLINE: &'static str = PlaneKeyGradientMicrokernel::DECLINE;

    /// The cube microkernel's, then wider boxes of keys, each read through windows and held in
    /// fragments: each cube adds into the query's gradient once a stage whatever its planes, so the
    /// more keys a cube holds, the fewer cubes add into each query's. A held box of one plane meets
    /// no other in shared memory.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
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
        CubeKeyGradientMicrokernel::settings(hw)
            .into_iter()
            .chain(wider)
            .map(|cube| Self::Settings { cube })
            .collect()
    }

    /// The cube microkernel's candidates, the query's gradient on their score's instruction: a
    /// stage's queries by the head dim, walking the plane's keys in steps of its `k`.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let hypercube = *settings;
        let query_item = item.summed_query_gradient(item.element);
        let head = item.head_dim;
        let candidates: Vec<_> = CubeKeyGradientMicrokernel::candidates(hw, item, &settings.cube)
            .filter_map(|cube| {
                let plane = cube.plane;
                // The query's gradient runs on the score's instruction over the plane's own box:
                // its rows a stage's queries, its contraction the plane's keys, each in the
                // instruction's own steps, which a manual `mma`'s `m` and `n` make differ.
                // A cube reading its score through windows has each plane take every query of a
                // stage over its own keys; one holding it has each take its own rows of them over
                // all the cube's keys ([`QueryGradientShare`]), which the planes split evenly.
                let [(_, m), (_, n), (_, k)] = plane.score.instruction.shape();
                let head_columns = PlaneKeyGradientMicrokernel::steps(head, n)?;
                // Held, the planes split the stage's part in a grid: as many ways along its rows
                // as whole fragments of rows allow, the rest of them along the head dim.
                let (rows, columns, keys) = match plane.holder() {
                    ScoreHolder::Window => (plane.seq_q(), head_columns.get(), plane.seq_kv()),
                    ScoreHolder::Fragments => {
                        let planes = cube.plane_count();
                        let along_rows = (1..=planes).rev().find(|&ways| {
                            planes.is_multiple_of(ways) && plane.seq_q().is_multiple_of(ways * m)
                        })?;
                        let along_columns = planes / along_rows;
                        head_columns.get().is_multiple_of(along_columns).then(|| {
                            (
                                plane.seq_q() / along_rows,
                                head_columns.get() / along_columns,
                                cube.seq_kv(),
                            )
                        })?
                    }
                };
                let query_rows = PlaneKeyGradientMicrokernel::steps(rows, m)?;
                let part_columns = NonZeroUsize::new(columns)?;
                // A part of one fragment contracts at no grid level: the held contraction steps a
                // grid of fragments.
                if query_rows.get() * part_columns.get() == 1 {
                    return None;
                }
                let key_steps = PlaneKeyGradientMicrokernel::steps(keys, k)?;
                Some(Self {
                    cube,
                    query_gradient: PlaneKeyGradientMicrokernel::beside(
                        hw,
                        plane.score,
                        &query_item,
                        (query_rows, part_columns, key_steps),
                    ),
                    settings: hypercube,
                })
            })
            .collect();
        candidates.into_iter()
    }

    /// Its cube's, and the query's gradient's: it reads the keys, and adds into the sum a value at
    /// a time, as an atomic element is added.
    fn vectorize(
        &self,
        partitioning: &Partitioning,
        vectorization: &mut Vectorization<AttentionBackwardOperand>,
    ) {
        use AttentionBackwardOperand as Operand;
        self.cube.vectorize(partitioning, vectorization);
        BoundProduct {
            microkernel: self.query_gradient,
            lhs: None,
            rhs: Some(Operand::Key),
            out: Some(Operand::QueryGradient),
        }
        .restate(vectorization);
        // A unit of a manual-mma fragment holds its cells in pairs along a row: the sum takes a
        // pair at a time, one atomic add of both where the device adds vectors.
        vectorization.require(VectorRequirement::Access {
            operand: Operand::QueryGradient,
            elements: 2,
        });
    }

    /// Its cube's work, and the query's gradient's beside it on the same instruction.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        partitioning: &Partitioning,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, partitioning, planes, estimate);
        let cube = estimate.work.take();
        estimate_beside(
            [(
                self.query_gradient,
                item.summed_query_gradient(item.element),
            )],
            planes,
            estimate,
        );
        estimate.work = cube.and_then(|cube| estimate.work.take().map(|block| cube.beside(block)));
    }
}
