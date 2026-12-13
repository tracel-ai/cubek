use crate::attention::plane::ScoreHolder;
use crate::attention::{G, Q, S};
use crate::attention_backward::query_gradient::plane::{
    PlaneQueryGradientMicrokernel, PlaneQueryGradientMicrokernelSettings,
};
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// A box of queries of some heads of the group a cube owns: its planes each take a box of one
/// head's queries with the plane microkernel's step, the cube staging every query's own operands
/// once and each stage of keys and values once for all its planes. Every head of the group reads
/// the same keys, which is what makes a cube worth more than its planes.
///
/// The cube owns the staging, its ring met on `sync_cube`; each plane holds its windows and its
/// sum, met on `sync_plane`, and writes its own queries' gradient and dot products.
///
/// # Guarantees
///
/// - [`query_gradient`](Self::query_gradient) writes the dot products and the query's gradient
///   whole, never adding into what the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeQueryGradientMicrokernel {
    /// Each plane's microkernel.
    #[cube(comptime)]
    plane: PlaneQueryGradientMicrokernel,
    /// Heads of the group a cube holds, a whole number of which make the group.
    #[cube(comptime)]
    heads: NonZeroUsize,
    /// Planes along one head's queries.
    #[cube(comptime)]
    planes_along_queries: NonZeroUsize,
}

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

#[cube]
impl CubeQueryGradientMicrokernel {
    /// One cube's queries of some heads: each plane's dot products of the output with its
    /// gradient, then its queries' gradient over the first `steps` steps of the cube's walk
    /// through `S`, each plane taking every stage with the plane microkernel's step. Run by every
    /// unit of one cube together; it reads every input tile, writes `delta` and `query_gradient`,
    /// and meets the cube on cube barriers.
    ///
    /// The cube stages its box of the query and of the output's gradient once, and the keys and
    /// values a stage at a time for all its planes, as many stages in flight as `pipelining` says.
    ///
    /// # Assumptions
    ///
    /// - `cube` is the cube's region of a partitioning holding [`tiling`](Self::tiling) below its
    ///   cubes, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a key past the edge reads
    ///   zero and is masked there.
    #[allow(clippy::too_many_arguments)]
    pub fn query_gradient<EA: Float, ES: Float>(
        &self,
        cube: &Region,
        query_gradient: &Tile,
        delta: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        bias: &Tile,
        steps: usize,
        scale: EA,
        #[comptime] pipelining: Pipelining,
    ) {
        microkernel::cube_query_gradient::<EA, ES>(
            cube,
            query_gradient,
            delta,
            query,
            key,
            value,
            out,
            out_gradient,
            logsumexp,
            bias,
            steps,
            scale,
            comptime!(CubeQueryGradientMicrokernel {
                plane: self.plane,
                heads: self.heads,
                planes_along_queries: self.planes_along_queries,
            }),
            pipelining,
        )
    }
}

impl CubeQueryGradientMicrokernel {
    /// The levels inside one cube's queries, which a routine states the rest of the partitioning
    /// around: its planes over the heads and the queries, each on the plane microkernel's stage
    /// ([`PlaneQueryGradientMicrokernel::step_tiling`]), walked through all of `S`.
    pub fn tiling(&self) -> Levels {
        self.plane
            .step_tiling()
            .planes(&self.planes())
            .walk_every(&[S])
    }

    /// Queries of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plane.seq_q() * self.planes_along_queries.get()
    }

    /// Keys one stage holds.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv()
    }

    /// Planes a cube holds.
    pub fn plane_count(&self) -> usize {
        self.heads.get() * self.planes_along_queries.get()
    }

    /// Bytes of shared memory one cube holds beside its stages: its box of the query and the
    /// output's gradient, staged once, and every plane's own while it walks.
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.heads.get() * self.seq_q() * item.staged_row_bytes() + self.walk_bytes(item)
    }

    /// Bytes of shared memory every plane of a cube holds while it walks.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.plane_count() * self.plane.walk_bytes(item)
    }
}

impl CubeQueryGradientMicrokernel {
    /// The score's grid below the cube's planes.
    fn score_levels(&self) -> Vec<Level> {
        self.plane.score_levels(&self.planes())
    }

    /// The grid of the gradient against the probabilities below the cube's planes.
    fn score_gradient_levels(&self) -> Vec<Level> {
        self.plane.score_gradient_levels(&self.planes())
    }

    /// Its planes over the heads and along each head's queries.
    fn planes(&self) -> [(Dimension, usize); 2] {
        [(G, self.heads.get()), (Q, self.planes_along_queries.get())]
    }
}

/// Its planes' microkernel and its own settings.
impl core::fmt::Display for CubeQueryGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} heads={} planes_q={}",
            self.plane, self.heads, self.planes_along_queries
        )
    }
}

impl Microkernel for CubeQueryGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = CubeQueryGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane backward microkernel runs on a cmma instruction, or \
         a manual mma of 16-bit operands whose accumulator the device reads as its A, of the \
         operands' element summing in f32, whose k divides the head and value dims and a stage's \
         keys and whose n divides the head dim, on a device that commits to one plane width, its \
         scratch bouncing the sum through shared memory only where the instruction drains so; \
         and a cube's heads divide the group";

    /// The default, then one plane, four planes and two heads a cube, then each plane setting
    /// beyond the default, then a held plane of one query fragment four along the queries, and
    /// one a head over four heads of a group: a narrow plane's stage of keys read by four planes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        settings(hw)
    }

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        PlaneQueryGradientMicrokernel::admits(item)
    }

    /// The plane microkernel's candidates, the settings' heads a cube and planes along each head's
    /// queries. None where the cube's heads do not divide the group: the last cube's would
    /// overhang it.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let cube = *settings;
        let divides = item.group.is_multiple_of(cube.heads.get());
        PlaneQueryGradientMicrokernel::candidates(hw, item, &settings.plane)
            .filter(move |_| divides)
            .map(move |plane| Self {
                plane,
                heads: cube.heads,
                planes_along_queries: cube.planes_along_queries,
            })
    }

    /// Its planes', whose reads its stages copy.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        self.plane.vectorize(&(), vectorization);
    }

    /// Its planes' work; its stages are its routine's to count.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, &(), planes, estimate);
    }
}

/// [`CubeQueryGradientMicrokernel::settings`].
fn settings(hw: &Hardware) -> Vec<CubeQueryGradientMicrokernelSettings> {
    let lead = CubeQueryGradientMicrokernelSettings::DEFAULT;
    let cubes =
        [(1, 1), (1, 4), (2, 1)].map(|(heads, planes)| CubeQueryGradientMicrokernelSettings {
            heads: NonZeroUsize::new(heads).unwrap(),
            planes_along_queries: NonZeroUsize::new(planes).unwrap(),
            ..lead
        });
    let planes = PlaneQueryGradientMicrokernel::settings(hw)
        .into_iter()
        .skip(1)
        .map(|plane| CubeQueryGradientMicrokernelSettings { plane, ..lead });
    let narrow = PlaneQueryGradientMicrokernelSettings::fragments(1, 4).score_in_fragments();
    let held_four = [(1, 4), (4, 1)].map(|(heads, planes)| CubeQueryGradientMicrokernelSettings {
        plane: narrow,
        heads: NonZeroUsize::new(heads).unwrap(),
        planes_along_queries: NonZeroUsize::new(planes).unwrap(),
    });
    core::iter::once(lead)
        .chain(cubes)
        .chain(planes)
        .chain(held_four)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// An H100 offering the fragment API's `f16` `16 × 16 × 16`, summed in `f32`.
    fn nvidia() -> Hardware {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        };
        devices::offering_cmma(devices::h100(), [shape])
    }

    fn item(group: usize) -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: F16,
            sum: F32,
            group,
            head_dim: 64,
            val_dim: 64,
        }
    }

    /// Two heads a cube run on a group of four and none on a group of three, whose last cube's
    /// heads would overhang the group.
    #[test]
    fn a_cube_runs_only_heads_that_divide_the_group() {
        let settings = CubeQueryGradientMicrokernelSettings {
            heads: NonZeroUsize::new(2).unwrap(),
            ..CubeQueryGradientMicrokernelSettings::DEFAULT
        };
        let count = |group| {
            CubeQueryGradientMicrokernel::candidates(&nvidia(), &item(group), &settings).count()
        };
        assert_ne!(count(4), 0);
        assert_eq!(count(3), 0);
    }
}
