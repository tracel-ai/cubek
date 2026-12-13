use crate::attention::plane::ScoreHolder;
use crate::attention_backward::base::{BoundProduct, HeldProduct};
use crate::attention_backward::key_gradient::cube::{
    CubeKeyGradientMicrokernel, CubeKeyGradientMicrokernelSettings,
};
use crate::attention_backward::key_gradient::plane::{
    PlaneKeyGradientMicrokernel, PlaneKeyGradientMicrokernelSettings,
};
use crate::attention_backward::key_gradient::share::QueryGradientShare;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// Every cube of the launch owning a box of keys of one key head, as the cube microkernel does,
/// and adding its share of the query's gradient into one sum every cube that sees those queries
/// adds into: that sum is the hypercube's dependent work.
///
/// Each plane takes every stage with the plane microkernel's step, then contracts
/// `scale · score_gradient · key` for the stage's queries out of the score's gradient the step
/// leaves cast in its window. The planes, which split the stage's keys, meet in shared memory, and
/// the cube adds their sum into the query's gradient atomically, once a stage.
///
/// # Guarantees
///
/// - [`key_gradient`](Self::key_gradient) writes both of its own gradients whole, never adding
///   into what the tiles held, and only adds into the query's gradient.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeKeyGradientMicrokernel {
    /// Every cube's microkernel.
    #[cube(comptime)]
    cube: CubeKeyGradientMicrokernel,
    /// The query gradient's fragments: a stage's queries by the whole head dim, walking the
    /// plane's keys.
    #[cube(comptime)]
    query_gradient: PlaneFragmentMatmulMicrokernel,
}

/// How a cube's planes sum a stage's share of the query's gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryGradientMeeting {
    /// The planes split the keys and read the score through windows: they meet in shared memory,
    /// and the cube adds their sum once.
    SharedMemory,
    /// Each plane adds its own rows, meeting no other.
    Apart,
}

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
}

impl core::fmt::Display for HypercubeKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube)
    }
}

#[cube]
impl HypercubeKeyGradientMicrokernel {
    /// One cube's keys of one key head, as [`CubeKeyGradientMicrokernel::key_gradient`] computes
    /// them, each stage then adding `scale · score_gradient · key` for the stage's queries into
    /// `query_gradient`, which every cube that sees those queries adds into. Run by every unit of
    /// one cube together; it reads every input tile, writes both of its own gradients, adds
    /// atomically into `query_gradient`, and meets the cube on cube barriers.
    ///
    /// # Assumptions
    ///
    /// - The assumptions of [`CubeKeyGradientMicrokernel::key_gradient`].
    /// - `query_gradient` is windowed to `cube`, and adds atomically.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float, ES: Float>(
        &self,
        cube: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        query_gradient: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        delta: &Tile,
        bias: &Tile,
        first_step: usize,
        scale: EA,
        #[comptime] pipelining: Pipelining,
    ) {
        let share = QueryGradientShare {
            sum: query_gradient.clone(),
            product: comptime!(self.query_gradient),
        };
        comptime!(self.cube)
            .runtime()
            .key_gradient_sharing::<EA, ES>(
                cube,
                key_gradient,
                value_gradient,
                share,
                query,
                key,
                value,
                out_gradient,
                logsumexp,
                delta,
                bias,
                first_step,
                scale,
                pipelining,
            )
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

    /// Every cube's microkernel, whose walk owned by keys each cube runs.
    pub fn cube(&self) -> CubeKeyGradientMicrokernel {
        self.cube
    }

    /// Bytes of shared memory one cube holds beside its stages, outside its walk: the cube
    /// microkernel's, and, its score held in fragments, the window each step leaves the score's
    /// gradient cast in for the share to read transposed.
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        let left = match self.cube.holder() {
            ScoreHolder::Fragments => self.seq_kv() * self.seq_q() * item.element.size(),
            ScoreHolder::Window => 0,
        };
        self.cube.window_bytes(item) + left
    }

    /// Bytes of shared memory the walk's body opens for a stage's share of the query's gradient:
    /// the fragments every plane's part bounces through, and, where planes split the keys and read
    /// the score through windows, the sum they meet in. A walk holds them once a body it expands
    /// ([`RingLayout::body_count`]).
    ///
    /// [`RingLayout::body_count`]: cubek_std::microkernel::RingLayout::body_count
    pub fn share_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        share_bytes(self, item)
    }

    /// How its planes sum a stage's share of the query's gradient: in shared memory where they
    /// split the keys and read the score through windows; apart where the cube holds one plane,
    /// or its planes hold their score and add their own rows.
    pub fn meeting(&self) -> QueryGradientMeeting {
        meeting(self.plane_count(), self.cube.holder())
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
    type CubeSpace = ();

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

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        CubeKeyGradientMicrokernel::admits(item)
    }

    /// The cube microkernel's candidates, the query's gradient on their score's instruction: a
    /// stage's queries by the head dim, walking the plane's keys in steps of its `k`.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let query_item = item.summed_query_gradient(item.element);
        let head = item.head_dim;
        CubeKeyGradientMicrokernel::candidates(hw, item, &settings.cube).filter_map(move |cube| {
            let plane = cube.plane();
            // The query's gradient runs on the score's instruction over the plane's own box:
            // its rows a stage's queries, its contraction the plane's keys, each in the
            // instruction's own steps, which a manual `mma`'s `m` and `n` make differ.
            // A cube reading its score through windows has each plane take every query of a
            // stage over its own keys; one holding it has each take its own rows of them over
            // all the cube's keys ([`QueryGradientShare`]), which the planes split evenly.
            let [(_, m), (_, n), (_, k)] = plane.score().instruction().shape();
            let head_columns = steps(head, n)?;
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
            let query_rows = steps(rows, m)?;
            let part_columns = NonZeroUsize::new(columns)?;
            // A part of one fragment contracts at no grid level: the held contraction steps a
            // grid of fragments.
            if query_rows.get() * part_columns.get() == 1 {
                return None;
            }
            let key_steps = steps(keys, k)?;
            Some(Self {
                cube,
                query_gradient: plane.score().beside(
                    hw,
                    &query_item,
                    query_rows,
                    part_columns,
                    key_steps,
                ),
            })
        })
    }

    /// Its cube's, and the query's gradient's: it reads the keys, and adds into the sum a value at
    /// a time, as an atomic element is added.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        use AttentionBackwardOperand as Operand;
        self.cube.vectorize(&(), vectorization);
        let share = BoundProduct {
            microkernel: self.query_gradient,
            lhs: None,
            rhs: Some(Operand::Key),
            out: Some(Operand::QueryGradient),
        };
        vectorization.restate(BoundProduct::requirements(&[share]), Some);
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
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, &(), planes, estimate);
        let share = HeldProduct {
            microkernel: self.query_gradient,
            item: item.summed_query_gradient(item.element),
        };
        let share = HeldProduct::plane_work(&[share], planes.width);
        estimate.work = estimate
            .work
            .zip(share)
            .map(|(cube, share)| cube.beside(share));
    }
}

/// `extent` in steps of `step`, where they divide it: the share's fragments of the part its
/// planes split ([`PlaneFragmentMatmulMicrokernel::beside`]).
fn steps(extent: usize, step: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(extent / step).filter(|_| extent.is_multiple_of(step))
}

/// [`HypercubeKeyGradientMicrokernel::share_bytes`].
fn share_bytes(
    hypercube: &HypercubeKeyGradientMicrokernel,
    item: &AttentionBackwardWorkItem,
) -> usize {
    let bounced = hypercube.query_gradient.scratch_bytes(
        &item.summed_query_gradient(item.element),
        hypercube.cube.plane().scratch(),
    );
    let met = match hypercube.meeting() {
        QueryGradientMeeting::SharedMemory => hypercube.seq_q() * item.head_dim * item.sum.size(),
        QueryGradientMeeting::Apart => 0,
    };
    hypercube.plane_count() * bounced + met
}

/// [`HypercubeKeyGradientMicrokernel::meeting`] of a cube of `planes` planes keeping their score
/// as `holder` says.
fn meeting(planes: usize, holder: ScoreHolder) -> QueryGradientMeeting {
    match (planes, holder) {
        (0 | 1, _) | (_, ScoreHolder::Fragments) => QueryGradientMeeting::Apart,
        (_, ScoreHolder::Window) => QueryGradientMeeting::SharedMemory,
    }
}
