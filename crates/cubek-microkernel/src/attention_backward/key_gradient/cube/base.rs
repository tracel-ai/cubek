use crate::attention::plane::ScoreHolder;
use crate::attention::{G, Q, S};
use crate::attention_backward::key_gradient::plane::{
    PlaneKeyGradientMicrokernel, PlaneKeyGradientMicrokernelSettings,
};
use crate::attention_backward::key_gradient::share::QueryGradientShare;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// A box of keys of one key head a cube owns: its planes each take a box of them with the plane
/// microkernel's step, the cube staging its keys and values once and, for each head of the group,
/// each stage of queries and output gradient once for all its planes.
///
/// The cube owns the staging, its ring met on `sync_cube`; each plane holds its windows and its
/// sums, met on `sync_plane`, and writes its own keys' and values' gradients.
///
/// # Guarantees
///
/// - [`key_gradient`](Self::key_gradient) writes both gradients whole, never adding into what
///   the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeKeyGradientMicrokernel {
    /// Each plane's microkernel.
    #[cube(comptime)]
    plane: PlaneKeyGradientMicrokernel,
    /// Planes along the keys, which read the queries it stages.
    #[cube(comptime)]
    planes_along_keys: NonZeroUsize,
}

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
}

impl core::fmt::Display for CubeKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes_kv={}", self.plane, self.planes_along_keys)
    }
}

#[cube]
impl CubeKeyGradientMicrokernel {
    /// One cube's keys of one key head: each plane's keys' and values' gradients, over every head
    /// of the group, each head walking its steps of queries from `first_step` on, each plane
    /// taking every stage with the plane microkernel's step. Run by every unit of one cube
    /// together; it reads every input tile, writes both gradients, and meets the cube on cube
    /// barriers.
    ///
    /// The cube stages its keys and values once, and each head's queries and output gradient a
    /// stage at a time for all its planes, as many stages in flight as `pipelining` says.
    ///
    /// # Assumptions
    ///
    /// - `cube` is the cube's region of a partitioning holding [`tiling`](Self::tiling) below its
    ///   cubes, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a query past the edge
    ///   reads zero and is masked there.
    /// - `first_step` is the first step of queries that sees any of the cube's keys.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float, ES: Float>(
        &self,
        cube: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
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
        microkernel::cube_key_gradient::<EA, ES>(
            cube,
            key_gradient,
            value_gradient,
            &ComptimeOption::new_None(),
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            first_step,
            scale,
            comptime!(CubeKeyGradientMicrokernel {
                plane: self.plane,
                planes_along_keys: self.planes_along_keys,
            }),
            pipelining,
        )
    }
}

#[cube]
impl CubeKeyGradientMicrokernel {
    /// [`key_gradient`](Self::key_gradient), each plane then adding its part of each stage's
    /// query gradient into `share`, the planes meeting in shared memory so the cube adds into its
    /// sum once a stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn key_gradient_sharing<EA: Float, ES: Float>(
        &self,
        cube: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        share: QueryGradientShare,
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
        microkernel::cube_key_gradient::<EA, ES>(
            cube,
            key_gradient,
            value_gradient,
            &ComptimeOption::new_Some(share),
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            first_step,
            scale,
            comptime!(CubeKeyGradientMicrokernel {
                plane: self.plane,
                planes_along_keys: self.planes_along_keys,
            }),
            pipelining,
        )
    }
}

impl CubeKeyGradientMicrokernel {
    /// The levels inside one cube's keys, which a routine states the rest of the partitioning
    /// around: its planes along the keys, each on the plane microkernel's stage
    /// ([`PlaneKeyGradientMicrokernel::step_tiling`]), walked through all of `Q`, and that walk
    /// through every head of the group.
    pub fn tiling(&self) -> Levels {
        self.plane
            .step_tiling()
            .planes(&self.planes())
            .walk_every(&[Q])
            .walk_every(&[G])
    }

    /// Keys a cube's box holds.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv() * self.planes_along_keys.get()
    }

    /// Queries one stage holds.
    pub fn seq_q(&self) -> usize {
        self.plane.seq_q()
    }

    /// Planes a cube holds.
    pub fn plane_count(&self) -> usize {
        self.planes_along_keys.get()
    }

    /// Where its planes keep a step's score.
    pub fn holder(&self) -> ScoreHolder {
        self.plane.holder()
    }

    /// Bytes of shared memory one cube holds beside its stages: its keys and values, staged once,
    /// and every plane's own while it walks.
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.seq_kv() * item.staged_row_bytes() + self.walk_bytes(item)
    }

    /// Bytes of shared memory every plane of a cube holds while it walks.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.plane_count() * self.plane.walk_bytes(item)
    }
}

impl CubeKeyGradientMicrokernel {
    /// Each plane's microkernel.
    pub(crate) fn plane(&self) -> PlaneKeyGradientMicrokernel {
        self.plane
    }

    /// The score's grid below the cube's planes.
    pub(crate) fn score_levels(&self) -> Vec<Level> {
        self.plane.score_levels(&self.planes())
    }

    /// The grid of the gradient against the probabilities below the cube's planes.
    pub(crate) fn score_gradient_levels(&self) -> Vec<Level> {
        self.plane.score_gradient_levels(&self.planes())
    }
}

impl CubeKeyGradientMicrokernel {
    /// Its planes along the keys.
    fn planes(&self) -> [(Dimension, usize); 1] {
        [(S, self.planes_along_keys.get())]
    }
}

/// Its planes' microkernel and its own settings.
impl core::fmt::Display for CubeKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes_kv={}", self.plane, self.planes_along_keys)
    }
}

impl Microkernel for CubeKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = CubeKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = PlaneKeyGradientMicrokernel::DECLINE;

    /// The default, then one plane and four planes a cube, then each plane setting beyond the
    /// default.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let lead = Self::Settings::DEFAULT;
        let cubes = [1, 4].map(|planes| Self::Settings {
            planes_along_keys: NonZeroUsize::new(planes).unwrap(),
            ..lead
        });
        // A fragment of keys a plane, held, on two, four and eight planes: a cube's box as wide as
        // two fragments a plane's, each plane's gradients half as many registers; and stages of
        // eight query fragments, which four planes still share in whole rows of the instruction.
        let narrow =
            [(2, 4), (2, 8), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8)].map(|(queries, planes)| {
                Self::Settings {
                    plane: PlaneKeyGradientMicrokernelSettings::fragments(1, queries)
                        .score_in_fragments(),
                    planes_along_keys: NonZeroUsize::new(planes).unwrap(),
                }
            });
        let planes = PlaneKeyGradientMicrokernel::settings(hw)
            .into_iter()
            .skip(1)
            .map(|plane| Self::Settings { plane, ..lead });
        core::iter::once(lead)
            .chain(cubes)
            .chain(planes)
            .chain(narrow)
            .collect()
    }

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        PlaneKeyGradientMicrokernel::admits(item)
    }

    /// The plane microkernel's candidates, a plane each along the cube's keys.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let planes_along_keys = settings.planes_along_keys;
        PlaneKeyGradientMicrokernel::candidates(hw, item, &settings.plane).map(move |plane| Self {
            plane,
            planes_along_keys,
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
