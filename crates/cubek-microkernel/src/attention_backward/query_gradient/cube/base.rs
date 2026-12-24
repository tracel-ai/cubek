use crate::attention::{G, Q, S, StepRange};
use crate::attention_backward::query_gradient::cube::CubeQueryGradientMicrokernelSettings;
use crate::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;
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
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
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

#[cube]
impl CubeQueryGradientMicrokernel {
    /// One cube's queries of some heads, over `steps` of the cube's walk through `S`, each plane
    /// taking every stage with the plane microkernel's step. Run by every unit of one cube
    /// together, which reads every input tile.
    ///
    /// The cube stages its box of the query and of the output's gradient once, and the keys and
    /// values a stage at a time for all its planes, as many stages in flight as `pipelining` says.
    ///
    /// # Assumptions
    ///
    /// - `cube` is the cube's region of a partitioning holding [`tiling`](Self::tiling) below its
    ///   cubes, `steps.first_step + steps.step_count <= cube.walk().total()`, and every tile is
    ///   windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a key past the edge reads
    ///   zero and is masked there.
    ///
    /// # Guarantees
    ///
    /// - `delta` holds each of its queries' dot products of the output with its gradient, and
    ///   `query_gradient` their gradient, as the plane microkernel computes them for each plane's
    ///   queries.
    /// - Every unit of the cube reaches each cube barrier: the cube walks one count of steps.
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
        steps: StepRange,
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
        tiling(self)
    }

    /// Queries of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        seq_q(self)
    }

    /// Keys one stage holds.
    pub fn seq_kv(&self) -> usize {
        self.plane.seq_kv()
    }

    /// Planes a cube holds.
    pub fn plane_count(&self) -> usize {
        plane_count(self)
    }

    /// Bytes of shared memory one cube holds beside its stages: its box of the query and the
    /// output's gradient, staged once, and every plane's own while it walks; every plane's
    /// [`window_bytes`](PlaneQueryGradientMicrokernel::window_bytes).
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.planes_hold(self.plane.window_bytes(item))
    }

    /// Bytes of shared memory every plane of a cube holds while it walks.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.planes_hold(self.plane.walk_bytes(item))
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

    /// `amount` of one plane's, every plane of the cube holding as much.
    fn planes_hold(&self, amount: usize) -> usize {
        self.plane_count() * amount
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

    fn refusal(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> Decline {
        let offered = hw.offers_instruction_for(item.element, item.element, item.sum);
        Self::matrix_refusal(hw, settings, offered)
    }

    /// The list its Settings keep.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed()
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

/// [`CubeQueryGradientMicrokernel::tiling`]: its planes over the heads and the queries on the
/// plane's stage, walked through all of `S`.
fn tiling(cube: &CubeQueryGradientMicrokernel) -> Levels {
    cube.plane
        .step_tiling()
        .planes(&cube.planes())
        .walk_every(&[S])
}

/// [`CubeQueryGradientMicrokernel::seq_q`]: every plane's along one head's queries.
fn seq_q(cube: &CubeQueryGradientMicrokernel) -> usize {
    cube.plane.seq_q() * cube.planes_along_queries.get()
}

/// [`CubeQueryGradientMicrokernel::plane_count`]: its planes along each head's queries, for each
/// of its heads.
fn plane_count(cube: &CubeQueryGradientMicrokernel) -> usize {
    cube.heads.get() * cube.planes_along_queries.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward::ATTENTION_BACKWARD_NO_DIMS;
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
        devices::offering_cmma(devices::bare_h100(), [shape])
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

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = CubeQueryGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item(1)
            };
            let best = CubeQueryGradientMicrokernel::best(&nvidia(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }
}
