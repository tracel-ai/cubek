use crate::attention::plane::ScoreHolder;
use crate::attention::{G, Q, S, StepRange};
use crate::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernelSettings;
use crate::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernel;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Region, Scratch, Tile};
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
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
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

#[cube]
impl CubeKeyGradientMicrokernel {
    /// One cube's keys of one key head, over every head of the group, each head walking `steps` of
    /// its queries, each plane taking every stage with the plane microkernel's step. Run by every
    /// unit of one cube together, which reads every input tile.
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
    /// - `cube.walk().total() > 0` and
    ///   `steps.first_step + steps.step_count <= cube.walk().region(0).walk().total()`.
    ///
    /// # Guarantees
    ///
    /// - `key_gradient` and `value_gradient` hold its keys' gradients, as the plane microkernel
    ///   computes them for each plane's keys.
    /// - Every unit of the cube reaches each cube barrier: the cube walks one count of steps.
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
        steps: StepRange,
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
            steps,
            scale,
            comptime!(CubeKeyGradientMicrokernel {
                plane: self.plane,
                planes_along_keys: self.planes_along_keys,
            }),
            None,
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
        tiling(self)
    }

    /// Keys a cube's box holds.
    pub fn seq_kv(&self) -> usize {
        self.planes_hold(self.plane.seq_kv())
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
    /// and every plane's own while it walks; every plane's
    /// [`window_bytes`](PlaneKeyGradientMicrokernel::window_bytes).
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.planes_hold(self.plane.window_bytes(item))
    }

    /// Bytes of shared memory every plane of a cube holds while it walks.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        self.planes_hold(self.plane.walk_bytes(item))
    }
}

#[cube]
impl CubeKeyGradientMicrokernel {
    /// [`key_gradient`](Self::key_gradient), each plane then adding its part of each stage's
    /// query gradient into `query_gradient` on `product`, bouncing it through `scratch` as it is
    /// scaled, the planes meeting in shared memory so the cube adds into its sum once a stage
    /// ([`QueryGradientSharer`](crate::attention_backward::key_gradient::share::QueryGradientSharer)).
    ///
    /// # Assumptions
    ///
    /// - `scratch` is resolved on `product`'s instruction: none where it drains without
    ///   bouncing its cells.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn key_gradient_sharing<EA: Float, ES: Float>(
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
        steps: StepRange,
        scale: EA,
        #[comptime] product: PlaneFragmentMatmulMicrokernel,
        #[comptime] scratch: Scratch,
        #[comptime] pipelining: Pipelining,
    ) {
        microkernel::cube_key_gradient::<EA, ES>(
            cube,
            key_gradient,
            value_gradient,
            &ComptimeOption::new_Some(query_gradient.clone()),
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            steps,
            scale,
            comptime!(CubeKeyGradientMicrokernel {
                plane: self.plane,
                planes_along_keys: self.planes_along_keys,
            }),
            comptime!(Some((product, scratch))),
            pipelining,
        )
    }
}

impl CubeKeyGradientMicrokernel {
    /// Each plane's microkernel.
    pub(crate) fn plane(&self) -> PlaneKeyGradientMicrokernel {
        self.plane
    }

    /// The cube over its plane's pick at `settings`, its sums' scratch kept even where it changes
    /// nothing on them ([`PlaneKeyGradientMicrokernel::picked`]): what a share beside the cube
    /// builds on. `None` where the plane runs no pick.
    pub(crate) fn picked(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: CubeKeyGradientMicrokernelSettings,
    ) -> Option<Self> {
        PlaneKeyGradientMicrokernel::picked(hw, item, settings.plane).map(|plane| Self {
            plane,
            planes_along_keys: settings.planes_along_keys,
        })
    }
}

impl CubeKeyGradientMicrokernel {
    /// The score's grid below the cube's planes.
    fn score_levels(&self) -> Vec<Level> {
        self.plane.score_levels(&self.planes())
    }

    /// The grid of the gradient against the probabilities below the cube's planes.
    fn score_gradient_levels(&self) -> Vec<Level> {
        self.plane.score_gradient_levels(&self.planes())
    }

    /// Its planes along the keys.
    fn planes(&self) -> [(Dimension, usize); 1] {
        [(S, self.planes_along_keys.get())]
    }

    /// `amount` of one plane's, every plane of the cube holding as much.
    fn planes_hold(&self, amount: usize) -> usize {
        self.plane_count() * amount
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

/// [`CubeKeyGradientMicrokernel::tiling`]: its planes along the keys on the plane's stage, walked
/// through all of `Q`, and that walk through every head of the group.
fn tiling(cube: &CubeKeyGradientMicrokernel) -> Levels {
    cube.plane
        .step_tiling()
        .planes(&cube.planes())
        .walk_every(&[Q])
        .walk_every(&[G])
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

    fn item() -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: F16,
            sum: F32,
            group: 1,
            head_dim: 64,
            val_dim: 64,
        }
    }

    /// A cube of two planes along its keys holds twice a plane's keys and twice its shared
    /// memory.
    #[test]
    fn a_cube_holds_its_planes_along_its_keys() {
        let settings = CubeKeyGradientMicrokernelSettings::DEFAULT;
        let cube = CubeKeyGradientMicrokernel::best(&nvidia(), &item(), &settings)
            .expect("NVIDIA runs the default cube");
        let plane = cube.plane();
        assert_eq!(cube.plane_count(), 2);
        assert_eq!(cube.seq_kv(), 2 * plane.seq_kv());
        assert_eq!(cube.window_bytes(&item()), 2 * plane.window_bytes(&item()));
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = CubeKeyGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item()
            };
            let best = CubeKeyGradientMicrokernel::best(&nvidia(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }
}
