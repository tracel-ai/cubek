use super::CubeRmsNormMicrokernelSettings;
use super::microkernel::cube_rms_norm_microkernel;
use crate::rms_norm::plane::PlaneRmsNormMicrokernel;
use crate::rms_norm::{RmsNormOperand, RmsNormWorkItem};
use crate::row_store::CubeStage;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A row owned by one cube: its planes each hold a run of the row as the plane microkernel does,
/// and the planes' sums meet in shared memory, one slot a plane, which every unit then reads.
///
/// What a row too long for one plane, or too few rows to fill the device a plane at a time, wants:
/// a decode step's single row of the model's width. It runs where its plane microkernel does.
///
/// # Assumptions
///
/// - Its cube holds [`planes`](Self::planes) planes along `y`, each [`lanes`](Self::lanes) wide.
///
/// # Guarantees
///
/// - Its planes split the row into equal runs of whole lines at its work item's width, under a
///   packed store whole blocks, and it runs at every narrower width that divides a run, as its
///   plane microkernel does. A row of no elements is planned as one line on one plane.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRmsNormMicrokernel {
    #[cube(comptime)]
    plane: PlaneRmsNormMicrokernel,
    #[cube(comptime)]
    planes: usize,
}

impl CubeRmsNormMicrokernel {
    /// Planes splitting the row.
    ///
    /// # Guarantees
    ///
    /// - At least one, dividing the row's lines at its work item's width.
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// Units of each plane: its plane microkernel's
    /// ([`PlaneRmsNormMicrokernel::lanes`]).
    pub fn lanes(&self) -> usize {
        self.plane.lanes()
    }

    /// Elements of the row each plane holds: its plane microkernel's
    /// ([`PlaneRmsNormMicrokernel::run`]).
    pub fn run(&self) -> usize {
        self.plane.run()
    }

    /// Bytes of shared memory the planes' sums meet in: one `f32` a plane.
    ///
    /// # Guarantees
    ///
    /// - What the kernel allocates, an encoded stage aside.
    pub fn shared_memory(&self) -> usize {
        self.planes * size_of::<f32>()
    }
}

#[cube]
impl CubeRmsNormMicrokernel {
    /// `out = input / sqrt(mean(input²) + epsilon) · weight` over the cube's row: `input` and
    /// `weight` windowed to it, `out` the cube's window of the output, which its planes write
    /// their runs through, straight or staged and encoded as `stage` says, its elements `E`.
    /// `cube` is the cube's Region, which it walks plane by plane.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of `input` and `weight`, the
    /// first lane of each plane writes the plane's slot of shared memory, and every unit reads
    /// every slot. Its barriers span the cube: two a row, and two more under an encoded stage.
    ///
    /// # Assumptions
    ///
    /// - `weight` and `out` bind at `input`'s width, and it divides a plane's run.
    /// - Every unit of the cube calls it once, in uniform control flow.
    pub fn rms_norm<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        weight: &Tile,
        out: &Tile,
        epsilon: f32,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_rms_norm_microkernel::<E, N>(
            cube,
            input,
            weight,
            out,
            epsilon,
            self.plane,
            self.planes,
            stage,
        )
    }
}

/// Its planes and what each runs.
impl core::fmt::Display for CubeRmsNormMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={} {}", self.planes, self.plane)
    }
}

impl Microkernel for CubeRmsNormMicrokernel {
    type WorkItem = RmsNormWorkItem;
    type Settings = CubeRmsNormMicrokernelSettings;
    type Operand = RmsNormOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the cube's planes sum across a plane, and the device commits to no plane width";

    /// Planes a row, its one knob ([`TARGETS`](CubeRmsNormMicrokernelSettings::TARGETS)).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    /// The most planes up to the target that divide the row's lines at the item's width, leave
    /// every lane at least one, and fit a cube, each running the plane microkernel over its run,
    /// where the device runs that. Under a packed store each run is whole blocks; the cube encodes
    /// its whole row at once, so a run need not be whole words of scales.
    fn candidates(
        hw: &Hardware,
        item: &RmsNormWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let (width, lines) = (item.lane_count, item.lines());
        let max_units = hw.properties.hardware.max_units_per_cube as usize;
        let lanes = hw.plane_dim().ok().map(|lanes| lanes as usize);
        lanes
            .and_then(|lanes| {
                let ceiling = settings
                    .planes
                    .get()
                    .min((lines / lanes).max(1))
                    .min((max_units / lanes).max(1));
                // A plane's run of a packed store's stage is whole blocks, which the stage states
                // the row in.
                let planes = (1..=ceiling).rev().find(|&planes| {
                    lines.is_multiple_of(planes)
                        && (lines / planes * width).is_multiple_of(item.store.owner_run_step())
                })?;
                let plane = PlaneRmsNormMicrokernel::over_run(lanes, lines / planes * width);
                Some(Self { plane, planes })
            })
            .into_iter()
    }

    /// Its plane microkernel's, over a plane's run.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RmsNormOperand>) {
        self.plane.vectorize(&(), vectorization);
    }

    /// Its plane microkernel's work, which every plane holds.
    fn estimate(
        &self,
        item: &RmsNormWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, &(), planes, estimate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use core::num::NonZeroUsize;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A device that commits to no plane width runs no cube of planes, and says why.
    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_cube_of_planes() {
        let item = RmsNormWorkItem {
            element: F32,
            dim: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRmsNormMicrokernelSettings::DEFAULT;
        assert_eq!(
            CubeRmsNormMicrokernel::best(&devices::wgpu_no_subgroups(), &item, &settings),
            Err(Decline::Unserved {
                why: CubeRmsNormMicrokernel::DECLINE
            })
        );
    }

    /// The planes are the most up to the target that divide the row's lines: four do not divide
    /// 250 lines, two do.
    #[test]
    fn a_cube_takes_the_most_planes_dividing_its_row() {
        let item = RmsNormWorkItem {
            element: F32,
            dim: 1000,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRmsNormMicrokernelSettings::DEFAULT;
        let cube = CubeRmsNormMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.planes(), cube.run()), (2, 500));
    }

    /// No plane is left without a line a lane: 64 lines over 32-lane planes take two planes, not
    /// the sixteen the target asks.
    #[test]
    fn a_cube_leaves_every_lane_a_line() {
        let item = RmsNormWorkItem {
            element: F32,
            dim: 64,
            store: RowStore::Plain,
            lane_count: 1,
        };
        let settings = CubeRmsNormMicrokernelSettings::TARGETS[3];
        let cube = CubeRmsNormMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.planes(), cube.run()), (2, 32));
    }

    /// Under a packed store a plane's run is whole blocks: four planes would split 192 elements
    /// into runs of 48, so three take runs of 64, two blocks of 32.
    #[test]
    fn a_packed_cube_splits_its_row_in_whole_blocks() {
        let item = RmsNormWorkItem {
            element: F32,
            dim: 192,
            store: RowStore::Packed {
                block: NonZeroUsize::new(32).unwrap(),
                scales_per_word: NonZeroUsize::new(1).unwrap(),
            },
            lane_count: 1,
        };
        let settings = CubeRmsNormMicrokernelSettings::DEFAULT;
        let cube = CubeRmsNormMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.planes(), cube.run()), (3, 64));
    }
}
