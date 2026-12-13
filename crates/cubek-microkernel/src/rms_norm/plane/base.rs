use super::PlaneRmsNormMicrokernelSettings;
use super::microkernel::{plane_rms_norm_microkernel, plane_rms_norm_sum, plane_rms_norm_write};
use crate::rms_norm::held_row::HeldRow;
use crate::rms_norm::{RmsNormOperand, RmsNormWorkItem};
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A run of a row owned by one plane: each lane holds its lines in registers, and their partials
/// sum across the plane in one instruction.
///
/// It runs where the device commits to a plane width: its lanes sum across the plane, so a
/// plane launched wider than the device runs it would sum part of the run. A plane owns a whole
/// row at this scope; a cube's planes each own a run of one
/// ([`CubeRmsNormMicrokernel`](crate::rms_norm::cube::CubeRmsNormMicrokernel)).
///
/// Its lanes and its run are extents the kernel compiles, since each lane sizes its registers by
/// its share of the run. The row's dim, which the mean divides by, it takes at runtime.
///
/// # Assumptions
///
/// - The plane it runs on is `lanes` wide ([`lanes`](Self::lanes)).
///
/// # Guarantees
///
/// - It runs at every width that divides its run, a lane's share past 16 lines walked in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRmsNormMicrokernel {
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    run: usize,
}

impl PlaneRmsNormMicrokernel {
    /// Units of the plane, as wide as the device commits to.
    ///
    /// # Guarantees
    ///
    /// - The device's committed plane width on the hardware it was chosen for.
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Elements of the row the plane holds: the whole row, or a cube's plane's run of it.
    ///
    /// # Guarantees
    ///
    /// - Whole lines at its work item's width: the row's dim, or a cube's equal share of it. A
    ///   cube plans a row of no elements as one line, so there the run is one line past the row.
    pub fn run(&self) -> usize {
        self.run
    }
}

#[cube]
impl PlaneRmsNormMicrokernel {
    /// `out = input / sqrt(mean(input²) + epsilon) · weight` over the plane's run, `input` and
    /// `weight` windowed to it and `out` where the plane writes it, its elements `E`; the mean
    /// divides by `dim`.
    ///
    /// The Scope Instance is one plane: each lane reads its lines of `input` and `weight` and
    /// writes them into `out`, and the lanes meet only through one plane reduction, no barrier.
    ///
    /// # Assumptions
    ///
    /// - `weight` and `out` bind at `input`'s width, and it divides the run.
    /// - `dim` is the elements of the row `input` holds, its whole run.
    /// - Every lane of the plane calls it once, in uniform control flow.
    pub fn rms_norm<E: Float>(
        &self,
        input: &Tile,
        weight: &Tile,
        out: &mut OwnerLines,
        epsilon: f32,
        dim: usize,
    ) {
        let size!(N) = input.vector_size();
        plane_rms_norm_microkernel::<E, N>(
            input,
            weight,
            out,
            epsilon,
            dim,
            comptime!(RunShare {
                elements: self.run,
                units: self.lanes
            }),
        )
    }
}

#[cube]
impl PlaneRmsNormMicrokernel {
    /// Registers for this lane's share of the run, its lines `N` elements of `E` wide.
    pub(crate) fn hold<E: Float, N: Size>(&self) -> HeldRow<E, N> {
        HeldRow::<E, N>::new(comptime!(RunShare {
            elements: self.run,
            units: self.lanes
        }))
    }

    /// The plane's sum of the squares of its run of `input`, each lane's lines read into `row`.
    pub(crate) fn sum_squares<E: Float, N: Size>(
        &self,
        row: &mut HeldRow<E, N>,
        input: &Tile,
    ) -> f32 {
        plane_rms_norm_sum::<E, N>(row, input)
    }

    /// Each lane's lines of `row` written into `out`, scaled for the row of `dim` elements whose
    /// squares sum to `sum` and multiplied by `weight`.
    pub(crate) fn write<E: Float, N: Size>(
        &self,
        row: &HeldRow<E, N>,
        weight: &Tile,
        out: &mut OwnerLines,
        sum: f32,
        epsilon: f32,
        dim: usize,
    ) {
        plane_rms_norm_write::<E, N>(row, weight, out, sum, epsilon, dim)
    }
}

impl PlaneRmsNormMicrokernel {
    /// The plane microkernel of `lanes` lanes over `run` elements of a row.
    pub(crate) fn over_run(lanes: usize, run: usize) -> Self {
        Self { lanes, run }
    }

    /// How a lane's share of the run lies.
    fn share(&self) -> RunShare {
        RunShare {
            elements: self.run,
            units: self.lanes,
        }
    }
}

/// Its lanes and its run.
impl core::fmt::Display for PlaneRmsNormMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "lanes={} run={}", self.lanes, self.run)
    }
}

impl Microkernel for PlaneRmsNormMicrokernel {
    type WorkItem = RmsNormWorkItem;
    type Settings = PlaneRmsNormMicrokernelSettings;
    type Operand = RmsNormOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the plane microkernel sums across a plane, and the device commits to no plane width";

    /// Its one setting: it has no knob.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneRmsNormMicrokernelSettings]
    }

    /// The plane over the whole row, where the device commits to a plane width.
    fn candidates(
        hw: &Hardware,
        item: &RmsNormWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        hw.plane_dim()
            .ok()
            .map(|lanes| Self::over_run(lanes as usize, item.dim))
            .into_iter()
    }

    /// Every operand along the plane's run ([`RmsNormOperand::along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RmsNormOperand>) {
        for requirement in RmsNormOperand::along_run(self.run) {
            vectorization.require(requirement);
        }
    }

    /// Its lanes hold their share of the run in registers at the item's width. The reads are its
    /// routine's to count.
    fn estimate(
        &self,
        item: &RmsNormWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(item.held_work(self.share()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A device that commits to no plane width runs no plane microkernel, and says why.
    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_plane() {
        let item = RmsNormWorkItem {
            element: F32,
            dim: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(
                PlaneRmsNormMicrokernel::best(&hw, &item, &PlaneRmsNormMicrokernelSettings),
                Err(Decline::Unserved {
                    why: PlaneRmsNormMicrokernel::DECLINE
                })
            );
        }
    }

    /// A row a value a line, each lane's share far past what its walk unrolls, is the plane's,
    /// at the device's committed width, over the whole row.
    #[test]
    fn a_plane_holds_a_row_past_its_unrolled_walk() {
        let hw = devices::m2_pro();
        let item = RmsNormWorkItem {
            element: F32,
            dim: 262144,
            store: RowStore::Plain,
            lane_count: 1,
        };
        let plane =
            PlaneRmsNormMicrokernel::best(&hw, &item, &PlaneRmsNormMicrokernelSettings).unwrap();
        assert_eq!(plane.lanes(), hw.plane_dim().unwrap() as usize);
        assert_eq!(plane.run(), 262144);
        assert!(plane.share().per_unit_at_width(1) > RunShare::MAX_UNROLLED_LINES);
    }
}
