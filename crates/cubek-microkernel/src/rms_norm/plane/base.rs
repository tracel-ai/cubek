use super::PlaneRmsNormMicrokernelSettings;
use super::microkernel::plane_rms_norm_microkernel;
use crate::rms_norm::held_row::HeldRowShape;
use crate::rms_norm::{RmsNormOperand, RmsNormWorkItem};
use crate::row_store::OwnerLines;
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
/// Its lanes, its run and the row's dim are extents the kernel compiles: each lane sizes its
/// registers by its share of the run, and the autotune key holds the dim exactly.
///
/// # Assumptions
///
/// - The plane it runs on is `lanes` wide ([`lanes`](Self::lanes)).
///
/// # Guarantees
///
/// - It holds a lane's share within 16 lines at its work item's width, and runs at every narrower
///   width that divides its run, a longer share walked in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRmsNormMicrokernel {
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    run: usize,
    #[cube(comptime)]
    dim: usize,
}

impl PlaneRmsNormMicrokernel {
    /// Units of the plane, as wide as the device commits to.
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Elements of the row the plane holds: the whole row, or a cube's plane's run of it.
    pub fn run(&self) -> usize {
        self.run
    }

    /// The dim of the row the run is part of, which its scale divides by.
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// The plane microkernel of `lanes` lanes over `run` elements of `item`'s row, where its lanes
    /// hold the run within their registers at the item's width.
    pub(crate) fn over_run(lanes: usize, run: usize, item: &RmsNormWorkItem) -> Option<Self> {
        let held = HeldRowShape {
            elements: run,
            units: lanes,
        };
        (held.per_unit_at_width(item.width) <= HeldRowShape::MAX_LINES_PER_UNIT).then_some(Self {
            lanes,
            run,
            dim: item.dim,
        })
    }
}

impl PlaneRmsNormMicrokernel {
    /// How a lane's share of the run lies.
    fn held_row(&self) -> HeldRowShape {
        HeldRowShape {
            elements: self.run,
            units: self.lanes,
        }
    }
}

#[cube]
impl PlaneRmsNormMicrokernel {
    /// `out = input / sqrt(mean(input²) + epsilon) · weight` over the plane's run, `input` and
    /// `weight` windowed to it and `out` where the plane writes it, its lines `N` elements of `E`
    /// wide.
    ///
    /// The Scope Instance is one plane: each lane reads its lines of `input` and `weight` and
    /// writes them into `out`, and the lanes meet only through one plane reduction, no barrier.
    pub fn rms_norm<E: Float, N: Size>(
        &self,
        input: &Tile,
        weight: &Tile,
        out: &mut OwnerLines,
        epsilon: f32,
    ) {
        plane_rms_norm_microkernel::<E, N>(
            input,
            weight,
            out,
            epsilon,
            comptime!(HeldRowShape {
                elements: self.run,
                units: self.lanes
            }),
            self.dim,
        )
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

    const DECLINE: &'static str = "the plane microkernel needs a plane width the device commits \
         to, and a row its lanes hold within 16 lines each, the bound their unrolled walk is held to";

    /// Its one setting: it has no knob.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneRmsNormMicrokernelSettings]
    }

    /// The plane over the whole row, where the device commits to a width and the row fits its
    /// lanes' registers.
    fn candidates(
        hw: &Hardware,
        item: &RmsNormWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        hw.plane_dim()
            .ok()
            .and_then(|lanes| Self::over_run(lanes as usize, item.dim, item))
            .into_iter()
    }

    /// Every operand along the plane's run ([`RmsNormOperand::require_along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RmsNormOperand>) {
        RmsNormOperand::require_along_run(self.run, vectorization);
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
        estimate.work = Some(self.held_row().work_at_width(item.width, item.element));
    }
}
