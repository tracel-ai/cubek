use super::PlaneRowReduceMicrokernelSettings;
use super::microkernel::{
    plane_row_reduce_microkernel, plane_row_reduce_partial, plane_row_reduce_write,
};
use crate::row_reduce::held_row::HeldRow;
use crate::row_reduce::{RowAmax, RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A run of a row owned by one plane: each lane holds its lines in registers, maps them through
/// `program.prologue`, reduces partials across the plane in one instruction under
/// `program.monoid`, and writes `program.epilogue` out of registers.
///
/// Runs only where the device commits to a plane width: its lanes reduce across the plane, so a
/// plane launched wider than the device executes would reduce only part of the run.
///
/// # Assumptions
///
/// - The plane it runs on is [`lane_count`](Self::lane_count) wide.
///
/// # Guarantees
///
/// - Runs at every width dividing [`run_element_count`](Self::run_element_count), walking a lane's
///   share past [`RunShare::MAX_UNROLLED_LINES`] lines in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRowReduceMicrokernel {
    #[cube(comptime)]
    lane_count: usize,
    #[cube(comptime)]
    run_element_count: usize,
    #[cube(comptime)]
    program: RowReduceProgram,
}

impl PlaneRowReduceMicrokernel {
    /// Units of the plane, as wide as the device commits to.
    ///
    /// # Guarantees
    ///
    /// - The device's committed plane width on the hardware it was chosen for.
    pub fn lane_count(&self) -> usize {
        self.lane_count
    }

    /// Elements of the row the plane holds: the whole row, or a cube's plane's run of it.
    ///
    /// # Guarantees
    ///
    /// - Whole lines at its work item's width.
    pub fn run_element_count(&self) -> usize {
        self.run_element_count
    }

    /// Compile-time `Map -> Reduce -> Map` program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.program
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Evaluates [`program`](Self::program) over the plane's run of `input` (and optional `addend`
    /// and `aux`), writing results into `out`, and the held row into `sum` when given, with
    /// optional runtime scalar `scalar0` and row extent `dim_count`, recording what it writes
    /// into `amax`.
    /// Call [`raise_amax`](Self::raise_amax) once after the row loop, or the word stays as it was.
    ///
    /// # Assumptions
    ///
    /// - Active operands (`addend`, `aux` and `sum` when `Some`, and `out`) bind at `input`'s
    ///   vector width, which divides [`run_element_count`](Self::run_element_count).
    /// - `addend` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s `load` is.
    /// - `sum` is a window of `input`'s run that aliases no other operand.
    /// - `aux` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_aux_input` is true.
    /// - `scalar0` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_scalar_input` is true.
    /// - `amax` is new under [`program`](Self::program)'s `writes_amax`.
    /// - Every lane of the plane calls this once in uniform control flow.
    #[allow(clippy::too_many_arguments, reason = "each operand is its own tile")]
    pub fn row_reduce<E: Float>(
        &self,
        input: &Tile,
        addend: &ComptimeOption<Tile>,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        sum: &ComptimeOption<Tile>,
        amax: &mut RowAmax,
        scalar0: ComptimeOption<f32>,
        dim_count: usize,
    ) {
        let size!(N) = input.vector_size();
        plane_row_reduce_microkernel::<E, N>(
            input,
            addend,
            aux,
            out,
            sum,
            amax,
            scalar0,
            dim_count,
            comptime!(RunShare {
                elements: self.run_element_count,
                units: self.lane_count,
            }),
            self.program,
        );
    }

    /// Raises `word` by what `amax` recorded, once for the plane.
    ///
    /// # Assumptions
    ///
    /// - [`program`](Self::program)'s `writes_amax` is set, and `word` holds at least one word.
    /// - Every lane of the plane calls this in uniform control flow.
    pub fn raise_amax(&self, amax: &RowAmax, word: &[Atomic<u32>]) {
        amax.raise(word, true);
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Allocates registers for this lane's share of the run at vector width `N`.
    pub(crate) fn hold<E: Float, N: Size>(&self) -> HeldRow<E, N> {
        HeldRow::<E, N>::new(comptime!(RunShare {
            elements: self.run_element_count,
            units: self.lane_count,
        }))
    }

    /// Loads each lane's lines of `input` (and `addend`) into `row`, writes them to `sum` when
    /// given, evaluates `program.prologue`, and reduces across the plane under `program.monoid`.
    pub(crate) fn reduce_run<E: Float, N: Size>(
        &self,
        row: &mut HeldRow<E, N>,
        input: &Tile,
        addend: &ComptimeOption<Tile>,
        sum: &ComptimeOption<Tile>,
    ) -> f32 {
        plane_row_reduce_partial::<E, N>(row, input, addend, sum, self.program)
    }

    /// Evaluates `program.scalar_post` on `(reduced, scalar0, dim_count)` and writes each lane's
    /// lines of `row` through `program.epilogue` into `out`.
    pub(crate) fn write<E: Float, N: Size>(
        &self,
        row: &HeldRow<E, N>,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        amax: &mut RowAmax,
        reduced: f32,
        scalar0: ComptimeOption<f32>,
        dim_count: usize,
    ) {
        plane_row_reduce_write::<E, N>(
            row,
            aux,
            out,
            amax,
            reduced,
            scalar0,
            dim_count,
            self.program,
        );
    }
}

impl PlaneRowReduceMicrokernel {
    /// Constructs a plane row-reduce microkernel of `lane_count` lanes over `run_element_count`
    /// elements running `program`.
    pub(crate) fn over_run(
        lane_count: usize,
        run_element_count: usize,
        program: RowReduceProgram,
    ) -> Self {
        Self {
            lane_count,
            run_element_count,
            program,
        }
    }

    fn share(&self) -> RunShare {
        RunShare {
            elements: self.run_element_count,
            units: self.lane_count,
        }
    }
}

impl core::fmt::Display for PlaneRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "lanes={} run={}",
            self.lane_count, self.run_element_count
        )
    }
}

impl Microkernel for PlaneRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = PlaneRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the plane microkernel reduces across a plane, and the device commits to no plane width";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneRowReduceMicrokernelSettings]
    }

    fn candidates(
        hw: &Hardware,
        item: &RowReduceWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        pick_candidate(hw, item).into_iter()
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RowReduceOperand>) {
        for requirement in
            RowReduceOperand::along_run(self.run_element_count, self.program.has_aux_input)
        {
            vectorization.require(requirement);
        }
    }

    fn estimate(
        &self,
        item: &RowReduceWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(item.held_work(self.share()));
    }
}

fn pick_candidate(hw: &Hardware, item: &RowReduceWorkItem) -> Option<PlaneRowReduceMicrokernel> {
    hw.plane_dim().ok().map(|lane_count| {
        PlaneRowReduceMicrokernel::over_run(lane_count as usize, item.dim_count, item.program)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_plane() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            dim_count: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(
                PlaneRowReduceMicrokernel::best(&hw, &item, &PlaneRowReduceMicrokernelSettings),
                Err(Decline::Unserved {
                    why: PlaneRowReduceMicrokernel::DECLINE
                })
            );
        }
    }

    #[test]
    fn a_plane_holds_a_row_past_its_unrolled_walk() {
        let hw = devices::m2_pro();
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            dim_count: 262_144,
            store: RowStore::Plain,
            lane_count: 1,
        };
        let plane = PlaneRowReduceMicrokernel::best(&hw, &item, &PlaneRowReduceMicrokernelSettings)
            .unwrap();
        assert_eq!(plane.lane_count(), hw.plane_dim().unwrap() as usize);
        assert_eq!(plane.run_element_count(), 262_144);
        assert!(plane.share().per_unit_at_width(1) > RunShare::MAX_UNROLLED_LINES);
    }
}
