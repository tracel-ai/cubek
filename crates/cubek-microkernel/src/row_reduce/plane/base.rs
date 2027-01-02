use super::PlaneRowReduceMicrokernelSettings;
use super::microkernel::{
    plane_row_reduce_microkernel, plane_row_reduce_partial, plane_row_reduce_transform,
    plane_row_reduce_write,
};
use crate::row_reduce::held_row::HeldRow;
use crate::row_reduce::{
    RowReduceAuxTiles, RowReduceOperand, RowReduceProgram, RowReduceSecondPass, RowReduceWorkItem,
};
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A run of a row owned by one plane: each lane holds its lines in registers, maps them through
/// `program.prologue`, reduces partials across the plane in one instruction under
/// `program.monoid`, optionally executes a second reduction pass over the held `f32` row, and
/// writes `program.epilogue` out of registers.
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

    /// Compile-time single- or two-pass row-reduction program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.program
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Evaluates [`program`](Self::program) over the plane's run of `input` (with optional
    /// `input1` and `aux` tiles in `EI`), writing `EO` results into `out` (and optional `side_out`
    /// in `EI` and global `amax`) with runtime `scalars` and row extent `dim_count`.
    ///
    /// # Assumptions
    ///
    /// - Active tile operands (`input1`, `aux` slots `0..program.aux_input_count`, `side_out` when
    ///   `Some`, and `out`) bind at `input`'s vector width, which divides
    ///   [`run_element_count`](Self::run_element_count).
    /// - `input1` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_second_input` is true.
    /// - `aux` slots `0..program.aux_input_count` are `ComptimeOption::Some`.
    /// - `side_out` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_side_output` is true.
    /// - `amax` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_amax_output` is true; when `Some`, it holds at least one `Atomic<u32>` word
    ///   initialized to the bit pattern of a finite non-negative `f32` with cleared sign bit
    ///   (`< F32_INF_BITS`), monotonically non-decreasing throughout the launch, and the device
    ///   supports global `Atomic<u32>` `load` and `fetch_max`.
    /// - `input`'s boundary mask reflects row in-bounds status at index `0`
    ///   (`input.flat::<EI, N>().is_in_bounds(0)` is `true` for in-bounds rows and `false` for
    ///   overhanging rows).
    /// - `scalars` holds at least [`program`](Self::program)'s `scalar_count` runtime `f32`
    ///   values.
    /// - Every lane of the plane calls this once in uniform control flow.
    ///
    /// # Guarantees
    ///
    /// - Writes every in-run element of the held prologue value verbatim to `side_out` when `Some`.
    /// - When `amax` is `Some`, atomically raises `amax[0]` to at least the largest finite
    ///   magnitude of the rounded output written on in-bounds rows, ignoring `±Inf`, `NaN`, and
    ///   overhanging rows.
    #[allow(clippy::too_many_arguments)]
    pub fn row_reduce<EI: Float, EO: Float>(
        &self,
        input: &Tile,
        input1: &ComptimeOption<Tile>,
        aux: &RowReduceAuxTiles,
        out: &mut OwnerLines,
        side_out: &ComptimeOption<Tile>,
        amax: ComptimeOption<&[Atomic<u32>]>,
        scalars: &Sequence<f32>,
        dim_count: usize,
    ) {
        let size!(N) = input.vector_size();
        let share = comptime!(RunShare {
            elements: self.run_element_count,
            units: self.lane_count,
        });
        if comptime!(self.program.has_second_pass()) {
            plane_row_reduce_microkernel::<EI, f32, EO, N>(
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                dim_count,
                share,
                self.program,
            );
        } else {
            plane_row_reduce_microkernel::<EI, EI, EO, N>(
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                dim_count,
                share,
                self.program,
            );
        }
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Allocates registers for this lane's share of the run at held element `EH` and vector width
    /// `N`.
    pub(crate) fn hold<EH: Float, N: Size>(&self) -> HeldRow<EH, N> {
        HeldRow::<EH, N>::new(comptime!(RunShare {
            elements: self.run_element_count,
            units: self.lane_count,
        }))
    }

    /// Loads each lane's lines of `input` (and optional `input1`) into `row`, evaluates
    /// `program.prologue`, writes optional `side_out`, and reduces across the plane under
    /// `program.monoid`.
    pub(crate) fn reduce_run<EI: Float, EH: Float, N: Size>(
        &self,
        row: &mut HeldRow<EH, N>,
        input: &Tile,
        input1: &ComptimeOption<Tile>,
        side_out: &ComptimeOption<Tile>,
        scalars: &Sequence<f32>,
    ) -> f32 {
        plane_row_reduce_partial::<EI, EH, N>(row, input, input1, side_out, scalars, self.program)
    }

    /// Transforms each lane's held lines through `second.mid_map` and reduces across the plane
    /// under `second.monoid`.
    pub(crate) fn transform_run<EH: Float, N: Size>(
        &self,
        row: &mut HeldRow<EH, N>,
        first_post_scalar: f32,
        scalars: &Sequence<f32>,
        #[comptime] second: RowReduceSecondPass,
    ) -> f32 {
        plane_row_reduce_transform::<EH, N>(row, first_post_scalar, scalars, second)
    }

    /// Writes each lane's lines of `row` through `program.epilogue` into `out` given the final
    /// `post_scalar`, returning this lane's largest finite output magnitude (`0.0` when
    /// `!program.has_amax_output`).
    pub(crate) fn write_post<EI: Float, EH: Float, EO: Float, N: Size>(
        &self,
        row: &HeldRow<EH, N>,
        aux: &RowReduceAuxTiles,
        out: &mut OwnerLines,
        post_scalar: f32,
        scalars: &Sequence<f32>,
    ) -> f32 {
        plane_row_reduce_write::<EI, EH, EO, N>(row, aux, out, post_scalar, scalars, self.program)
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

    const DECLINE: &'static str = "the plane microkernel requires valid program bounds and a committed plane width, and fused amax requires a plain output store and global u32 atomic load-store and max";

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
        for requirement in RowReduceOperand::along_run(self.run_element_count, self.program) {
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
    if !item.program.has_valid_bounds() || !item.supports_amax_on(hw) {
        return None;
    }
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
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_plane() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            out_element: F32,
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
            out_element: F32,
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

    #[test]
    fn a_plane_unrolls_5120_element_rows_at_width_eight() {
        let hw = devices::m2_pro();
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F16,
            out_element: F16,
            dim_count: 5120,
            store: RowStore::Plain,
            lane_count: 8,
        };
        let plane = PlaneRowReduceMicrokernel::best(&hw, &item, &PlaneRowReduceMicrokernelSettings)
            .unwrap();
        assert_eq!(plane.lane_count(), 32);
        assert_eq!(
            plane.share().per_unit_at_width(8),
            RunShare::MAX_UNROLLED_LINES
        );
        assert!(plane.share().unrolled_at_width(8));
    }

    #[test]
    fn a_plane_declines_amax_without_u32_minmax_atomics() {
        let mut no_atomics = devices::h100();
        devices::features(&mut no_atomics).types.atomic.clear();
        let item = RowReduceWorkItem {
            program: RowReduceProgram {
                has_amax_output: true,
                ..RowReduceProgram::max_center_fixture()
            },
            element: F32,
            out_element: F32,
            dim_count: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        assert_eq!(
            PlaneRowReduceMicrokernel::best(&no_atomics, &item, &PlaneRowReduceMicrokernelSettings),
            Err(Decline::Unserved {
                why: PlaneRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_plane_declines_amax_with_encoded_store() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram {
                has_amax_output: true,
                ..RowReduceProgram::max_center_fixture()
            },
            element: F32,
            out_element: F32,
            dim_count: 1024,
            store: RowStore::Scaled,
            lane_count: 4,
        };
        assert_eq!(
            PlaneRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &PlaneRowReduceMicrokernelSettings
            ),
            Err(Decline::Unserved {
                why: PlaneRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_plane_declines_program_with_invalid_bounds() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram {
                aux_input_count: 9,
                ..RowReduceProgram::max_center_fixture()
            },
            element: F32,
            out_element: F32,
            dim_count: 128,
            store: RowStore::Plain,
            lane_count: 4,
        };
        assert_eq!(
            PlaneRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &PlaneRowReduceMicrokernelSettings
            ),
            Err(Decline::Unserved {
                why: PlaneRowReduceMicrokernel::DECLINE
            })
        );
    }
}
