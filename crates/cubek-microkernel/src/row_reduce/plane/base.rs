use super::PlaneRowReduceMicrokernelSettings;
use super::microkernel::{
    plane_row_reduce_microkernel, plane_row_reduce_partial, plane_row_reduce_write,
};
use crate::row_reduce::held_row::HeldRow;
use crate::row_reduce::{RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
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
/// - The plane it runs on is [`lanes`](Self::lanes) wide.
///
/// # Guarantees
///
/// - Runs at every width dividing [`run_element_count`](Self::run_element_count), walking a lane's
///   share past [`RunShare::MAX_UNROLLED_LINES`] lines in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRowReduceMicrokernel {
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    run: usize,
    #[cube(comptime)]
    program: RowReduceProgram,
}

impl PlaneRowReduceMicrokernel {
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
    /// - Whole lines at its work item's width.
    pub fn run_element_count(&self) -> usize {
        self.run
    }

    /// Compile-time `Map -> Reduce -> Map` program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.program
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Evaluates `self.program` over the plane's run of `input` (and optional `aux`), writing
    /// results into `out` with runtime scalar `scalar0` and row extent `dim`.
    ///
    /// # Assumptions
    ///
    /// - Active operands (`aux` when `Some`, and `out`) bind at `input`'s vector width, which
    ///   divides [`run_element_count`](Self::run_element_count).
    /// - `aux` is `ComptimeOption::Some` if and only if `self.program.has_aux_input`.
    /// - Every lane of the plane calls this once in uniform control flow.
    pub fn run<E: Float>(
        &self,
        input: &Tile,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        scalar0: f32,
        dim: usize,
    ) {
        let size!(N) = input.vector_size();
        plane_row_reduce_microkernel::<E, N>(
            input,
            aux,
            out,
            scalar0,
            dim,
            comptime!(RunShare {
                elements: self.run,
                units: self.lanes,
            }),
            self.program,
        );
    }
}

#[cube]
impl PlaneRowReduceMicrokernel {
    /// Allocates registers for this lane's share of the run at vector width `N`.
    pub(crate) fn hold<E: Float, N: Size>(&self) -> HeldRow<E, N> {
        HeldRow::<E, N>::new(comptime!(RunShare {
            elements: self.run,
            units: self.lanes,
        }))
    }

    /// Loads each lane's lines of `input` into `row`, evaluates `program.prologue`, and reduces
    /// across the plane under `program.monoid`.
    pub(crate) fn reduce_run<E: Float, N: Size>(
        &self,
        row: &mut HeldRow<E, N>,
        input: &Tile,
    ) -> f32 {
        plane_row_reduce_partial::<E, N>(row, input, self.program)
    }

    /// Evaluates `program.scalar_post` on `(reduced, scalar0, dim)` and writes each lane's lines
    /// of `row` through `program.epilogue` into `out`.
    pub(crate) fn write<E: Float, N: Size>(
        &self,
        row: &HeldRow<E, N>,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        reduced: f32,
        scalar0: f32,
        dim: usize,
    ) {
        plane_row_reduce_write::<E, N>(row, aux, out, reduced, scalar0, dim, self.program);
    }
}

impl PlaneRowReduceMicrokernel {
    /// Constructs a plane row-reduce microkernel of `lanes` lanes over `run` elements running
    /// `program`.
    pub(crate) fn over_run(lanes: usize, run: usize, program: RowReduceProgram) -> Self {
        Self {
            lanes,
            run,
            program,
        }
    }

    fn share(&self) -> RunShare {
        RunShare {
            elements: self.run,
            units: self.lanes,
        }
    }
}

impl core::fmt::Display for PlaneRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "lanes={} run={}", self.lanes, self.run)
    }
}

impl Microkernel for PlaneRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = PlaneRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the plane microkernel reduces across a plane, and the device commits to no plane width";

    fn refusal(hw: &Hardware, _item: &RowReduceWorkItem, settings: &Self::Settings) -> Decline {
        Self::plane_refusal(hw, settings)
    }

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
        for requirement in RowReduceOperand::along_run(self.run, self.program.has_aux_input) {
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
    hw.plane_dim().ok().map(|lanes| {
        PlaneRowReduceMicrokernel::over_run(lanes as usize, item.dim_count, item.program)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
        MapStepOp,
    };
    use crate::row_store::RowStore;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Monoid;
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn max_center_program() -> RowReduceProgram {
        let mut id_steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        id_steps[0] = MapStep {
            op: MapStepOp::Identity,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        let identity = MapProgram {
            input_count: 1,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: 1,
            steps: id_steps,
            output_step: 0,
        };
        let mut epi_steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        epi_steps[0] = MapStep {
            op: MapStepOp::Sub,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Input(1),
        };
        RowReduceProgram {
            monoid: Monoid::Max,
            prologue: identity,
            scalar_post: MapProgram {
                input_count: 3,
                ..identity
            },
            epilogue: MapProgram {
                input_count: 2,
                inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                step_count: 1,
                steps: epi_steps,
                output_step: 0,
            },
            has_aux_input: false,
            has_scalar_input: false,
        }
    }

    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_plane() {
        let item = RowReduceWorkItem {
            program: max_center_program(),
            element: F32,
            dim_count: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(
                PlaneRowReduceMicrokernel::best(&hw, &item, &PlaneRowReduceMicrokernelSettings),
                Err(Decline::DeviceLacks {
                    why: PlaneRowReduceMicrokernel::DECLINE
                })
            );
        }
    }

    #[test]
    fn a_plane_holds_a_row_past_its_unrolled_walk() {
        let hw = devices::m2_pro();
        let item = RowReduceWorkItem {
            program: max_center_program(),
            element: F32,
            dim_count: 262_144,
            store: RowStore::Plain,
            lane_count: 1,
        };
        let plane = PlaneRowReduceMicrokernel::best(&hw, &item, &PlaneRowReduceMicrokernelSettings)
            .unwrap();
        assert_eq!(plane.lanes(), hw.plane_dim().unwrap() as usize);
        assert_eq!(plane.run_element_count(), 262_144);
        assert!(plane.share().per_unit_at_width(1) > RunShare::MAX_UNROLLED_LINES);
    }
}
