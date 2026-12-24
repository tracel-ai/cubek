use super::CubeRowReduceMicrokernelSettings;
use super::microkernel::cube_row_reduce_microkernel;
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_reduce::{RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use crate::row_store::CubeStage;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A row owned by one cube: its planes each hold a contiguous run of the row through
/// [`PlaneRowReduceMicrokernel`], and the planes' partials combine in shared memory under
/// `program.monoid` before writing out through [`CubeStore`](crate::row_store::CubeStore).
///
/// # Assumptions
///
/// - The launch cube arranges [`planes`](Self::planes) planes along `y`, each
///   [`lanes`](Self::lanes) wide.
///
/// # Guarantees
///
/// - Splits the row into equal runs of whole lines (whole blocks under a packed store) and runs
///   at every narrower width dividing a plane's run.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRowReduceMicrokernel {
    #[cube(comptime)]
    plane: PlaneRowReduceMicrokernel,
    #[cube(comptime)]
    planes: usize,
}

impl CubeRowReduceMicrokernel {
    /// Planes splitting one row.
    ///
    /// # Guarantees
    ///
    /// - At least one, dividing the row's lines at its work item's width.
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// Units per plane ([`PlaneRowReduceMicrokernel::lanes`]).
    pub fn lanes(&self) -> usize {
        self.plane.lanes()
    }

    /// Elements of the row held by each plane ([`PlaneRowReduceMicrokernel::run_element_count`]).
    pub fn run_element_count(&self) -> usize {
        self.plane.run_element_count()
    }

    /// Compile-time `Map -> Reduce -> Map` program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.plane.program()
    }

    /// Bytes of shared memory holding per-plane reduction slots (`planes * size_of::<f32>()`).
    ///
    /// # Guarantees
    ///
    /// - Matches the reduction scratch allocated by the kernel, excluding any encoded-output
    ///   stage.
    pub fn shared_memory(&self) -> usize {
        self.planes * size_of::<f32>()
    }
}

#[cube]
impl CubeRowReduceMicrokernel {
    /// Evaluates `self.program()` over `cube`'s row of `input` (and optional `aux`), writing `out`
    /// through [`CubeStore`](crate::row_store::CubeStore) configured by `stage`.
    ///
    /// # Assumptions
    ///
    /// - Active operands (`aux` when `Some`, and `out` under [`CubeStage::Direct`]) bind at
    ///   `input`'s vector width, which divides [`run_element_count`](Self::run_element_count).
    /// - `aux` is `ComptimeOption::Some` if and only if `self.program().has_aux_input`.
    /// - Every unit of the cube calls this once in uniform control flow.
    pub fn run<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        aux: &ComptimeOption<Tile>,
        out: &Tile,
        scalar0: f32,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_row_reduce_microkernel::<E, N>(
            cube,
            input,
            aux,
            out,
            scalar0,
            self.plane,
            self.planes,
            stage,
        );
    }
}

impl core::fmt::Display for CubeRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={} {}", self.planes, self.plane)
    }
}

impl Microkernel for CubeRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = CubeRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the cube's planes reduce across a plane, and the device commits to no plane width";

    fn refusal(hw: &Hardware, _item: &RowReduceWorkItem, settings: &Self::Settings) -> Decline {
        Self::plane_refusal(hw, settings)
    }

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    fn candidates(
        hw: &Hardware,
        item: &RowReduceWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        pick_candidate(hw, item, settings).into_iter()
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RowReduceOperand>) {
        self.plane.vectorize(&(), vectorization);
    }

    fn estimate(
        &self,
        item: &RowReduceWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, &(), planes, estimate);
    }
}

fn pick_candidate(
    hw: &Hardware,
    item: &RowReduceWorkItem,
    settings: &CubeRowReduceMicrokernelSettings,
) -> Option<CubeRowReduceMicrokernel> {
    let (width, lines) = (item.lane_count, item.lines());
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let lanes = hw.plane_dim().ok()? as usize;
    let ceiling = settings
        .planes
        .get()
        .min((lines / lanes).max(1))
        .min((max_units / lanes).max(1));
    let planes = (1..=ceiling).rev().find(|&planes| {
        lines.is_multiple_of(planes)
            && (lines / planes * width).is_multiple_of(item.store.owner_run_step())
    })?;
    let plane = PlaneRowReduceMicrokernel::over_run(lanes, lines / planes * width, item.program);
    Some(CubeRowReduceMicrokernel { plane, planes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
        MapStepOp,
    };
    use crate::row_store::RowStore;
    use core::num::NonZeroUsize;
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
    fn a_device_without_a_committed_plane_width_runs_no_cube_of_planes() {
        let item = RowReduceWorkItem {
            program: max_center_program(),
            element: F32,
            dim_count: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRowReduceMicrokernelSettings::DEFAULT;
        assert_eq!(
            CubeRowReduceMicrokernel::best(&devices::wgpu_no_subgroups(), &item, &settings),
            Err(Decline::DeviceLacks {
                why: CubeRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_cube_takes_the_most_planes_dividing_its_row() {
        let item = RowReduceWorkItem {
            program: max_center_program(),
            element: F32,
            dim_count: 1000,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRowReduceMicrokernelSettings::DEFAULT;
        let cube = CubeRowReduceMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.planes(), cube.run_element_count()), (2, 500));
    }

    #[test]
    fn a_packed_cube_splits_its_row_in_whole_blocks() {
        let item = RowReduceWorkItem {
            program: max_center_program(),
            element: F32,
            dim_count: 192,
            store: RowStore::Packed {
                block: NonZeroUsize::new(32).unwrap(),
                scales_per_word: NonZeroUsize::new(1).unwrap(),
            },
            lane_count: 1,
        };
        let settings = CubeRowReduceMicrokernelSettings::DEFAULT;
        let cube = CubeRowReduceMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.planes(), cube.run_element_count()), (3, 64));
    }
}
