use super::CubeRowReduceMicrokernelSettings;
use super::microkernel::cube_row_reduce_microkernel;
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_reduce::{RowAmax, RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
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
/// - The launch cube arranges [`plane_count`](Self::plane_count) planes along `y`, each
///   [`lane_count`](Self::lane_count) wide.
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
    plane_count: usize,
}

impl CubeRowReduceMicrokernel {
    /// Planes splitting one row.
    ///
    /// # Guarantees
    ///
    /// - At least one, dividing the row's lines at its work item's width.
    pub fn plane_count(&self) -> usize {
        self.plane_count
    }

    /// Units per plane ([`PlaneRowReduceMicrokernel::lane_count`]).
    pub fn lane_count(&self) -> usize {
        self.plane.lane_count()
    }

    /// Elements of the row held by each plane ([`PlaneRowReduceMicrokernel::run_element_count`]).
    pub fn run_element_count(&self) -> usize {
        self.plane.run_element_count()
    }

    /// Compile-time `Map -> Reduce -> Map` program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.plane.program()
    }

    /// Bytes of shared memory holding per-plane reduction slots (`plane_count * size_of::<f32>()`).
    ///
    /// # Guarantees
    ///
    /// - Matches the reduction scratch allocated by the kernel, excluding any encoded-output
    ///   stage.
    pub fn shared_memory_bytes(&self) -> usize {
        self.plane_count * size_of::<f32>()
    }
}

#[cube]
impl CubeRowReduceMicrokernel {
    /// Evaluates `self.program()` over `cube`'s row of `input` (and optional `addend` and `aux`),
    /// writing `out` through [`CubeStore`](crate::row_store::CubeStore) configured by `stage`, and
    /// the held row into `sum` when given, recording what it writes into `amax`.
    /// Call [`raise_amax`](Self::raise_amax) once after the row loop, or the word stays as it was.
    ///
    /// # Assumptions
    ///
    /// - Active operands (`addend`, `aux` and `sum` when `Some`, and `out` under
    ///   [`CubeStage::Direct`]) bind at `input`'s vector width, which divides
    ///   [`run_element_count`](Self::run_element_count).
    /// - `addend` is `ComptimeOption::Some` if and only if `self.program().load` is.
    /// - `sum` is shaped like `input` and aliases no other operand.
    /// - `aux` is `ComptimeOption::Some` if and only if `self.program().has_aux_input`.
    /// - `scalar0` is `ComptimeOption::Some` if and only if `self.program().has_scalar_input`.
    /// - `amax` is new or recorded by this microkernel, under `self.program().writes_amax`, which
    ///   takes [`CubeStage::Direct`].
    /// - Every unit of the cube calls this once in uniform control flow.
    #[allow(clippy::too_many_arguments, reason = "each operand is its own tile")]
    pub fn row_reduce<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        addend: &ComptimeOption<Tile>,
        aux: &ComptimeOption<Tile>,
        out: &Tile,
        sum: &ComptimeOption<Tile>,
        amax: &mut RowAmax,
        scalar0: ComptimeOption<f32>,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_row_reduce_microkernel::<E, N>(
            cube,
            input,
            addend,
            aux,
            out,
            sum,
            amax,
            scalar0,
            self.plane,
            self.plane_count,
            stage,
        );
    }

    /// Raises `word` by what `amax` recorded, once a plane.
    ///
    /// # Assumptions
    ///
    /// - `self.program().writes_amax` is set, and `word` holds at least one word.
    /// - Every unit of the cube calls this in uniform control flow.
    pub fn raise_amax(&self, amax: &RowAmax, word: &[Atomic<u32>]) {
        amax.raise(word, true);
    }
}

impl core::fmt::Display for CubeRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={} {}", self.plane_count, self.plane)
    }
}

impl Microkernel for CubeRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = CubeRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the cube's planes reduce across a plane, and the device commits to no plane width";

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
    let lane_count = hw.plane_dim().ok()? as usize;
    let ceiling = settings
        .plane_count
        .get()
        .min((lines / lane_count).max(1))
        .min((max_units / lane_count).max(1));
    let plane_count = (1..=ceiling).rev().find(|&planes| {
        lines.is_multiple_of(planes)
            && (lines / planes * width).is_multiple_of(item.store.owner_run_step())
    })?;
    let plane =
        PlaneRowReduceMicrokernel::over_run(lane_count, lines / plane_count * width, item.program);
    Some(CubeRowReduceMicrokernel { plane, plane_count })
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

    #[test]
    fn a_device_without_a_committed_plane_width_runs_no_cube_of_planes() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            dim_count: 1024,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRowReduceMicrokernelSettings::DEFAULT;
        assert_eq!(
            CubeRowReduceMicrokernel::best(&devices::wgpu_no_subgroups(), &item, &settings),
            Err(Decline::Unserved {
                why: CubeRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_cube_takes_the_most_planes_dividing_its_row() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            dim_count: 1000,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let settings = CubeRowReduceMicrokernelSettings::DEFAULT;
        let cube = CubeRowReduceMicrokernel::best(&devices::m2_pro(), &item, &settings).unwrap();
        assert_eq!((cube.plane_count(), cube.run_element_count()), (2, 500));
    }

    #[test]
    fn a_packed_cube_splits_its_row_in_whole_blocks() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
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
        assert_eq!((cube.plane_count(), cube.run_element_count()), (3, 64));
    }
}
