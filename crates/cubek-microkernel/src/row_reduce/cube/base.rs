use super::CubeRowReduceMicrokernelSettings;
use super::microkernel::cube_row_reduce_microkernel;
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_reduce::{RowReduceAuxTiles, RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use crate::row_store::CubeStage;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A row owned by one cube: its planes each hold a contiguous run of the row through
/// [`PlaneRowReduceMicrokernel`], and the planes' partials combine in shared memory under
/// `program.monoid` (and optional second pass) before writing out through
/// [`CubeStore`](crate::row_store::CubeStore).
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

    /// Compile-time single- or two-pass row-reduction program executed over each row.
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
    /// Evaluates `self.program()` over `cube`'s row of `input` (with optional `input1` and `aux`
    /// tiles in `EI`), writing `EO` into `out` through [`CubeStore`](crate::row_store::CubeStore)
    /// configured by `stage`, optional `side_out` in `EI`, and optional global `amax`.
    ///
    /// # Assumptions
    ///
    /// - Active tile operands (`input1`, `aux` slots `0..program.aux_input_count`, `side_out` when
    ///   `Some`, and `out` under [`CubeStage::Direct`]) bind at `input`'s vector width, which
    ///   divides [`run_element_count`](Self::run_element_count).
    /// - `input1` is `ComptimeOption::Some` if and only if `self.program().has_second_input`.
    /// - `aux` slots `0..self.program().aux_input_count` are `ComptimeOption::Some`.
    /// - `side_out` is `ComptimeOption::Some` if and only if `self.program().has_side_output`.
    /// - `amax` is `ComptimeOption::Some` if and only if `self.program().has_amax_output`; when
    ///   `Some`, it holds at least one `Atomic<u32>` word initialized to the bit pattern of a
    ///   finite non-negative `f32` with cleared sign bit (`< F32_INF_BITS`), monotonically
    ///   non-decreasing throughout the launch, `stage` is [`CubeStage::Direct`], and the device
    ///   supports global `Atomic<u32>` `load` and `fetch_max`.
    /// - `input`'s boundary mask reflects row in-bounds status at index `0`
    ///   (`input.flat::<EI, N>().is_in_bounds(0)` is `true` for in-bounds rows and `false` for
    ///   overhanging rows).
    /// - `scalars` holds at least `self.program().scalar_count` runtime `f32` values.
    /// - Every unit of the cube calls this once in uniform control flow.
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
        cube: &Region,
        input: &Tile,
        input1: &ComptimeOption<Tile>,
        aux: &RowReduceAuxTiles,
        out: &Tile,
        side_out: &ComptimeOption<Tile>,
        amax: ComptimeOption<&[Atomic<u32>]>,
        scalars: &Sequence<f32>,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        if comptime!(self.plane.program().has_second_pass()) {
            cube_row_reduce_microkernel::<EI, f32, EO, N>(
                cube,
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                self.plane,
                self.plane_count,
                stage,
            );
        } else {
            cube_row_reduce_microkernel::<EI, EI, EO, N>(
                cube,
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                self.plane,
                self.plane_count,
                stage,
            );
        }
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

    const DECLINE: &'static str = "the cube's planes require valid program bounds and a committed plane width, and fused amax requires a plain output store and global u32 atomic load-store and max";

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
    if !item.program.has_valid_bounds() || !item.supports_amax_on(hw) {
        return None;
    }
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
            out_element: F32,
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
            out_element: F32,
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
            out_element: F32,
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

    #[test]
    fn a_cube_declines_amax_without_u32_minmax_atomics() {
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
            CubeRowReduceMicrokernel::best(
                &no_atomics,
                &item,
                &CubeRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_cube_declines_amax_with_encoded_store() {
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
            CubeRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &CubeRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_cube_declines_program_with_invalid_bounds() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram {
                scalar_count: 99,
                ..RowReduceProgram::max_center_fixture()
            },
            element: F32,
            out_element: F32,
            dim_count: 128,
            store: RowStore::Plain,
            lane_count: 4,
        };
        assert_eq!(
            CubeRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &CubeRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeRowReduceMicrokernel::DECLINE
            })
        );
    }
}
