use super::CubeGroupsRowReduceMicrokernelSettings;
use super::microkernel::cube_groups_row_reduce_microkernel;
use crate::row_reduce::{RowReduceAuxTiles, RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use crate::row_store::{CubeStage, RunShare};
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A cube's rows, each owned by a power-of-two group of units: each unit holds its lines in
/// registers, maps them through `program.prologue`, reduces partials across its group under
/// `program.monoid` via [`GroupReduce`], evaluates `program.scalar_post`, optionally executes a
/// second reduction pass over the held `f32` row, and writes `program.epilogue` through
/// [`CubeStore`](crate::row_store::CubeStore).
///
/// Under a plain store without fused `amax`, it asks nothing of the hardware, halving in shared
/// memory whenever the device commits to no plane width.
///
/// # Assumptions
///
/// - The launch cube arranges groups of [`unit_count`](Self::unit_count) units along `x` (one
///   group per row) and groups along `y`.
///
/// # Guarantees
///
/// - Plans unit shares at its work item's width and runs at every narrower width dividing the row,
///   walking shares past [`RunShare::MAX_UNROLLED_LINES`] in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeGroupsRowReduceMicrokernel {
    #[cube(comptime)]
    unit_count: usize,
    #[cube(comptime)]
    dim_count: usize,
    #[cube(comptime)]
    reduce: GroupReduce,
    #[cube(comptime)]
    program: RowReduceProgram,
}

/// Strategy by which a unit group reduces its per-unit partials under a compile-time monoid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupReduce {
    /// A single unit owns the entire row; no cross-unit reduction occurs.
    Alone,
    /// A group within one plane reduces via plane shuffles with zero shared memory.
    Shuffles,
    /// A group of whole planes of `lane_count` units reduces each plane via plane instructions,
    /// then combines plane slots in shared memory.
    Planes {
        /// Committed plane width in units.
        lane_count: usize,
    },
    /// Fallback reduction halving through shared memory with one `f32` slot per unit.
    Halving,
}

impl GroupReduce {
    /// Selects the reduction strategy for a group of `unit_count` units on `hw`.
    ///
    /// # Assumptions
    ///
    /// - `unit_count` is a power of two.
    ///
    /// # Guarantees
    ///
    /// - Selects a plane-based strategy only when `hw` commits to a plane width; [`Halving`](Self::Halving)
    ///   asks nothing of the hardware.
    pub fn of(hw: &Hardware, unit_count: usize) -> Self {
        match (unit_count, hw.plane_dim()) {
            (1, _) => Self::Alone,
            (units, Ok(lanes)) if units <= lanes as usize => Self::Shuffles,
            (units, Ok(lanes)) if units.is_multiple_of(lanes as usize) => Self::Planes {
                lane_count: lanes as usize,
            },
            _ => Self::Halving,
        }
    }

    /// Bytes of shared memory required by one group of `unit_count` units for partial reduction
    /// slots.
    ///
    /// # Assumptions
    ///
    /// - For [`Self::Planes`], `lane_count` is at least one.
    ///
    /// # Panics
    ///
    /// Panics for [`Self::Planes`] if `lane_count == 0`, violating its Assumption.
    pub fn bytes_for_unit_count(&self, unit_count: usize) -> usize {
        let slots = match self {
            Self::Alone | Self::Shuffles => 0,
            Self::Planes { lane_count } => unit_count / lane_count,
            Self::Halving => unit_count,
        };
        slots * size_of::<f32>()
    }
}

impl CubeGroupsRowReduceMicrokernel {
    /// Units sharing one row.
    ///
    /// # Guarantees
    ///
    /// - A power of two at most the cube's unit limit and the row's lines at its work item's
    ///   width.
    pub fn unit_count(&self) -> usize {
        self.unit_count
    }

    /// Elements along the reduced row dimension.
    pub fn dim_count(&self) -> usize {
        self.dim_count
    }

    /// Compile-time single- or two-pass row-reduction program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.program
    }

    /// Bytes of shared memory required per group for reduction slots, excluding any encoded-output
    /// stage.
    pub fn shared_memory_bytes(&self) -> usize {
        self.reduce.bytes_for_unit_count(self.unit_count)
    }
}

#[cube]
impl CubeGroupsRowReduceMicrokernel {
    /// Evaluates [`program`](Self::program) over `cube`'s `group_count` rows of `input` (with
    /// optional `input1` and `aux` tiles in `EI`), writing `EO` into `out` through
    /// [`CubeStore`](crate::row_store::CubeStore) configured by `stage`, optional `side_out` in
    /// `EI`, and optional global `amax`.
    ///
    /// # Assumptions
    ///
    /// - Active tile operands (`input1`, `aux` slots `0..program.aux_input_count`, `side_out` when
    ///   `Some`, and `out` under [`CubeStage::Direct`]) bind at `input`'s vector width, which
    ///   divides [`dim_count`](Self::dim_count).
    /// - `input1` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_second_input` is true.
    /// - `aux` slots `0..program.aux_input_count` are `ComptimeOption::Some`.
    /// - `side_out` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_side_output` is true.
    /// - `amax` is `ComptimeOption::Some` if and only if [`program`](Self::program)'s
    ///   `has_amax_output` is true; when `Some`, it holds at least one `Atomic<u32>` word
    ///   initialized to the bit pattern of a finite non-negative `f32` with cleared sign bit
    ///   (`< F32_INF_BITS`), monotonically non-decreasing throughout the launch, `stage` is
    ///   [`CubeStage::Direct`], and the device supports global `Atomic<u32>` `load` and
    ///   `fetch_max`.
    /// - `input`'s boundary mask reflects row in-bounds status at index `0`
    ///   (`input.flat::<EI, N>().is_in_bounds(0)` is `true` for in-bounds rows and `false` for
    ///   overhanging rows).
    /// - `scalars` holds at least [`program`](Self::program)'s `scalar_count` runtime `f32`
    ///   values.
    /// - `cube` yields the same count of groups (at most one, uniformly `0` or `1`) for every unit
    ///   in the cube, and every unit of the cube calls this in uniform control flow.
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
        #[comptime] group_count: usize,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        let share = comptime!(RunShare {
            elements: self.dim_count,
            units: self.unit_count,
        });
        if comptime!(self.program.has_second_pass()) {
            cube_groups_row_reduce_microkernel::<EI, f32, EO, N>(
                cube,
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                share,
                self.reduce,
                group_count,
                self.program,
                stage,
            );
        } else {
            cube_groups_row_reduce_microkernel::<EI, EI, EO, N>(
                cube,
                input,
                input1,
                aux,
                out,
                side_out,
                amax,
                scalars,
                share,
                self.reduce,
                group_count,
                self.program,
                stage,
            );
        }
    }
}

impl CubeGroupsRowReduceMicrokernel {
    fn share(&self) -> RunShare {
        RunShare {
            elements: self.dim_count,
            units: self.unit_count,
        }
    }
}

impl core::fmt::Display for CubeGroupsRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.unit_count)
    }
}

impl Microkernel for CubeGroupsRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = CubeGroupsRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "cube-groups row-reduce requires valid program bounds, and fused amax requires a plain output store and global u32 atomic load-store and max";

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
        for requirement in RowReduceOperand::along_run(self.dim_count, self.program) {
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

fn pick_candidate(
    hw: &Hardware,
    item: &RowReduceWorkItem,
    settings: &CubeGroupsRowReduceMicrokernelSettings,
) -> Option<CubeGroupsRowReduceMicrokernel> {
    if !item.program.has_valid_bounds() || !item.supports_amax_on(hw) {
        return None;
    }
    let lines = item.lines();
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let needed = lines
        .div_ceil(RunShare::MAX_UNROLLED_LINES)
        .next_power_of_two();
    let ceiling = RunShare::units_within(lines.min(max_units));
    let unit_count = RunShare::units_within(settings.unit_count.get())
        .max(needed)
        .min(ceiling);
    Some(CubeGroupsRowReduceMicrokernel {
        unit_count,
        dim_count: item.dim_count,
        reduce: GroupReduce::of(hw, unit_count),
        program: item.program,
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
    fn group_reduce_selects_alone_shuffles_planes_and_halving() {
        let m2 = devices::m2_pro();
        let lane_count = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupReduce::of(&m2, 1), GroupReduce::Alone);
        assert_eq!(GroupReduce::of(&m2, lane_count / 2), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::of(&m2, lane_count), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::Shuffles.bytes_for_unit_count(lane_count), 0);
        assert_eq!(
            GroupReduce::of(&m2, 8 * lane_count),
            GroupReduce::Planes { lane_count }
        );
        assert_eq!(
            GroupReduce::Planes { lane_count }.bytes_for_unit_count(8 * lane_count),
            32
        );
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(GroupReduce::of(&hw, 64), GroupReduce::Halving);
        }
        assert_eq!(GroupReduce::Halving.bytes_for_unit_count(64), 256);
    }

    #[test]
    fn a_group_grows_to_hold_its_row_within_the_bound() {
        let hw = devices::m2_pro();
        let item = RowReduceWorkItem {
            program: RowReduceProgram::max_center_fixture(),
            element: F32,
            out_element: F32,
            dim_count: 20_480,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let microkernel = CubeGroupsRowReduceMicrokernel::best(
            &hw,
            &item,
            &CubeGroupsRowReduceMicrokernelSettings::with_unit_count(1),
        )
        .unwrap();
        assert_eq!(microkernel.unit_count(), 256);
        assert_eq!(
            microkernel.share().per_unit_at_width(item.lane_count),
            RunShare::MAX_UNROLLED_LINES
        );
    }

    #[test]
    fn cube_groups_declines_amax_without_u32_minmax_atomics() {
        let no_features = devices::lacking_every_feature(devices::h100());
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
            CubeGroupsRowReduceMicrokernel::best(
                &no_features,
                &item,
                &CubeGroupsRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeGroupsRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn cube_groups_declines_amax_with_encoded_store() {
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
            CubeGroupsRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &CubeGroupsRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeGroupsRowReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn cube_groups_declines_program_with_invalid_bounds() {
        let item = RowReduceWorkItem {
            program: RowReduceProgram {
                aux_input_count: 5,
                ..RowReduceProgram::max_center_fixture()
            },
            element: F32,
            out_element: F32,
            dim_count: 128,
            store: RowStore::Plain,
            lane_count: 4,
        };
        assert_eq!(
            CubeGroupsRowReduceMicrokernel::best(
                &devices::h100(),
                &item,
                &CubeGroupsRowReduceMicrokernelSettings::DEFAULT
            ),
            Err(Decline::Unserved {
                why: CubeGroupsRowReduceMicrokernel::DECLINE
            })
        );
    }
}
