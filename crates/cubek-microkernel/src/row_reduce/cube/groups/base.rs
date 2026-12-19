use super::CubeGroupsRowReduceMicrokernelSettings;
use super::microkernel::cube_groups_row_reduce_microkernel;
use crate::row_reduce::{RowReduceOperand, RowReduceProgram, RowReduceWorkItem};
use crate::row_store::{CubeStage, RunShare};
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A cube's rows, each owned by a power-of-two group of units: each unit holds its lines in
/// registers, maps them through `program.prologue`, reduces partials across its group under
/// `program.monoid` via [`GroupReduce`], evaluates `program.scalar_post`, and writes
/// `program.epilogue` through [`CubeStore`](crate::row_store::CubeStore).
///
/// Under a plain store it asks nothing of the hardware, halving in shared memory whenever the
/// device commits to no plane width.
///
/// # Assumptions
///
/// - The launch cube arranges groups of [`units`](Self::units) units along `x` (one group per row)
///   and groups along `y`.
///
/// # Guarantees
///
/// - Plans unit shares at its work item's width and runs at every narrower width dividing the row,
///   walking shares past [`RunShare::MAX_UNROLLED_LINES`] in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeGroupsRowReduceMicrokernel {
    #[cube(comptime)]
    units: usize,
    #[cube(comptime)]
    dim: usize,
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
    /// A group of whole planes of `lanes` units reduces each plane via plane instructions, then
    /// combines plane slots in shared memory.
    Planes {
        /// Committed plane width in units.
        lanes: usize,
    },
    /// Fallback reduction halving through shared memory with one `f32` slot per unit.
    Halving,
}

impl GroupReduce {
    /// Selects the reduction strategy for a group of `units` units on `hw`.
    ///
    /// # Assumptions
    ///
    /// - `units` is a power of two.
    ///
    /// # Guarantees
    ///
    /// - Selects a plane-based strategy only when `hw` commits to a plane width; [`Halving`](Self::Halving)
    ///   asks nothing of the hardware.
    pub fn of(hw: &Hardware, units: usize) -> Self {
        match (units, hw.plane_dim()) {
            (1, _) => Self::Alone,
            (units, Ok(lanes)) if units <= lanes as usize => Self::Shuffles,
            (units, Ok(lanes)) if units.is_multiple_of(lanes as usize) => Self::Planes {
                lanes: lanes as usize,
            },
            _ => Self::Halving,
        }
    }

    /// Bytes of shared memory required by one group of `unit_count` units for partial reduction
    /// slots.
    ///
    /// # Assumptions
    ///
    /// - For [`Self::Planes`], `lanes` is at least one.
    ///
    /// # Panics
    ///
    /// Panics for [`Self::Planes`] if `lanes == 0`, violating its Assumption.
    pub fn bytes_for_unit_count(&self, unit_count: usize) -> usize {
        let slots = match self {
            Self::Alone | Self::Shuffles => 0,
            Self::Planes { lanes } => unit_count / lanes,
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
    pub fn units(&self) -> usize {
        self.units
    }

    /// Elements along the reduced row dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Compile-time `Map -> Reduce -> Map` program executed over each row.
    pub fn program(&self) -> RowReduceProgram {
        self.program
    }

    /// Bytes of shared memory required per group for reduction slots, excluding any encoded-output
    /// stage.
    pub fn shared_memory(&self) -> usize {
        self.reduce.bytes_for_unit_count(self.units)
    }
}

#[cube]
impl CubeGroupsRowReduceMicrokernel {
    /// Evaluates `self.program` over `cube`'s `groups` rows of `input` (and optional `aux`),
    /// writing `out` through [`CubeStore`](crate::row_store::CubeStore) configured by `stage`.
    ///
    /// # Assumptions
    ///
    /// - Active operands (`aux` when `Some`, and `out` under [`CubeStage::Direct`]) bind at
    ///   `input`'s vector width, which divides [`dim`](Self::dim).
    /// - `aux` is `ComptimeOption::Some` if and only if `self.program.has_aux_input`.
    /// - `cube` yields at most one group per unit per call, and every unit of the cube calls this
    ///   in uniform control flow.
    #[allow(clippy::too_many_arguments)]
    pub fn run<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        aux: &ComptimeOption<Tile>,
        out: &Tile,
        scalar0: f32,
        #[comptime] groups: usize,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_groups_row_reduce_microkernel::<E, N>(
            cube,
            input,
            aux,
            out,
            scalar0,
            comptime!(RunShare {
                elements: self.dim,
                units: self.units,
            }),
            self.reduce,
            groups,
            self.program,
            stage,
        );
    }
}

impl CubeGroupsRowReduceMicrokernel {
    fn share(&self) -> RunShare {
        RunShare {
            elements: self.dim,
            units: self.units,
        }
    }
}

impl core::fmt::Display for CubeGroupsRowReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}

impl Microkernel for CubeGroupsRowReduceMicrokernel {
    type WorkItem = RowReduceWorkItem;
    type Settings = CubeGroupsRowReduceMicrokernelSettings;
    type Operand = RowReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "none: the cube's groups ask nothing of the device, so every device runs one";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    fn candidates(
        hw: &Hardware,
        item: &RowReduceWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(pick_candidate(hw, item, settings))
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RowReduceOperand>) {
        for requirement in RowReduceOperand::along_run(self.dim, self.program.has_aux_input) {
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
) -> CubeGroupsRowReduceMicrokernel {
    let lines = item.lines();
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let needed = lines
        .div_ceil(RunShare::MAX_UNROLLED_LINES)
        .next_power_of_two();
    let ceiling = RunShare::units_within(lines.min(max_units));
    let units = RunShare::units_within(settings.units.get())
        .max(needed)
        .min(ceiling);
    CubeGroupsRowReduceMicrokernel {
        units,
        dim: item.dim_count,
        reduce: GroupReduce::of(hw, units),
        program: item.program,
    }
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
    use cubek_std::devices;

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
    fn group_reduce_selects_alone_shuffles_planes_and_halving() {
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupReduce::of(&m2, 1), GroupReduce::Alone);
        assert_eq!(GroupReduce::of(&m2, lanes / 2), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::of(&m2, lanes), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::Shuffles.bytes_for_unit_count(lanes), 0);
        assert_eq!(
            GroupReduce::of(&m2, 8 * lanes),
            GroupReduce::Planes { lanes }
        );
        assert_eq!(
            GroupReduce::Planes { lanes }.bytes_for_unit_count(8 * lanes),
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
            program: max_center_program(),
            element: ElemType::Float(FloatKind::F32),
            dim_count: 16_384,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let microkernel = CubeGroupsRowReduceMicrokernel::best(
            &hw,
            &item,
            &CubeGroupsRowReduceMicrokernelSettings::with_units(1),
        )
        .unwrap();
        assert_eq!(microkernel.units(), 256);
        assert_eq!(
            microkernel.share().per_unit_at_width(item.lane_count),
            RunShare::MAX_UNROLLED_LINES
        );
    }
}
