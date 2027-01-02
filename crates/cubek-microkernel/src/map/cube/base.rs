use super::CubeMapMicrokernelSettings;
use super::microkernel::cube_map_microkernel;
use crate::map::{MapInputTiles, MapProgram, MapTileOperand, MapWorkItem};
use crate::row_store::{CubeStage, RunShare};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Cube-scope generic pointwise map microkernel over row-wise runs: each unit group takes one run
/// of a row, unit `u` processing lines `u + i * unit_count` in `f32` SSA registers through a
/// compile-time [`MapProgram`], writing straight or staged-encoded via
/// [`CubeStore`](crate::row_store::CubeStore).
///
/// # Assumptions
///
/// - The launch cube arranges groups of [`unit_count`](Self::unit_count) units along `x` and
///   groups along `y`.
/// - Input slots in [`MapInputTiles`] passed to [`map`](Self::map) are `ComptimeOption::Some` for
///   every index in `0..self.program().distinct_operand_count()`.
/// - `scalars` holds at least `self.program().scalar_count` runtime `f32` values.
///
/// # Guarantees
///
/// - Its run spans whole lines at its work item's width and runs at every narrower width dividing
///   the run, walking per-unit shares beyond `RunShare::MAX_UNROLLED_LINES` in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMapMicrokernel {
    #[cube(comptime)]
    run_element_count: usize,
    #[cube(comptime)]
    unit_count: usize,
    #[cube(comptime)]
    program: MapProgram,
}

impl CubeMapMicrokernel {
    /// Elements of the row spanned by one run.
    ///
    /// # Guarantees
    ///
    /// - Whole lines at the work item's width, dividing the row and satisfying the row store's
    ///   cube run granularity.
    pub fn run_element_count(&self) -> usize {
        self.run_element_count
    }

    /// Units sharing a single run.
    ///
    /// # Guarantees
    ///
    /// - A power of two at most the device's cube unit limit and the run's line count.
    pub fn unit_count(&self) -> usize {
        self.unit_count
    }

    /// Compile-time bytecode executed over each line.
    pub fn program(&self) -> MapProgram {
        self.program
    }
}

#[cube]
impl CubeMapMicrokernel {
    /// Evaluates [`program`](Self::program) over `cube`'s runs, reading active `EI` tiles from
    /// `inputs` and runtime `scalars`, evaluating in `f32`, and writing `EO` into `out` through
    /// one [`CubeStore`](crate::row_store::CubeStore) configured by `stage`.
    ///
    /// # Assumptions
    ///
    /// - Every present input tile (and `out` under [`CubeStage::Direct`]) binds at one shared
    ///   vector width dividing [`run_element_count`](Self::run_element_count).
    /// - Every unit of the cube calls this once in uniform control flow.
    pub fn map<EI: Float, EO: Float>(
        &self,
        cube: &Region,
        inputs: &MapInputTiles,
        out: &Tile,
        scalars: &Sequence<f32>,
        #[comptime] stage: CubeStage,
    ) {
        let share = comptime!(RunShare {
            elements: self.run_element_count,
            units: self.unit_count,
        });
        let program = self.program;
        #[comptime]
        match &inputs.in0 {
            ComptimeOption::Some(first) => {
                let size!(N) = first.vector_size();
                cube_map_microkernel::<EI, EO, N>(
                    cube, inputs, out, scalars, share, program, stage,
                );
            }
            ComptimeOption::None => {
                let size!(N) = out.vector_size();
                cube_map_microkernel::<EI, EO, N>(
                    cube, inputs, out, scalars, share, program, stage,
                );
            }
        }
    }
}

impl core::fmt::Display for CubeMapMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "run={} units={}",
            self.run_element_count, self.unit_count
        )
    }
}

impl Microkernel for CubeMapMicrokernel {
    type WorkItem = MapWorkItem;
    type Settings = CubeMapMicrokernelSettings;
    type Operand = MapTileOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the cube map microkernel requires a MapProgram with valid operand, step, and scalar bounds";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    fn candidates(
        hw: &Hardware,
        item: &MapWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        pick_candidate(hw, item, settings).into_iter()
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MapTileOperand>) {
        require_vectorization(self.program, self.run_element_count, vectorization);
    }

    fn estimate(
        &self,
        item: &MapWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let live_line_count = self.program.input_count + 1;
        estimate.work = Some(unit_work(live_line_count, item.lane_count, item.element));
    }
}

fn pick_candidate(
    hw: &Hardware,
    item: &MapWorkItem,
    settings: &CubeMapMicrokernelSettings,
) -> Option<CubeMapMicrokernel> {
    if !item.program.has_valid_bounds() {
        return None;
    }
    let (width, row_lines) = (item.lane_count, item.lines());
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let units = RunShare::units_within(settings.unit_count.get().min(max_units));
    let lines = settings.line_count.get().min(RunShare::MAX_UNROLLED_LINES);
    let cube_step = item.store.cube_run_step_of_row(item.dim_count);
    let divisor = (1..=(units * lines).min(row_lines))
        .rev()
        .find(|&run| row_lines.is_multiple_of(run) && (run * width).is_multiple_of(cube_step))
        .unwrap_or(row_lines);
    let run_lines = match divisor < units.min(row_lines) {
        true => row_lines,
        false => divisor,
    };
    Some(CubeMapMicrokernel {
        run_element_count: run_lines * width,
        unit_count: units.min(RunShare::units_within(run_lines)),
        program: item.program,
    })
}

fn require_vectorization(
    program: MapProgram,
    run_element_count: usize,
    vectorization: &mut Vectorization<MapTileOperand>,
) {
    for requirement in
        MapTileOperand::along_run(program.distinct_operand_count(), run_element_count)
    {
        vectorization.require(requirement);
    }
}

fn unit_work(live_line_count: usize, width: usize, element: ElemType) -> UnitWork {
    let bytes = live_line_count * width * element.size();
    UnitWork {
        instruction: ArithmeticInstruction::Vector,
        registers: bytes.div_ceil(size_of::<u32>()) as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
    };
    use crate::row_store::RowStore;
    use core::num::NonZeroUsize;
    use cubecl::ir::FloatKind;
    use cubecl::tile::Dimension;
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const H: Dimension = Dimension(0);

    fn gated_program() -> MapProgram {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((H, 0)),
        };
        inputs[1] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((H, 1)),
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Silu,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        steps[1] = MapStep {
            op: MapStepOp::Mul,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Input(1),
        };
        MapProgram {
            input_count: 2,
            inputs,
            step_count: 2,
            steps,
            output_step_index: 1,
            scalar_count: 0,
        }
    }

    #[test]
    fn run_picks_longest_divisor_fitting_group() {
        let item = MapWorkItem {
            program: gated_program(),
            element: F16,
            dim_count: 8192,
            store: RowStore::Plain,
            lane_count: 8,
        };
        let cube = CubeMapMicrokernel::best(
            &devices::strix_halo(),
            &item,
            &CubeMapMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!((cube.run_element_count(), cube.unit_count()), (8192, 256));
    }

    #[test]
    fn group_shrinks_to_short_run() {
        let item = MapWorkItem {
            program: gated_program(),
            element: F16,
            dim_count: 128,
            store: RowStore::Plain,
            lane_count: 8,
        };
        let cube = CubeMapMicrokernel::best(
            &devices::strix_halo(),
            &item,
            &CubeMapMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!((cube.run_element_count(), cube.unit_count()), (128, 16));
    }

    #[test]
    fn packed_run_aligns_to_whole_scale_words() {
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let item = MapWorkItem {
            program: gated_program(),
            element: F32,
            dim_count: 8192,
            store,
            lane_count: 1,
        };
        let cube = CubeMapMicrokernel::best(
            &devices::strix_halo(),
            &item,
            &CubeMapMicrokernelSettings::SPREAD,
        )
        .unwrap();
        assert_eq!(cube.run_element_count(), 8192);
        assert!(
            cube.run_element_count()
                .is_multiple_of(store.cube_run_step_of_row(item.dim_count))
        );
    }

    #[test]
    fn declines_program_with_invalid_bounds() {
        let invalid = MapProgram {
            step_count: 0,
            ..gated_program()
        };
        let item = MapWorkItem {
            program: invalid,
            element: F32,
            dim_count: 128,
            store: RowStore::Plain,
            lane_count: 4,
        };
        assert_eq!(
            CubeMapMicrokernel::best(
                &devices::strix_halo(),
                &item,
                &CubeMapMicrokernelSettings::DEFAULT,
            ),
            Err(Decline::Unserved {
                why: CubeMapMicrokernel::DECLINE,
            })
        );
    }
}
