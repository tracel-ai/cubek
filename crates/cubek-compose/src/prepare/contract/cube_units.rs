use core::num::NonZeroUsize;

use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space, StageStorage};
use cubek_microkernel::matmul::cube::{
    CubeUnitsMatmulMicrokernel, CubeUnitsMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    ContractEpilogue, MatmulMicrokernel, MatmulOperand, MatmulOperands,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{Microkernel, StageLayout};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::windowed::{ContractBlock, ContractSpecs};
use crate::planning::{ContractMicrokernel, CubeUnitsContractNode, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;

const BIAS_OUTSIDE_PLANES: &str =
    "a bias is added a plane at a time, and the device's planes are not as wide as the setting's";

/// Prepares cube-scope windowed contractions whose units each hold a block in their registers and
/// read both operands from shared memory, for elements the device has no matrix instruction for.
pub struct CubeUnitsContractPreparer;

impl CubeUnitsContractPreparer {
    /// Prepares the contraction `specs` read from `stage`, on `hw` at `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when depthwise grouping, the width of the device's planes under a bias,
    /// the cube's units, its shared memory, the grid limits, or `contract` refuse the launch.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &ContractSpecs,
        settings: &CubeUnitsMatmulMicrokernelSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        specs.check_contracts_channels()?;
        check_bias_planes(hw, specs, settings)?;
        let space = stage.problem.space();
        let item = specs.work_item();
        let tiles = UnitsTiles::new(hw, space, specs, settings)?;
        let steps = tiles.stage_steps(hw, space);
        let block = tiles.block(&steps);
        let partitioning = Partitioning::new(space.clone(), tiles.levels(&steps));
        let widths = specs.settle_widths(hw, &partitioning, tiles.vectorization());
        let node = MicrokernelNode::Contract(ContractMicrokernel::CubeUnits(Box::new(
            CubeUnitsContractNode {
                microkernel: tiles.microkernel,
                epilogue: specs.epilogue,
                bias_dims: specs.bias_dims.clone(),
            },
        )));

        StageExtractor::new(stage).finalize_stage_meta(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: settings.units.count() as u32,
                    shared_memory: tiles.stage_bytes(hw, &steps),
                },
                lane_count: widths.out,
                output_element_count: specs.output_element_count(space),
                out_elem_size_bytes: specs.elements.out.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &specs.dynamic_dims,
            node,
            StageBlueprintMeta {
                storage: tiles.storage(space, &steps),
                operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
                ..StageBlueprintMeta::default()
            },
            |grid, estimate| {
                estimate.staging = Some(block.staging(
                    specs.contracted_cell_count(space),
                    1,
                    &widths,
                    &specs.elements,
                    CubeUnitsMatmulMicrokernel::PIPELINING,
                ));
                tiles.unit.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }
}

/// Refuses a bias where the device's planes are not those of `settings`: the units ask nothing of
/// one another but through shared memory, whatever planes the device runs, but a plane adds a bias.
fn check_bias_planes(
    hw: &Hardware,
    specs: &ContractSpecs,
    settings: &CubeUnitsMatmulMicrokernelSettings,
) -> Result<(), Decline> {
    let has_bias = specs.epilogue != ContractEpilogue::None;
    if has_bias && hw.plane_size() != Ok(settings.units.count() as u32) {
        return Err(Decline::Unserved {
            why: BIAS_OUTSIDE_PLANES,
        });
    }
    Ok(())
}

/// How a cube's box and its stages are cut over its planes and units.
struct UnitsTiles<'a> {
    specs: &'a ContractSpecs,
    settings: &'a CubeUnitsMatmulMicrokernelSettings,
    unit: UnitRegistersMatmulMicrokernel,
    microkernel: CubeUnitsMatmulMicrokernel,
    spread: RowSpread,
}

impl<'a> UnitsTiles<'a> {
    fn new(
        hw: &Hardware,
        space: &Space,
        specs: &'a ContractSpecs,
        settings: &'a CubeUnitsMatmulMicrokernelSettings,
    ) -> Result<Self, Decline> {
        let item = specs.work_item();
        let contracted = space.extent(specs.dimensions.k).next_power_of_two();
        let unit = UnitRegistersMatmulMicrokernel::best(
            hw,
            &item,
            &UnitRegistersMatmulMicrokernelSettings {
                depth: NonZeroUsize::new(contracted)
                    .map_or(settings.unit.depth, |most| most.min(settings.unit.depth)),
                ..settings.unit
            },
        )?;
        // A few rows leave units idle that the dimension before them can use, where the lhs alone
        // varies along it.
        let row_block_count = match specs.across.is_some() && specs.rhs_across().is_none() {
            true => space
                .extent(specs.dimensions.m)
                .div_ceil(unit.block().rows.get()),
            false => usize::MAX,
        };
        Ok(Self {
            specs,
            settings,
            unit,
            microkernel: CubeUnitsMatmulMicrokernel::new(unit, &item),
            spread: RowSpread::over(
                settings.units.along_m.get(),
                settings.planes.along_m.get(),
                row_block_count,
            ),
        })
    }

    /// The box of a cube whose stages hold `steps`.
    fn block(&self, steps: &StageSteps) -> ContractBlock {
        let unit = self.unit.block();
        let column_count = self.settings.units.along_n.get() * self.settings.planes.along_n.get();
        ContractBlock {
            rows: unit.rows.get() * self.spread.row_count(),
            across: self.spread.across_count(),
            columns: unit.columns.get() * column_count,
            depth: unit.depth.get() * steps.count(),
        }
    }

    /// Cells of the contracted `dimension` one step of a unit's block covers.
    fn step_cells(&self, dimension: Dimension) -> usize {
        match dimension == self.specs.dimensions.k {
            true => self.unit.block().depth.get(),
            false => 1,
        }
    }

    /// The longest stages the setting asks for that a cube of `hw` holds.
    fn stage_steps(&self, hw: &Hardware, space: &Space) -> StageSteps {
        let totals: Vec<_> = (self.specs.contracted_dims.iter())
            .map(|&dimension| {
                let cells = self.step_cells(dimension);
                (dimension, space.extent(dimension).div_ceil(cells))
            })
            .collect();
        let budget = hw.shared_memory_budget();
        StageSteps::longest(&totals, self.settings.stage_step_count.get(), |steps| {
            self.stage_bytes(hw, steps) <= budget
        })
    }

    /// Bytes of a stage of `steps`, whose tiles take what its rows would: they cover it unpadded.
    fn stage_bytes(&self, hw: &Hardware, steps: &StageSteps) -> usize {
        let item = self.specs.work_item();
        self.block(steps).stage(self.specs).bytes(
            hw,
            StagedOperands::Both,
            &item,
            &StageStorage::STRIDED,
            self.unit.statement().orders,
            MatmulOperands::AS_BOUND,
            item.packings(),
            |_| CopyEngine::Units,
        )
    }

    /// How a stage of `steps` lays the box of both operands. Transposed, whose lines lie across the
    /// contraction, a step at a time, as global memory holds them: units filling the stage in turn
    /// then read runs of it.
    fn storage(&self, space: &Space, steps: &StageSteps) -> StageStorage {
        let dimensions = self.specs.dimensions;
        let block = self.block(steps);
        let cells = |dimension| match steps.along(dimension) {
            Some(_) if self.microkernel.is_transposed() => 1,
            Some(count) => count * self.step_cells(dimension),
            None if dimension == dimensions.m => block.rows,
            None if dimension == dimensions.n => block.columns,
            None if Some(dimension) == self.specs.across => block.across,
            None => 1,
        };
        let tile = (space.dimensions())
            .map(|dimension| (dimension, cells(dimension)))
            .collect();
        StageLayout::Blocks.storage(space, tile)
    }

    /// The levels from a unit's step up to the batches.
    fn levels(&self, steps: &StageSteps) -> Vec<Level> {
        let dimensions = self.specs.dimensions;
        let unit = self.unit.block();
        let mut leaf = vec![
            (dimensions.m, unit.rows.get()),
            (dimensions.n, unit.columns.get()),
        ];
        leaf.extend(
            (self.specs.contracted_dims.iter())
                .map(|&dimension| (dimension, self.step_cells(dimension))),
        );
        let across = self.specs.across.filter(|_| self.spread.across_count() > 1);
        let laid = |shares: RowShares, columns: usize| -> Vec<_> {
            (across.map(|across| (across, shares.across)).into_iter())
                .chain([(dimensions.m, shares.rows), (dimensions.n, columns)])
                .collect()
        };
        let mut grid = self.specs.grid_dimensions().to_vec();
        grid.extend(self.specs.across);
        Levels::leaf(&leaf)
            .walk(&steps.counts)
            .units(&laid(self.spread.units, self.settings.units.along_n.get()))
            .planes(&laid(
                self.spread.planes,
                self.settings.planes.along_n.get(),
            ))
            .walk_every(&self.specs.contracted_dims)
            .cubes(&grid)
            .batches(&self.specs.outer)
            .build()
    }

    /// The lines the microkernel asks for, the output's only where its buffer runs along them.
    fn vectorization(&self) -> Vectorization<MatmulOperand> {
        let mut vectorization = Vectorization::new();
        self.microkernel.vectorize(&mut vectorization);
        let lined = self
            .specs
            .dimensions
            .of(self.microkernel.output_lined_along());
        if !self.specs.is_direct_output() || self.specs.inner.out != lined {
            vectorization.require(VectorRequirement::Elementwise {
                operand: MatmulOperand::Out,
            });
        }
        vectorization
    }
}

/// The steps of a unit's block one stage holds along each contracted dimension.
///
/// # Guarantees
///
/// - A dimension takes several steps only where every one inside it is held whole, so a stage is
///   a run of the walk.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StageSteps {
    /// Outermost first, one for each contracted dimension. Position Usage.
    pub counts: Vec<(Dimension, usize)>,
}

impl StageSteps {
    /// The most steps, `most` at most, that `fits` accepts and that a whole number of walks the
    /// `totals`, the steps of each contracted dimension, outermost first. One step where `fits`
    /// accepts none.
    fn longest(totals: &[(Dimension, usize)], most: usize, fits: impl Fn(&Self) -> bool) -> Self {
        let mut steps = Self {
            counts: totals
                .iter()
                .map(|&(dimension, _)| (dimension, 1))
                .collect(),
        };
        for (position, &(_, total)) in totals.iter().enumerate().rev() {
            let held = steps.count();
            let longest = (2..=total.min(most / held))
                .rev()
                .filter(|&count| total.is_multiple_of(count))
                .map(|count| steps.with_count_at(position, count))
                .find(|candidate| fits(candidate));
            steps = longest.unwrap_or(steps);
            if steps.counts[position].1 != total {
                break;
            }
        }
        steps
    }

    /// Steps a stage holds.
    fn count(&self) -> usize {
        self.counts.iter().map(|&(_, count)| count).product()
    }

    /// Steps a stage holds along `dimension`, `None` where it is not contracted.
    fn along(&self, dimension: Dimension) -> Option<usize> {
        (self.counts.iter())
            .find(|&&(held, _)| held == dimension)
            .map(|&(_, count)| count)
    }

    fn with_count_at(&self, position: usize, count: usize) -> Self {
        let mut steps = self.clone();
        steps.counts[position].1 = count;
        steps
    }
}

/// The units of a plane, or the planes of a cube, along the rows and along the dimension before
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowShares {
    pub rows: usize,
    pub across: usize,
}

impl RowShares {
    /// `laid` along the rows, those past the fewest that hold `needed` laid across.
    fn over(laid: usize, needed: usize) -> Self {
        let rows = (needed..=laid)
            .find(|&count| laid.is_multiple_of(count))
            .unwrap_or(laid);
        Self {
            rows,
            across: laid / rows,
        }
    }
}

/// How the units a cube lays along the rows share the rows and the dimension before them.
///
/// # Guarantees
///
/// - The units of a plane, and the planes of a cube, are as many as the setting lays along the
///   rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowSpread {
    pub units: RowShares,
    pub planes: RowShares,
}

impl RowSpread {
    /// `units` a plane and `planes` a cube over `row_block_count` blocks of rows, at least one.
    fn over(units: usize, planes: usize, row_block_count: usize) -> Self {
        let units = RowShares::over(units, row_block_count);
        Self {
            units,
            planes: RowShares::over(planes, row_block_count.div_ceil(units.rows)),
        }
    }

    /// Blocks a cube holds along the rows.
    fn row_count(&self) -> usize {
        self.units.rows * self.planes.rows
    }

    /// Blocks a cube holds along the dimension before the rows.
    fn across_count(&self) -> usize {
        self.units.across * self.planes.across
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::prepared::PreparedLaunch;
    use crate::problem::{Composable, CompositionRecorder};
    use crate::settings::{CubeCompositionSettings, CubeWindowedContractSettings, ScopeSettings};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Semiring;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_microkernel::matmul::cube::{MatmulPlaneLayout, MatmulUnitLayout};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M, N};
    use cubek_std::operand::{OperandBindingSpec, WindowDirection};
    use cubek_std::tensor::Placement;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const POSITION: Dimension = Dimension(5);
    const TAP: Dimension = Dimension(6);

    /// The weight gradient of a 1D window, `[tap, m, n]` out of `[tap, position, m]` and
    /// `[position, n]`, `f16` inputs summed into an `f32` output.
    struct HalfWeightGradient;

    /// A 1D window over each channel alone, `[position, n]` out of `[position, tap, n]` and
    /// `[tap, n]`.
    struct Depthwise;

    impl Composable for Depthwise {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[(POSITION, 64), (N, 32), (TAP, 3)]);
            let lhs = recorder.input(&[POSITION, TAP, N]);
            recorder.set_windowed_projection_with(
                lhs,
                &[1],
                &[1],
                &[0],
                WindowDirection::Forward,
                false,
            );
            let rhs = recorder.input(&[TAP, N]);
            let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[TAP]);
            recorder.output(out);
            for operand in [lhs, rhs, out] {
                recorder.bind(
                    OperandBindingSpec::plain(operand, F32)
                        .with_placement(Placement {
                            elem_alignment: ElemAlignment::dense_rows(32),
                            start_bytes: 0,
                        })
                        .with_inner_dim(N),
                );
            }
        }
    }

    impl Composable for HalfWeightGradient {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[(POSITION, 64), (TAP, 3), (M, 32), (N, 32)]);
            let lhs = recorder.input(&[TAP, POSITION, M]);
            recorder.set_windowed_projection_with(
                lhs,
                &[1],
                &[1],
                &[0],
                WindowDirection::Forward,
                false,
            );
            let rhs = recorder.input(&[POSITION, N]);
            let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[POSITION]);
            recorder.output(out);
            for (operand, element, inner) in [(lhs, F16, M), (rhs, F16, N), (out, F32, M)] {
                recorder.bind(
                    OperandBindingSpec::plain(operand, element)
                        .with_placement(Placement {
                            elem_alignment: ElemAlignment::dense_rows(32),
                            start_bytes: 0,
                        })
                        .with_inner_dim(inner),
                );
            }
        }
    }

    const SETTINGS: CubeUnitsMatmulMicrokernelSettings = CubeUnitsMatmulMicrokernelSettings {
        unit: UnitRegistersMatmulMicrokernelSettings::DOUBLE_ROWS,
        units: MatmulUnitLayout::new(8, 4),
        planes: MatmulPlaneLayout::new(1, 2),
        stage_step_count: NonZeroUsize::new(4).unwrap(),
    };

    fn prepared(
        hw: &Hardware,
        problem: &impl Composable,
        settings: CubeUnitsMatmulMicrokernelSettings,
    ) -> Result<PreparedLaunch, Decline> {
        let scope = ScopeSettings::Cube(CubeCompositionSettings {
            contract: Some(CubeWindowedContractSettings::Units(settings)),
            ..CubeCompositionSettings::DEFAULT
        });
        PreparedLaunch::prepare_composable(hw, problem, &scope)
    }

    /// An `f16` input is read in lines no wider than those of the `f32` output it is lined with.
    #[test]
    fn an_input_lined_with_a_wider_output_takes_its_width() {
        let launch = prepared(&devices::bare_h100(), &HalfWeightGradient, SETTINGS)
            .expect("a cube holds the setting");
        let [lhs, _, out] = launch
            .operand_widths()
            .expect("a contraction binds its widths");
        assert!(out > 1);
        assert_eq!(lhs, out);
    }

    #[test]
    fn a_depthwise_contraction_is_declined() {
        let declined = prepared(&devices::bare_h100(), &Depthwise, SETTINGS).err();
        assert!(
            matches!(declined, Some(Decline::Unserved { why }) if why.contains("depthwise")),
            "{declined:?}"
        );
    }

    #[test]
    fn a_setting_larger_than_a_cube_is_declined() {
        let settings = CubeUnitsMatmulMicrokernelSettings {
            planes: MatmulPlaneLayout::new(64, 64),
            ..SETTINGS
        };
        let declined = prepared(&devices::bare_h100(), &HalfWeightGradient, settings).err();
        assert!(
            matches!(declined, Some(Decline::CubePastDevice { .. })),
            "{declined:?}"
        );
    }

    #[test]
    fn a_stage_past_the_shared_memory_is_declined() {
        let mut hw = devices::bare_h100();
        devices::topology(&mut hw).max_shared_memory_size = 64;
        let declined = prepared(&hw, &HalfWeightGradient, SETTINGS).err();
        assert!(
            matches!(declined, Some(Decline::SharedMemoryPastDevice { .. })),
            "{declined:?}"
        );
    }

    /// A stage grows along the innermost dimension first, and past it only once it holds it whole.
    #[test]
    fn a_stage_holds_a_run_of_the_walk() {
        let steps = |most| StageSteps::longest(&[(TAP, 3), (K, 4)], most, |_| true).counts;
        assert_eq!(steps(3), [(TAP, 1), (K, 2)]);
        assert_eq!(steps(8), [(TAP, 1), (K, 4)]);
        assert_eq!(steps(12), [(TAP, 3), (K, 4)]);
    }

    #[test]
    fn a_stage_that_never_fits_is_one_step() {
        let steps = StageSteps::longest(&[(TAP, 3), (K, 4)], 12, |_| false);
        assert_eq!(steps.count(), 1);
    }

    /// Rows that fill the cube leave the dimension before them to the grid.
    #[test]
    fn rows_that_fill_a_cube_are_not_spread() {
        for blocks in [16, 40, usize::MAX] {
            let spread = RowSpread::over(8, 2, blocks);
            assert_eq!((spread.row_count(), spread.across_count()), (16, 1));
        }
    }

    /// Units are taken from the planes first, and only as many as leave the rows whole.
    #[test]
    fn units_past_the_rows_go_to_the_dimension_before() {
        let shares = |[rows, across]: [usize; 2]| RowShares { rows, across };
        let spread = |units, planes| RowSpread {
            units: shares(units),
            planes: shares(planes),
        };
        assert_eq!(RowSpread::over(8, 2, 1), spread([1, 8], [1, 2]));
        assert_eq!(RowSpread::over(8, 2, 3), spread([4, 2], [1, 2]));
        assert_eq!(RowSpread::over(8, 2, 8), spread([8, 1], [1, 2]));
    }
}
