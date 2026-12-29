//! Cube-scope windowed contraction in the units' registers, out of stages in shared memory.

use super::*;
use crate::planning::CubeUnitsContractNode;
use crate::prepare::extract::StageBlueprintMeta;
use crate::settings::CubeUnitsContractSettings;
use cubecl::tile::StageOrder;
use cubecl::tile::stage::RowChunks;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::cube::CubeUnitsMatmulMicrokernel;

const CUBE_TOO_LARGE: &str = "the setting's planes hold more units than a cube of the device";
const BIAS_OUTSIDE_PLANES: &str =
    "a bias is added a plane at a time, and the device's planes are not as wide as the setting's";
const STAGE_TOO_LARGE: &str =
    "one step of the setting's stages takes more shared memory than a cube of the device holds";

/// The cells of `dimension` one step of a units' block covers: `depth` along `K`, one along any
/// other contracted dimension.
fn step_along(specs: &ContractSpecs, dimension: Dimension, depth: usize) -> usize {
    match dimension == specs.dimensions.k {
        true => depth,
        false => 1,
    }
}

/// The steps of a units' block one stage holds along each contracted dimension.
///
/// # Guarantees
///
/// - A dimension takes several steps only where every one inside it is held whole, so a stage is
///   a run of the walk.
struct UnitStage {
    /// Outermost first, one for each contracted dimension.
    pub counts: Vec<(Dimension, usize)>,
}

impl UnitStage {
    /// The most steps, `most` at most, of which a whole number of stages walks the contraction and
    /// `fits` holds.
    fn new(
        specs: &ContractSpecs,
        space: &Space,
        depth: usize,
        most: usize,
        fits: impl Fn(usize) -> bool,
    ) -> Self {
        let mut held = 1;
        let mut whole = true;
        let mut counts = Vec::with_capacity(specs.contracted_dims.len());
        for &dimension in specs.contracted_dims.iter().rev() {
            let total = space
                .extent(dimension)
                .div_ceil(step_along(specs, dimension, depth));
            let count = match whole {
                true => (1..=total.min(most / held))
                    .rev()
                    .find(|&count| total.is_multiple_of(count) && fits(held * count))
                    .unwrap_or(1),
                false => 1,
            };
            whole = whole && count == total;
            held *= count;
            counts.push((dimension, count));
        }
        counts.reverse();
        Self { counts }
    }

    fn steps(&self) -> usize {
        self.counts.iter().map(|&(_, count)| count).product()
    }

    /// The cells a stage of `block` holds along `dimension`, one step of it as `leaf` states.
    fn edge(
        &self,
        dimension: Dimension,
        leaf: &[(Dimension, usize)],
        block: &ContractBlock,
        dimensions: MatmulDimensions,
    ) -> usize {
        let along = |cells: &[(Dimension, usize)]| {
            cells
                .iter()
                .find(|&&(held, _)| held == dimension)
                .map_or(1, |&(_, count)| count)
        };
        let whole = [(dimensions.m, block.rows), (dimensions.n, block.columns)];
        match whole.iter().find(|&&(held, _)| held == dimension) {
            Some(&(_, cells)) => cells,
            None => along(leaf) * along(&self.counts),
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
    /// Units and planes along the rows.
    pub rows: [usize; 2],
    /// Units and planes along the dimension before the rows.
    pub across: [usize; 2],
}

impl RowSpread {
    /// Every unit and plane along the rows.
    fn along_rows(units: usize, planes: usize) -> Self {
        Self {
            rows: [units, planes],
            across: [1, 1],
        }
    }

    /// The units and planes past those `blocks` of rows need, laid along the dimension before.
    fn past_blocks(units: usize, planes: usize, blocks: usize) -> Self {
        let held = |laid: usize, needed: usize| {
            (needed..=laid)
                .find(|count| laid.is_multiple_of(*count))
                .unwrap_or(laid)
        };
        let row_units = held(units, blocks);
        let row_planes = held(planes, blocks.div_ceil(row_units));
        Self {
            rows: [row_units, row_planes],
            across: [units / row_units, planes / row_planes],
        }
    }

    /// Blocks a cube holds along the dimension before the rows.
    fn across_count(&self) -> usize {
        self.across.iter().product()
    }

    /// Blocks a cube holds along the rows.
    fn row_count(&self) -> usize {
        self.rows.iter().product()
    }
}

/// Prepares cube-scope contractions whose units each hold a block in their registers and read both
/// operands from shared memory.
pub struct CubeUnitsPreparer<'a> {
    hw: &'a Hardware,
    specs: &'a ContractSpecs,
    settings: &'a CubeUnitsContractSettings,
}

impl<'a> CubeUnitsPreparer<'a> {
    /// The preparer of `specs` on `hw` at `settings`.
    pub fn new(
        hw: &'a Hardware,
        specs: &'a ContractSpecs,
        settings: &'a CubeUnitsContractSettings,
    ) -> Self {
        Self {
            hw,
            specs,
            settings,
        }
    }

    /// The launch of `stage`, the one the preparer's specs were read from.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when depthwise grouping, the plane width, the cube's units,
    /// its shared memory, the grid limits, or `contract` refuse the launch.
    pub fn prepare(
        &self,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let Self {
            hw,
            specs,
            settings,
        } = *self;
        let plane_width = self.admitted_plane_width()?;
        let space = stage.problem.space();
        let dimensions = specs.dimensions;
        let item = specs.work_item();
        let depth = settings
            .block
            .depth
            .get()
            .min(space.extent(dimensions.k).next_power_of_two());
        let unit = UnitRegistersMatmulMicrokernel::best(
            hw,
            &item,
            &UnitRegistersMatmulMicrokernelSettings {
                depth: NonZeroUsize::new(depth).unwrap_or(NonZeroUsize::MIN),
                ..settings.block
            },
        )?;
        let (units, planes) = (settings.units, settings.planes);
        let block_of = |steps: usize| ContractBlock {
            rows: settings.block.rows.get() * units.along_m.get() * planes.along_m.get(),
            across: 1,
            columns: settings.block.columns.get() * units.along_n.get() * planes.along_n.get(),
            depth: steps * depth,
        };
        // A few rows leave units idle that the output positions before them can use, where the
        // lhs alone varies along those.
        let spread = match specs.across.filter(|_| specs.rhs_across.is_none()) {
            Some(_) => RowSpread::past_blocks(
                units.along_m.get(),
                planes.along_m.get(),
                space
                    .extent(dimensions.m)
                    .div_ceil(settings.block.rows.get()),
            ),
            None => RowSpread::along_rows(units.along_m.get(), planes.along_m.get()),
        };
        let mut leaf = vec![
            (dimensions.m, settings.block.rows.get()),
            (dimensions.n, settings.block.columns.get()),
        ];
        leaf.extend(
            (specs.contracted_dims.iter())
                .map(|&dimension| (dimension, step_along(specs, dimension, depth))),
        );
        let stage_bytes = |steps: usize| {
            let block = block_of(steps);
            MatmulStage::new(
                Space::new(&[
                    (dimensions.m, block.rows),
                    (dimensions.n, block.columns),
                    (dimensions.k, block.depth),
                ]),
                dimensions,
            )
            .bytes(
                hw,
                StagedOperands::Both,
                &item,
                &StageStorage::STRIDED,
                unit.statement().orders,
                MatmulOperands::AS_BOUND,
                item.packings(),
                |_| CopyEngine::Units,
            )
        };
        let budget = hw.shared_memory_budget();
        if stage_bytes(1) > budget {
            return Err(Decline::Unserved {
                why: STAGE_TOO_LARGE,
            });
        }
        let held = UnitStage::new(
            specs,
            space,
            depth,
            settings.stage_step_count.get(),
            |steps| stage_bytes(steps) <= budget,
        );
        let block = block_of(held.steps());
        let is_transposed = specs.inner_lhs == dimensions.m;
        let storage = self.storage(space, &leaf, &held, &block, &spread, is_transposed);
        let partitioning = Partitioning::new(space.clone(), self.levels(&leaf, &held, &spread));

        let microkernel =
            CubeUnitsMatmulMicrokernel::new(unit, (!is_transposed).then_some(dimensions.m));
        let widths = settle_widths(
            hw,
            specs,
            &partitioning,
            units_vectorization(specs, &microkernel, is_transposed),
        );
        let node = MicrokernelNode::Contract(ContractMicrokernel::CubeUnits(Box::new(
            CubeUnitsContractNode {
                microkernel,
                is_transposed,
                epilogue: specs.epilogue,
                bias_dims: specs.bias_dims.clone(),
            },
        )));
        let contracted_cells: usize = specs
            .contracted_dims
            .iter()
            .map(|&dimension| space.extent(dimension))
            .product();
        let shared_memory = stage_bytes(held.steps());

        StageExtractor::new(stage).finalize_stage_meta(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width,
                    shared_memory,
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
                storage,
                operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
                ..StageBlueprintMeta::default()
            },
            |grid, estimate| {
                estimate.staging = Some(cube_staging(
                    &block,
                    contracted_cells,
                    1,
                    &widths,
                    &specs.elements,
                    Pipelining::SINGLE,
                ));
                unit.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }
}

impl CubeUnitsPreparer<'_> {
    /// The width of the planes a launch at the settings lays its cubes in, whatever width the
    /// device runs: no unit asks anything of another but through shared memory, a bias aside.
    fn admitted_plane_width(&self) -> Result<u32, Decline> {
        let Self {
            hw,
            specs,
            settings,
        } = *self;
        let declined = |why| Err(Decline::Unserved { why });
        if specs.is_depthwise {
            return declined(DEPTHWISE_UNSERVED);
        }
        let units = settings.units.count();
        if units * settings.planes.count() > hw.properties.hardware.max_units_per_cube as usize {
            return declined(CUBE_TOO_LARGE);
        }
        let has_bias = specs.epilogue != ContractEpilogue::None;
        if has_bias && hw.plane_size() != Ok(units as u32) {
            return declined(BIAS_OUTSIDE_PLANES);
        }
        Ok(units as u32)
    }

    /// How a stage lays the `block` a cube holds of both operands. Lines across the contraction lie
    /// a step at a time, as global memory holds them: units filling the stage in turn then read
    /// runs of it.
    fn storage(
        &self,
        space: &Space,
        leaf: &[(Dimension, usize)],
        held: &UnitStage,
        block: &ContractBlock,
        spread: &RowSpread,
        is_transposed: bool,
    ) -> StageStorage {
        let Self {
            specs, settings, ..
        } = *self;
        let dimensions = specs.dimensions;
        let edge = |dimension| match is_transposed && specs.contracted_dims.contains(&dimension) {
            true => 1,
            false if dimension == dimensions.m => settings.block.rows.get() * spread.row_count(),
            false if Some(dimension) == specs.across => spread.across_count(),
            false => held.edge(dimension, leaf, block, dimensions),
        };
        StageStorage::Tiled {
            block: space
                .dimensions()
                .map(|dimension| (dimension, edge(dimension)))
                .collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        }
    }

    /// The levels from a unit's step of `leaf` up to the batches, a stage of `held` steps walked
    /// by units and planes laid as `spread`.
    fn levels(
        &self,
        leaf: &[(Dimension, usize)],
        held: &UnitStage,
        spread: &RowSpread,
    ) -> Vec<Level> {
        let Self {
            specs, settings, ..
        } = *self;
        let dimensions = specs.dimensions;
        let has_position_rows = specs.is_flattened && specs.dynamic_dims.contains(&dimensions.m);
        let mut grid = match has_position_rows {
            true => vec![dimensions.m, dimensions.n],
            false => vec![dimensions.n, dimensions.m],
        };
        grid.extend(specs.across);
        let laid = |level: usize, columns: usize| {
            specs
                .across
                .filter(|_| spread.across_count() > 1)
                .map(|across| (across, spread.across[level]))
                .into_iter()
                .chain([(dimensions.m, spread.rows[level]), (dimensions.n, columns)])
                .collect::<Vec<_>>()
        };
        Levels::leaf(leaf)
            .walk(&held.counts)
            .units(&laid(0, settings.units.along_n.get()))
            .planes(&laid(1, settings.planes.along_n.get()))
            .walk_every(&specs.contracted_dims)
            .cubes(&grid)
            .batches(&specs.outer)
            .build()
    }
}

/// The lines `microkernel` reads and writes, whole ones only along the dimension its registers step
/// the operand through.
fn units_vectorization(
    specs: &ContractSpecs,
    microkernel: &CubeUnitsMatmulMicrokernel,
    is_transposed: bool,
) -> Vectorization<MatmulOperand> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(is_transposed, &mut vectorization);
    let out_lines = match is_transposed {
        true => specs.dimensions.m,
        false => specs.dimensions.n,
    };
    if specs.is_phased || specs.inner_out != out_lines {
        vectorization.require(VectorRequirement::Elementwise {
            operand: MatmulOperand::Out,
        });
    }
    vectorization
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows that fill the cube leave the dimension before them to the grid.
    #[test]
    fn rows_that_fill_a_cube_are_not_spread() {
        assert_eq!(
            RowSpread::past_blocks(8, 2, 16),
            RowSpread::along_rows(8, 2)
        );
        assert_eq!(
            RowSpread::past_blocks(8, 2, 40),
            RowSpread::along_rows(8, 2)
        );
    }

    /// Units are taken from the planes first, and only as many as leave the rows whole.
    #[test]
    fn units_past_the_rows_go_to_the_dimension_before() {
        let spread = |rows, across| RowSpread { rows, across };
        assert_eq!(RowSpread::past_blocks(8, 2, 1), spread([1, 1], [8, 2]));
        assert_eq!(RowSpread::past_blocks(8, 2, 3), spread([4, 1], [2, 2]));
        assert_eq!(RowSpread::past_blocks(8, 2, 8), spread([8, 1], [1, 2]));
    }
}
