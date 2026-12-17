//! Pure extraction and preparation helpers for 2-D windowed max pooling stages.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, Levels, Monoid, Partitioning};
use cubek_microkernel::pool::cube::{CubeMaxPoolMicrokernel, CubeMaxPoolMicrokernelSettings};
use cubek_microkernel::pool::{PoolCubeSpace, PoolOperand, PoolWorkItem};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::operand::{ProjectionKind, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::PreparedStage;
use crate::problem::ElementaryProblem;
use crate::settings::{CubeCompositionSettings, ScopeSettings};

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 8, 16];
const DEFAULT_ROWS_PER_PLANE_COUNT: usize = 2;
const DEFAULT_COLS_PER_UNIT_COUNT: usize = 1;
const WINDOW_AXIS_COUNT: usize = 2;
const SINGLE_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 32;
const MULTI_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 4;

const UNSUPPORTED_POOL: &str = "stage does not match a 2-D windowed max pooling reduction";
const ZERO_TILE: &str =
    "cube max pooling requires positive planes, rows per plane, and columns per unit";

/// Extracted dimensions, element type, and operand ids of a 2-D windowed max pooling stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSpecs {
    /// Batch axis dimension.
    pub batch: Dimension,
    /// Output row axis dimension.
    pub output_h: Dimension,
    /// Output column axis dimension.
    pub output_w: Dimension,
    /// Channel axis dimension.
    pub channel: Dimension,
    /// Element type shared by input and output tensors.
    pub element: ElemType,
    /// Primary gathered input operand id.
    pub input_id: TensorId,
    /// Primary output operand id.
    pub out_id: TensorId,
}

impl PoolSpecs {
    /// Structurally extracts a 2-D NHWC windowed max pooling specification from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `Reduce(Max)` node over two tap
    /// axes reading a 2-D windowed NHWC input into an NHWC output of the same element type.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_POOL)?;
        let ElementaryProblem::Reduce {
            algebra: Algebra::Monoid(Monoid::Max),
            dims,
            runtime_k_input: None,
        } = &node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        };
        let ([tap_h, tap_w], [input_id], [out_id]) = (
            dims.as_slice(),
            node.inputs.as_slice(),
            node.outputs.as_slice(),
        ) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        };
        let input = extractor.operand(*input_id, UNSUPPORTED_POOL)?;
        let output = extractor.operand(*out_id, UNSUPPORTED_POOL)?;
        let input_binding = extractor.binding(*input_id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_POOL,
        })?;
        let output_binding = extractor.binding(*out_id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_POOL,
        })?;
        let ProjectionKind::Windowed {
            stride_counts,
            dilation_counts,
            padding_counts,
        } = &input.projection
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        };
        let valid_window = stride_counts.len() == WINDOW_AXIS_COUNT
            && dilation_counts.len() == WINDOW_AXIS_COUNT
            && padding_counts.len() == WINDOW_AXIS_COUNT;
        if !valid_window || input_binding.storage_elem != output_binding.storage_elem {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        }
        let ([batch, output_h, output_w, channel], in_dims) =
            (output.dims.as_slice(), input.dims.as_slice())
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        };
        if in_dims != [*batch, *output_h, *output_w, *tap_h, *tap_w, *channel] {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POOL,
            });
        }
        Ok(Self {
            batch: *batch,
            output_h: *output_h,
            output_w: *output_w,
            channel: *channel,
            element: input_binding.storage_elem,
            input_id: *input_id,
            out_id: *out_id,
        })
    }

    /// Default cube-scope settings matching `CubeMaxPoolRoutine`'s candidate list.
    pub fn default_settings() -> Vec<ScopeSettings> {
        DEFAULT_PLANE_COUNTS
            .into_iter()
            .map(|planes_per_cube_count| {
                ScopeSettings::Cube(CubeCompositionSettings {
                    planes_per_cube_count,
                    rows_per_plane_count: Some(DEFAULT_ROWS_PER_PLANE_COUNT),
                    cols_per_unit_count: Some(DEFAULT_COLS_PER_UNIT_COUNT),
                    ..CubeCompositionSettings::DEFAULT
                })
            })
            .collect()
    }
}

/// Pure launch preparer for 2-D windowed cube max pooling stages.
pub struct PoolPreparer;

impl PoolPreparer {
    /// Prepares `stage` on `hw` under cube `settings`, preserving exact grid, partitioning,
    /// vector width, and estimate semantics.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the tile counts are zero, the microkernel or grid cannot fit on
    /// `hw`, or `contract` is violated.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &PoolSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let planes_per_cube = settings.planes_per_cube_count as usize;
        let rows_per_plane = settings
            .rows_per_plane_count
            .unwrap_or(DEFAULT_ROWS_PER_PLANE_COUNT);
        let cols_per_unit = settings
            .cols_per_unit_count
            .unwrap_or(DEFAULT_COLS_PER_UNIT_COUNT);
        if planes_per_cube == 0 || rows_per_plane == 0 || cols_per_unit == 0 {
            return Err(Decline::Unserved { why: ZERO_TILE });
        }
        let plane_width = hw.dispatch_plane_size() as usize;
        let space = stage.problem.space();
        let channels = space.extent(specs.channel);
        let (unit_cols, unit_channels, channel_block) = unit_split(channels, plane_width);
        let plane_units: Vec<(Dimension, usize)> =
            [(specs.output_w, unit_cols), (specs.channel, unit_channels)]
                .into_iter()
                .filter(|&(_, count)| count > 1)
                .collect();
        let levels = Levels::leaf(&[
            (specs.output_w, cols_per_unit),
            (specs.channel, channel_block),
            (specs.output_h, rows_per_plane),
        ])
        .units(&plane_units)
        .planes(&[(specs.output_h, planes_per_cube)])
        .walk_every(&[specs.channel])
        .cubes(&[specs.output_w, specs.output_h])
        .batches(&[specs.batch])
        .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let leaf = partitioning.leaf();
        let item = PoolWorkItem {
            output_count: leaf.extent(specs.output_h)
                * leaf.extent(specs.output_w)
                * leaf.extent(specs.channel),
        };
        let microkernel = CubeMaxPoolMicrokernel::best(hw, &item, &CubeMaxPoolMicrokernelSettings)?;
        let cube_space = PoolCubeSpace {
            channel_count: leaf.extent(specs.channel),
        };
        let extractor = StageExtractor::new(stage);
        let width = settled_width(
            hw,
            extractor,
            specs,
            &microkernel,
            &cube_space,
            &partitioning,
        );
        let cube = CubeResources {
            plane_width: plane_width as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, &partitioning, cube)?;
        let element_count = space
            .extent(specs.batch)
            .saturating_mul(space.extent(specs.output_h))
            .saturating_mul(space.extent(specs.output_w))
            .saturating_mul(channels);
        let output_shape = StageSinkCheck::row_major(
            Scope::Cube,
            width,
            element_count,
            specs.element.size().max(1),
            false,
        )
        .validate(hw, &grid, contract)?;
        let mut estimate = KernelEstimate::from(&grid);
        microkernel.estimate(&item, &cube_space, grid.planes(), &mut estimate);
        let blueprint = CompositionBlueprint::single(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeMaxPool(microkernel)),
        );
        Ok(PreparedStage {
            blueprint,
            grid,
            output_shape,
            workspace_bytes: extractor.workspace_bytes(),
            estimate: Some(estimate),
        })
    }
}

fn settled_width(
    hw: &Hardware,
    extractor: StageExtractor<'_>,
    specs: &PoolSpecs,
    microkernel: &CubeMaxPoolMicrokernel,
    cube_space: &PoolCubeSpace,
    partitioning: &Partitioning,
) -> usize {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(cube_space, &mut vectorization);
    let elem_bytes = specs.element.size().max(1);
    for (operand, id) in [
        (PoolOperand::Input, specs.input_id),
        (PoolOperand::Output, specs.out_id),
    ] {
        require_optional_binding(&mut vectorization, operand, &extractor, id, elem_bytes);
        require_overhang_elementwise(&mut vectorization, operand, partitioning, specs.channel);
    }
    vectorization.width(PoolOperand::Input, |_| hw.vector_ceiling(specs.element))
}

fn require_optional_binding(
    vectorization: &mut Vectorization<PoolOperand>,
    operand: PoolOperand,
    extractor: &StageExtractor<'_>,
    id: TensorId,
    elem_bytes: usize,
) {
    if let Some(binding) = extractor.binding(id) {
        StageExtractor::apply_single_binding_alignment(vectorization, operand, binding, elem_bytes);
    }
}

fn require_overhang_elementwise(
    vectorization: &mut Vectorization<PoolOperand>,
    operand: PoolOperand,
    partitioning: &Partitioning,
    channel: Dimension,
) {
    if partitioning.overhangs(channel) {
        vectorization.require(VectorRequirement::Elementwise { operand });
    }
}

fn unit_split(channels: usize, units: usize) -> (usize, usize, usize) {
    if units == 1 {
        return (
            1,
            1,
            divisor_at_most(channels, SINGLE_UNIT_MAX_CHANNEL_BLOCK_COUNT),
        );
    }
    let channel_block = divisor_at_most(channels, MULTI_UNIT_MAX_CHANNEL_BLOCK_COUNT);
    let unit_channels = gcd(units, channels / channel_block);
    (units / unit_channels, unit_channels, channel_block)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}
