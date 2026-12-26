//! Pure extraction and cube-scope launch preparation for 2-D resampled windowed reductions.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::{Compaction, PhysicalAxisMap};
use cubecl::tile::{Dimension, Levels, Monoid, Partitioning, Projection};
use cubek_microkernel::map::procedural::ResampleProperties;
use cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};
use cubek_std::operand::{ProjectionKind, ResampleAxis, ResampleMode, ResampleRational, TensorId};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use crate::planning::{ContractMicrokernel, CubeWindowContractNode, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::ElementaryProblem;
use crate::settings::CubeCompositionSettings;

const UNSTAGED_PLANE_COUNTS: [u32; 3] = [4, 8, 16];
const STAGED_PLANE_COUNTS: [u32; 3] = [4, 1, 2];
const DEFAULT_ROWS_PER_PLANE_COUNT: usize = 2;
const DEFAULT_COLS_PER_UNIT_COUNT: usize = 1;
const SINGLE_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 32;
const MULTI_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 4;

const UNSUPPORTED_RESAMPLED: &str = "stage does not match a 2-D NHWC resampled sum reduction";
const ZERO_TILE: &str = "cube resampled contraction requires positive planes, rows per plane, columns per unit, and channel block";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResampledOperand {
    Input,
    Output,
}

/// Extracted geometry, filter mode, per-axis coordinate maps, and operand ids of a 2-D NHWC
/// resampled sum reduction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResampledReduceSpecs {
    /// Reconstruction filter applied along both spatial axes.
    pub mode: ResampleMode,
    /// Vertical axis rational map and source height.
    pub row: ResampleAxis,
    /// Horizontal axis rational map and source width.
    pub col: ResampleAxis,
    /// Batch dimension.
    pub batch: Dimension,
    /// Output row dimension.
    pub output_h: Dimension,
    /// Output column dimension.
    pub output_w: Dimension,
    /// Vertical tap dimension.
    pub tap_h: Dimension,
    /// Horizontal tap dimension.
    pub tap_w: Dimension,
    /// Channel dimension.
    pub channel: Dimension,
    /// Floating-point element type shared by input and output tensors.
    pub element: ElemType,
    /// Primary resampled input operand id.
    pub input_id: TensorId,
    /// Primary output operand id.
    pub out_id: TensorId,
}

impl ResampledReduceSpecs {
    /// Structurally extracts a 2-D NHWC resampled sum reduction specification from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `Reduce(Monoid::Sum)` node over
    /// two tap axes reading a 2-D `ProjectionKind::Resampled` float NHWC input into an NHWC output
    /// of the same element type.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_RESAMPLED)?;
        let ElementaryProblem::Reduce {
            algebra: Algebra::Monoid(Monoid::Sum),
            dims,
            runtime_k_input: None,
        } = &node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        };
        let ([tap_h, tap_w], [input_id], [out_id]) = (
            dims.as_slice(),
            node.inputs.as_slice(),
            node.outputs.as_slice(),
        ) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        };
        let input_op = extractor.extract_operand(*input_id, UNSUPPORTED_RESAMPLED)?;
        let output_op = extractor.extract_operand(*out_id, UNSUPPORTED_RESAMPLED)?;
        let input = input_op.spec;
        let output = output_op.spec;
        let input_binding = input_op.binding_or(UNSUPPORTED_RESAMPLED)?;
        let output_binding = output_op.binding_or(UNSUPPORTED_RESAMPLED)?;
        let ProjectionKind::Resampled { mode, axes } = &input.projection else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        };
        let [row, col] = *axes.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        };
        let elem = input_binding.storage_elem;
        if elem != output_binding.storage_elem
            || !elem.is_float()
            || row.rational.divisor == 0
            || col.rational.divisor == 0
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        }
        let ([batch, output_h, output_w, channel], in_dims) =
            (output.dims.as_slice(), input.dims.as_slice())
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        };
        if in_dims != [*batch, *output_h, *output_w, *tap_h, *tap_w, *channel] {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        }
        let space = stage.problem.space();
        let props = ResampleProperties::of(*mode);
        if space.extent(*tap_h) != props.tap_count || space.extent(*tap_w) != props.tap_count {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_RESAMPLED,
            });
        }
        Ok(Self {
            mode: *mode,
            row,
            col,
            batch: *batch,
            output_h: *output_h,
            output_w: *output_w,
            tap_h: *tap_h,
            tap_w: *tap_w,
            channel: *channel,
            element: elem,
            input_id: *input_id,
            out_id: *out_id,
        })
    }

    /// Default cube-scope settings for 2-D resampled windowed contractions (both unstaged and
    /// staged variants).
    pub fn default_settings() -> Vec<CubeCompositionSettings> {
        [(UNSTAGED_PLANE_COUNTS, false), (STAGED_PLANE_COUNTS, true)]
            .into_iter()
            .flat_map(|(counts, stage_input)| {
                counts
                    .into_iter()
                    .map(move |planes_per_cube_count| CubeCompositionSettings {
                        planes_per_cube_count,
                        rows_per_plane_count: Some(DEFAULT_ROWS_PER_PLANE_COUNT),
                        cols_per_unit_count: Some(DEFAULT_COLS_PER_UNIT_COUNT),
                        stage_input,
                        ..CubeCompositionSettings::DEFAULT
                    })
            })
            .collect()
    }
}

/// Pure cube-scope launch preparer lowering 2-D resampled reductions into
/// [`CubeWindowContractNode`].
pub struct ResampledReducePreparer;

impl ResampledReducePreparer {
    /// Prepares `stage` on `hw` under cube `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when tile counts are zero,
    /// [`Decline::SharedMemoryPastDevice`] when `settings.stage_input` exceeds `hw`'s shared-memory
    /// budget, or [`Decline`] when the launch grid or `contract` cannot fit on `hw`.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &ResampledReduceSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let planes_per_cube = settings.planes_per_cube_count as usize;
        let rows_per_plane = settings
            .rows_per_plane_count
            .unwrap_or(DEFAULT_ROWS_PER_PLANE_COUNT);
        let cols_per_unit = settings
            .cols_per_unit_count
            .unwrap_or(DEFAULT_COLS_PER_UNIT_COUNT);
        if planes_per_cube == 0
            || rows_per_plane == 0
            || cols_per_unit == 0
            || settings.channel_block_count == Some(0)
        {
            return Err(Decline::Unserved { why: ZERO_TILE });
        }
        let plane_width = hw.dispatch_plane_size() as usize;
        let space = stage.problem.space();
        let channels = space.extent(specs.channel);
        let (unit_cols, unit_channels, channel_block) =
            unit_split(channels, plane_width, settings.channel_block_count);
        let (plane_units_buf, plane_units_len) = match (unit_cols > 1, unit_channels > 1) {
            (true, true) => (
                [(specs.output_w, unit_cols), (specs.channel, unit_channels)],
                2,
            ),
            (true, false) => ([(specs.output_w, unit_cols), (specs.channel, 1)], 1),
            (false, true) => ([(specs.channel, unit_channels), (specs.output_w, 1)], 1),
            (false, false) => ([(specs.output_w, 1), (specs.channel, 1)], 0),
        };
        let levels = Levels::leaf(&[
            (specs.output_w, cols_per_unit),
            (specs.channel, channel_block),
            (specs.output_h, rows_per_plane),
        ])
        .units(&plane_units_buf[..plane_units_len])
        .planes(&[(specs.output_h, planes_per_cube)])
        .walk_every(&[specs.channel])
        .cubes(&[specs.output_w, specs.output_h])
        .batches(&[specs.batch])
        .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let leaf = partitioning.leaf();
        let leaf_channels = leaf.extent(specs.channel);
        let leaf_outputs =
            leaf.extent(specs.output_h) * leaf.extent(specs.output_w) * leaf_channels;
        let microkernel = PlaneWindowMatmulMicrokernel::for_box(hw, &leaf, specs.channel);
        let extractor = StageExtractor::new(stage);
        let width = settled_width(hw, extractor, specs, leaf_channels, &partitioning);
        let (shared_memory, padded_width_count) = stage_input_budget(
            hw,
            specs,
            settings.stage_input,
            planes_per_cube * rows_per_plane,
            unit_cols * cols_per_unit,
            unit_channels * channel_block,
            channel_block,
            width,
        )?;
        let output_element_count = space
            .extent(specs.batch)
            .saturating_mul(space.extent(specs.output_h))
            .saturating_mul(space.extent(specs.output_w))
            .saturating_mul(channels);
        let node = MicrokernelNode::Contract(ContractMicrokernel::CubeWindow(Box::new(
            CubeWindowContractNode {
                microkernel,
                mode: specs.mode,
                fixed_dims: vec![specs.batch],
                axes: vec![
                    (specs.output_h, specs.tap_h, specs.row.rational),
                    (specs.output_w, specs.tap_w, specs.col.rational),
                ],
                stage_input: settings.stage_input,
                padded_width_count,
            },
        )));
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: plane_width as u32,
                    shared_memory,
                },
                lane_count: width,
                output_element_count,
                out_elem_size_bytes: specs.element.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.batch],
            node,
            |_grid, estimate| {
                estimate.work = Some(UnitWork {
                    instruction: ArithmeticInstruction::Vector,
                    registers: leaf_outputs as u32,
                });
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_input_budget(
    hw: &Hardware,
    specs: &ResampledReduceSpecs,
    stage_input: bool,
    rows_per_cube: usize,
    cols_per_cube: usize,
    channels_per_cube: usize,
    channel_block: usize,
    width: usize,
) -> Result<(usize, Option<usize>), Decline> {
    if !stage_input {
        return Ok((0, None));
    }
    let padded = (channel_block != width
        && channel_block.is_power_of_two()
        && channel_block <= hw.vector_ceiling(specs.element))
    .then_some(channel_block);
    let stage_bytes = stage_window_bytes(
        specs,
        rows_per_cube,
        cols_per_cube,
        channels_per_cube,
        padded.unwrap_or(width),
    );
    let budget = hw.shared_memory_budget();
    if stage_bytes > budget {
        return Err(Decline::SharedMemoryPastDevice {
            bytes: stage_bytes,
            most: budget,
        });
    }
    Ok((stage_bytes, padded))
}

fn settled_width(
    hw: &Hardware,
    extractor: StageExtractor<'_>,
    specs: &ResampledReduceSpecs,
    leaf_channels: usize,
    partitioning: &Partitioning,
) -> usize {
    let mut vectorization = Vectorization::new();
    vectorization.require(VectorRequirement::Access {
        operand: ResampledOperand::Input,
        elements: leaf_channels,
    });
    vectorization.require(VectorRequirement::Access {
        operand: ResampledOperand::Output,
        elements: leaf_channels,
    });
    vectorization.require(VectorRequirement::Together {
        operand: ResampledOperand::Input,
        with: ResampledOperand::Output,
    });
    let elem_bytes = specs.element.size().max(1);
    let overhangs_channel = partitioning.overhangs(specs.channel);
    for (operand, id) in [
        (ResampledOperand::Input, specs.input_id),
        (ResampledOperand::Output, specs.out_id),
    ] {
        extractor.apply_optional_binding_alignment(&mut vectorization, operand, id, elem_bytes);
        if overhangs_channel {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }
    vectorization.width(ResampledOperand::Input, |_| {
        hw.vector_ceiling(specs.element)
    })
}

fn stage_window_bytes(
    specs: &ResampledReduceSpecs,
    rows_per_cube: usize,
    cols_per_cube: usize,
    channels_per_cube: usize,
    vector_size: usize,
) -> usize {
    let props = ResampleProperties::of(specs.mode);
    let taps = props.tap_count;
    let radius = props.radius_count();
    let projection = Projection::new(
        &[
            specs.batch,
            specs.output_h,
            specs.output_w,
            specs.tap_h,
            specs.tap_w,
            specs.channel,
        ],
        &[
            PhysicalAxisMap::of(specs.batch),
            tap_axis_map(specs.row.rational, specs.output_h, specs.tap_h, radius),
            tap_axis_map(specs.col.rational, specs.output_w, specs.tap_w, radius),
            PhysicalAxisMap::of(specs.channel),
        ],
    );
    let extent_of = |dimension| match dimension {
        d if d == specs.batch => 1,
        d if d == specs.output_h => rows_per_cube,
        d if d == specs.output_w => cols_per_cube,
        d if d == specs.tap_h || d == specs.tap_w => taps,
        d if d == specs.channel => channels_per_cube,
        other => {
            panic!("stage_window_bytes: {other:?} is not a dimension of the resampled space")
        }
    };
    Compaction::new(&projection, vector_size, extent_of).cells_in_lines_of(vector_size)
        * vector_size
        * specs.element.size().max(1)
}

fn tap_axis_map(
    rational: ResampleRational,
    output: Dimension,
    tap: Dimension,
    radius: usize,
) -> PhysicalAxisMap {
    let moving = [(output, rational.scale), (tap, rational.divisor)];
    let terms: &[(Dimension, usize)] = match rational.scale == 0 {
        true => &moving[1..],
        false => &moving,
    };
    let offset = rational.offset - (radius * rational.divisor) as isize;
    PhysicalAxisMap::affine(terms)
        .shifted(offset)
        .over(rational.divisor)
}

fn unit_split(channels: usize, units: usize, block: Option<usize>) -> (usize, usize, usize) {
    if units == 1 {
        return (
            1,
            1,
            block.unwrap_or_else(|| divisor_at_most(channels, SINGLE_UNIT_MAX_CHANNEL_BLOCK_COUNT)),
        );
    }
    let channel_block =
        block.unwrap_or_else(|| divisor_at_most(channels, MULTI_UNIT_MAX_CHANNEL_BLOCK_COUNT));
    let unit_channels = gcd(units, channels.div_ceil(channel_block));
    (units / unit_channels, unit_channels, channel_block)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::prepared::PreparedLaunch;
    use crate::problem::{Composable, CompositionRecorder};
    use crate::settings::ScopeSettings;
    use cubecl::ir::FloatKind;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_std::devices;
    use cubek_std::tensor::Placement;

    const BATCH: Dimension = Dimension(0);
    const OH: Dimension = Dimension(1);
    const OW: Dimension = Dimension(2);
    const TH: Dimension = Dimension(3);
    const TW: Dimension = Dimension(4);
    const CH: Dimension = Dimension(5);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    struct ResampledFixture {
        batch: usize,
        in_hw: [usize; 2],
        out_hw: [usize; 2],
        channels: usize,
        mode: ResampleMode,
        row: ResampleRational,
        col: ResampleRational,
    }

    impl Composable for ResampledFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let taps = ResampleProperties::of(self.mode).tap_count;
            recorder.dims(&[
                (BATCH, self.batch),
                (OH, self.out_hw[0]),
                (OW, self.out_hw[1]),
                (TH, taps),
                (TW, taps),
                (CH, self.channels),
            ]);
            let input = recorder.input(&[BATCH, OH, OW, TH, TW, CH]);
            recorder.set_resampled_projection(
                input,
                self.mode,
                &[
                    ResampleAxis {
                        rational: self.row,
                        source_extent_count: self.in_hw[0],
                    },
                    ResampleAxis {
                        rational: self.col,
                        source_extent_count: self.in_hw[1],
                    },
                ],
            );
            let out = recorder.reduce(input, Monoid::Sum, &[TH, TW]);
            recorder.output(out).dynamic(&[BATCH]);
            let alignment = ElemAlignment::dense_rows(self.channels);
            recorder.bind_placed(
                input,
                F32,
                Placement {
                    elem_alignment: alignment,
                    start_bytes: 0,
                },
            );
            recorder.bind_placed(
                out,
                F32,
                Placement {
                    elem_alignment: alignment,
                    start_bytes: 0,
                },
            );
        }
    }

    #[test]
    fn unit_split_covers_plane_and_supports_padded_channel_blocks() {
        for units in [1, 8, 16, 32, 64] {
            for channels in [1, 2, 3, 4, 8, 16, 32] {
                let (unit_cols, unit_channels, _) = unit_split(channels, units, None);
                assert_eq!(unit_cols * unit_channels, units);
            }
        }
        assert_eq!(unit_split(3, 32, None), (32, 1, 3));
        assert_eq!(unit_split(3, 32, Some(4)), (32, 1, 4));
        assert_eq!(unit_split(6, 32, Some(4)), (16, 2, 4));
    }

    #[test]
    fn resampled_prepares_dynamic_batch_and_padded_stage_width() {
        let hw = devices::h100();
        let make = |batch| ResampledFixture {
            batch,
            in_hw: [8, 9],
            out_hw: [13, 15],
            channels: 3,
            mode: ResampleMode::Bilinear,
            row: ResampleRational {
                scale: 8,
                offset: -5,
                divisor: 13,
            },
            col: ResampleRational {
                scale: 3,
                offset: -2,
                divisor: 5,
            },
        };
        let settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 4,
            rows_per_plane_count: Some(2),
            cols_per_unit_count: Some(1),
            channel_block_count: Some(4),
            stage_input: true,
            ..CubeCompositionSettings::DEFAULT
        });
        let p1 = PreparedLaunch::prepare_composable(&hw, &make(1), &settings)
            .expect("batch=1 staged resampled prepares");
        let p4 = PreparedLaunch::prepare_composable(&hw, &make(4), &settings)
            .expect("batch=4 staged resampled prepares");
        assert_eq!(p1.blueprint(), p4.blueprint());
        assert_ne!(p1.grid().cubes(), p4.grid().cubes());
        let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeWindow(node))) =
            p1.blueprint().node_at(0)
        else {
            panic!("expected ContractMicrokernel::CubeWindow");
        };
        assert!(node.stage_input);
        assert_eq!(node.padded_width_count, Some(4));
        assert_eq!(p1.width(), 1);
    }

    #[test]
    fn staged_window_past_shared_memory_declines() {
        let hw = devices::m2_pro();
        let steep = ResampledFixture {
            batch: 1,
            in_hw: [64, 64],
            out_hw: [2, 2],
            channels: 64,
            mode: ResampleMode::Lanczos3,
            row: ResampleRational {
                scale: 32,
                offset: 31,
                divisor: 2,
            },
            col: ResampleRational {
                scale: 32,
                offset: 31,
                divisor: 2,
            },
        };
        let settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 1,
            rows_per_plane_count: Some(1),
            cols_per_unit_count: Some(1),
            stage_input: true,
            ..CubeCompositionSettings::DEFAULT
        });
        let declined = PreparedLaunch::prepare_composable(&hw, &steep, &settings);
        assert!(
            matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
            "expected SharedMemoryPastDevice, got {declined:?}"
        );
    }

    #[test]
    fn steep_lanczos3_window_fits_inside_48_kib_budget() {
        let mut hw = devices::h100();
        devices::topology(&mut hw).max_shared_memory_size = 48 * 1024;
        let steep = ResampledFixture {
            batch: 1,
            in_hw: [64, 64],
            out_hw: [2, 2],
            channels: 64,
            mode: ResampleMode::Lanczos3,
            row: ResampleRational {
                scale: 32,
                offset: 31,
                divisor: 2,
            },
            col: ResampleRational {
                scale: 32,
                offset: 31,
                divisor: 2,
            },
        };
        let settings = ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 1,
            rows_per_plane_count: Some(1),
            cols_per_unit_count: Some(1),
            stage_input: true,
            ..CubeCompositionSettings::DEFAULT
        });
        let prepared = PreparedLaunch::prepare_composable(&hw, &steep, &settings)
            .expect("64x64 -> 2x2, C=64, Lanczos3, f32 window fits inside 48 KiB");
        assert!(prepared.grid().shared_memory <= 48 * 1024);
    }
}
