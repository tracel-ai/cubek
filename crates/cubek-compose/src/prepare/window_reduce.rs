//! Pure extraction and preparation helpers for 2-D windowed reduction stages over any [`Monoid`].

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, Levels, Monoid, Partitioning};
use cubek_microkernel::window_reduce::cube::{
    CubeWindowReduceMicrokernel, CubeWindowReduceMicrokernelSettings,
};
use cubek_microkernel::window_reduce::{
    WindowReduceCubeSpace, WindowReduceOperand, WindowReduceWorkItem,
};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::Microkernel;
use cubek_std::operand::{ProjectionKind, TensorId, WindowDirection};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::ElementaryProblem;
use crate::settings::CubeCompositionSettings;

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 8, 16];
const DEFAULT_ROWS_PER_PLANE_COUNT: usize = 2;
const DEFAULT_COLS_PER_UNIT_COUNT: usize = 1;
const WINDOW_AXIS_COUNT: usize = 2;
const SINGLE_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 32;
const MULTI_UNIT_MAX_CHANNEL_BLOCK_COUNT: usize = 4;

const UNSUPPORTED_WINDOW_REDUCE: &str =
    "stage does not match a 2-D gathered-window monoid reduction";
const ZERO_TILE: &str =
    "cube windowed reduction requires positive planes, rows per plane, and columns per unit";

/// Extracted dimensions, monoid, element type, and operand ids of a 2-D gathered-window reduction
/// stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowReduceSpecs {
    /// Associative monoid combining taps within each window.
    pub monoid: Monoid,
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

impl WindowReduceSpecs {
    /// Structurally extracts a 2-D NHWC gathered-window reduction specification from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `Reduce(Algebra::Monoid(_))` node
    /// over two tap axes reading a 2-D windowed NHWC input into an NHWC output of the same element
    /// type.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_WINDOW_REDUCE)?;
        let ElementaryProblem::Reduce {
            algebra: Algebra::Monoid(monoid),
            dims,
            runtime_k_input: None,
        } = &node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        };
        let ([tap_h, tap_w], [input_id], [out_id]) = (
            dims.as_slice(),
            node.inputs.as_slice(),
            node.outputs.as_slice(),
        ) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        };
        let input_op = extractor.extract_operand(*input_id, UNSUPPORTED_WINDOW_REDUCE)?;
        let output_op = extractor.extract_operand(*out_id, UNSUPPORTED_WINDOW_REDUCE)?;
        let input = input_op.spec;
        let output = output_op.spec;
        let input_binding = input_op.binding_or(UNSUPPORTED_WINDOW_REDUCE)?;
        let output_binding = output_op.binding_or(UNSUPPORTED_WINDOW_REDUCE)?;
        let ProjectionKind::Windowed {
            stride_counts,
            dilation_counts,
            padding_counts,
            direction,
            is_phased,
        } = &input.projection
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        };
        let valid_window = stride_counts.len() == WINDOW_AXIS_COUNT
            && dilation_counts.len() == WINDOW_AXIS_COUNT
            && padding_counts.len() == WINDOW_AXIS_COUNT
            && *direction == WindowDirection::Forward
            && !*is_phased;
        if !valid_window || input_binding.storage_elem != output_binding.storage_elem {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        }
        let ([batch, output_h, output_w, channel], in_dims) =
            (output.dims.as_slice(), input.dims.as_slice())
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        };
        if in_dims != [*batch, *output_h, *output_w, *tap_h, *tap_w, *channel] {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_WINDOW_REDUCE,
            });
        }
        Ok(Self {
            monoid: *monoid,
            batch: *batch,
            output_h: *output_h,
            output_w: *output_w,
            channel: *channel,
            element: input_binding.storage_elem,
            input_id: *input_id,
            out_id: *out_id,
        })
    }

    /// Default cube-scope settings for 2-D windowed reductions.
    pub fn default_settings() -> Vec<CubeCompositionSettings> {
        DEFAULT_PLANE_COUNTS
            .into_iter()
            .map(|planes_per_cube_count| CubeCompositionSettings {
                planes_per_cube_count,
                rows_per_plane_count: Some(DEFAULT_ROWS_PER_PLANE_COUNT),
                cols_per_unit_count: Some(DEFAULT_COLS_PER_UNIT_COUNT),
                ..CubeCompositionSettings::DEFAULT
            })
            .collect()
    }
}

/// Pure launch preparer for 2-D gathered-window cube reductions.
pub struct WindowReducePreparer;

impl WindowReducePreparer {
    /// Prepares `stage` on `hw` under cube `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the tile counts are zero, the microkernel or grid cannot fit on
    /// `hw`, or `contract` is violated.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &WindowReduceSpecs,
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
        let item = WindowReduceWorkItem {
            monoid: specs.monoid,
            output_count: leaf.extent(specs.output_h)
                * leaf.extent(specs.output_w)
                * leaf.extent(specs.channel),
        };
        let microkernel =
            CubeWindowReduceMicrokernel::best(hw, &item, &CubeWindowReduceMicrokernelSettings)?;
        let cube_space = WindowReduceCubeSpace {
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
        let output_element_count = space
            .extent(specs.batch)
            .saturating_mul(space.extent(specs.output_h))
            .saturating_mul(space.extent(specs.output_w))
            .saturating_mul(channels);
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: plane_width as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                output_element_count,
                out_elem_size_bytes: specs.element.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.batch, specs.output_h, specs.output_w],
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeWindow(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            },
        )
    }
}

fn settled_width(
    hw: &Hardware,
    extractor: StageExtractor<'_>,
    specs: &WindowReduceSpecs,
    microkernel: &CubeWindowReduceMicrokernel,
    cube_space: &WindowReduceCubeSpace,
    partitioning: &Partitioning,
) -> usize {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(cube_space, &mut vectorization);
    let elem_bytes = specs.element.size().max(1);
    let overhangs_channel = partitioning.overhangs(specs.channel);
    for (operand, id) in [
        (WindowReduceOperand::Input, specs.input_id),
        (WindowReduceOperand::Output, specs.out_id),
    ] {
        extractor.apply_optional_binding_alignment(&mut vectorization, operand, id, elem_bytes);
        if overhangs_channel {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }
    vectorization.width(WindowReduceOperand::Input, |_| {
        hw.vector_ceiling(specs.element)
    })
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

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_std::devices;
    use cubek_std::operand::{OperandBindingSpec, ProjectionKind};

    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::problem::ProblemComposition;
    use crate::routines::CubeRoutine;
    use crate::settings::CubeCompositionSettings;

    const BATCH: Dimension = Dimension(0);
    const OH: Dimension = Dimension(1);
    const OW: Dimension = Dimension(2);
    const KH: Dimension = Dimension(3);
    const KW: Dimension = Dimension(4);
    const CH: Dimension = Dimension(5);

    #[test]
    fn gathered_window_min_and_sum_prepare_to_cube_window_reduce() {
        let h100 = devices::h100();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let build = |monoid: Monoid, batch: usize, oh: usize, ow: usize| {
            let mut pc = ProblemComposition::new(Space::new(&[
                (BATCH, batch),
                (OH, oh),
                (OW, ow),
                (KH, 3),
                (KW, 3),
                (CH, 32),
            ]));
            let input = pc.input(&[BATCH, OH, OW, KH, KW, CH]);
            pc.set_projection(
                input,
                ProjectionKind::windowed(vec![2, 2], vec![1, 1], vec![1, 1]),
            );
            let out = pc.reduce(input, monoid, &[KH, KW]);
            pc.output(out);
            let bindings = [
                OperandBindingSpec::plain(input, f32_elem),
                OperandBindingSpec::plain(out, f32_elem),
            ];
            ExecutionPlan::plan(&h100, pc, &bindings)
                .expect("window reduce compiles")
                .stages()[0]
                .clone()
        };

        for monoid in [Monoid::Min, Monoid::Sum] {
            let stage = build(monoid, 2, 8, 8);
            assert!(!CubeRoutine::settings(&h100, &stage).is_empty());
            let prepared =
                CubeRoutine::prepare(&h100, &stage, &CubeCompositionSettings::DEFAULT, None, true)
                    .expect("window reduce prepares");
            let Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeWindow(microkernel))) =
                prepared.blueprint.node_at(0)
            else {
                panic!("expected ReduceMicrokernel::CubeWindow");
            };
            assert_eq!(microkernel.monoid(), monoid);
            assert!(prepared.estimate.is_some());
        }

        let small = build(Monoid::Max, 1, 8, 8);
        let large = build(Monoid::Max, 4, 16, 24);
        let p_small = CubeRoutine::prepare(
            &h100,
            &small,
            &CubeCompositionSettings::DEFAULT,
            None,
            false,
        )
        .expect("small window reduce prepares");
        let p_large = CubeRoutine::prepare(
            &h100,
            &large,
            &CubeCompositionSettings::DEFAULT,
            None,
            false,
        )
        .expect("large window reduce prepares");
        assert_eq!(p_small.blueprint, p_large.blueprint);
        assert_ne!(p_small.grid.cubes(), p_large.grid.cubes());
    }
}
