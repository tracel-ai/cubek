//! Pure structural extraction and cube-scope launch preparation for generic pointwise map stages.

use core::num::NonZeroUsize;

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::map::cube::{CubeMapMicrokernel, CubeMapMicrokernelSettings};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapTileOperand, MapWorkItem,
};
use cubek_microkernel::row_store::{OwnerMemory, ROWS, RowStore};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, Microkernel};
use cubek_std::operand::TensorId;
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MapMicrokernel, MicrokernelNode, ProblemNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};
use crate::settings::CubeCompositionSettings;

const UNSUPPORTED_POINTWISE: &str =
    "stage does not match a float row-wise pointwise map program supported by CubeMapMicrokernel";
const NON_FLOAT_ELEMENT: &str = "pointwise map microkernel requires floating-point elements";
const INPUT_ELEMENT_MISMATCH: &str =
    "pointwise map inputs must share a single floating-point storage element";
const OUTPUT_ELEMENT_MISMATCH: &str =
    "plain pointwise map output element must match the input floating-point element";
const EMPTY_ROW_DIM: &str = "pointwise map requires a non-empty innermost dimension";
const TOO_MANY_INPUT_VIEWS: &str = "pointwise map exceeds CubeMapMicrokernel input view capacity";
const TOO_MANY_STEPS: &str = "pointwise map exceeds CubeMapMicrokernel step capacity";
const INVALID_RESTRICT: &str =
    "pointwise map restriction must index an external input role dimension omitted by the output";

/// Extracted geometry, bytecode program, element type, and row storage format of a pointwise map
/// stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapSpecs {
    /// Compiled pointwise bytecode executed over each row run.
    pub program: MapProgram,
    /// Number of independent rows covered by the output.
    pub row_count: usize,
    /// Number of elements along the innermost output row dimension.
    pub dim_count: usize,
    /// Unique restricted role dimensions and their extents, preserved in first-seen order.
    /// Arrival Usage.
    pub restricted_dims: Vec<(Dimension, usize)>,
    /// Floating-point element type shared by all inputs and staged output.
    pub element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

impl MapSpecs {
    /// Structurally extracts and compiles a pointwise `stage` into a [`MapProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single-output float pointwise graph whose
    /// operations, input views, and step count fit [`CubeMapMicrokernel`].
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        if !stage.problem.is_pointwise() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        }
        let extractor = StageExtractor::new(stage);
        let [out_id] = *stage.problem.outputs() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        };
        let out_operand = extractor.extract_operand(out_id, UNSUPPORTED_POINTWISE)?;
        let out = out_operand.spec;
        if out.is_scalar {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        }
        let Some(&width_dim) = out.dims.last() else {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        };
        let space = stage.problem.space();
        let dim_count = space.extent(width_dim);
        let row_count = out.dims[..out.dims.len() - 1]
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));

        let out_binding = out_operand.binding_or(UNSUPPORTED_POINTWISE)?;
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;
        let (element, scalar_id) =
            extract_float_element(stage, &extractor, out_binding.storage_elem)?;
        if store == RowStore::Plain && out_binding.storage_elem != element {
            return Err(Decline::Unserved {
                why: OUTPUT_ELEMENT_MISMATCH,
            });
        }
        let (program, restricted_dims) =
            compile_program(stage, &extractor, &out.dims, out_id, scalar_id, store)?;

        Ok(Self {
            program,
            row_count,
            dim_count,
            restricted_dims,
            element,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Builds the canonical row-wise space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            self.store.rows_dimensions(self.row_count),
            self.restricted_dims.clone(),
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for this pointwise map.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> MapWorkItem {
        let operand_count = self.program.distinct_operand_count();
        let lane_count = RowStorePreparer::widest_row_lane_count(
            hw,
            stage,
            self.element,
            MapTileOperand::Out,
            MapTileOperand::along_run(operand_count, self.dim_count),
        );
        MapWorkItem {
            program: self.program,
            element: self.element,
            dim_count: self.dim_count,
            store: self.store,
            lane_count,
        }
    }

    /// Settles the vector width against `vectorize`, stage binding alignments, and overhang masks.
    pub fn settled_width(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        partitioning: &Partitioning,
        vectorize: impl FnOnce(&mut Vectorization<MapTileOperand>),
    ) -> usize {
        let count = self.program.distinct_operand_count();
        let mut operands = [MapTileOperand::Out; MAX_MAP_INPUT_COUNT + 1];
        for idx in 0..count {
            operands[idx + 1] = MapTileOperand::Input(idx as u8);
        }
        RowStorePreparer::settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            &operands[..=count],
            vectorize,
        )
    }

    /// Computes single-stage global memory traffic for one cube covering `cube_box`.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(ROWS);
        let role_extent = self
            .restricted_dims
            .iter()
            .fold(1usize, |acc, &(_, ext)| acc.saturating_mul(ext));
        let run = cube_box.cells() / rows / role_extent;
        let size = self.element.size();
        let ops = self.program.operation_count();
        let stream = || GlobalStream::new((rows * run * size) as u64, run * size);
        let reads = (0..self.program.input_count).map(|_| stream()).collect();
        RowStorePreparer::cube_staging_plain((ops * rows * run) as f64, reads, vec![stream()])
    }
}

/// Pure cube-scope launch preparer for generic pointwise map stages.
pub struct MapPreparer;

impl MapPreparer {
    /// Prepares a pointwise `stage` on `hw` under cube `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage does not match [`CubeMapMicrokernel`], the row store
    /// declines on `hw`, or the launch grid or `contract` cannot fit.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = MapSpecs::extract(stage)?;
        let item = specs.widest_width(hw, stage);
        let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
        let groups_to_fit = specs.row_count.div_ceil(max_cubes_x).max(1);
        let max_units = hw.properties.hardware.max_units_per_cube as usize;
        let target_units = settings
            .units_per_group_count
            .unwrap_or(CubeMapMicrokernelSettings::DEFAULT.unit_count)
            .get();
        let capped_units = (max_units / groups_to_fit).max(1).min(target_units);
        let mk_settings = CubeMapMicrokernelSettings {
            unit_count: NonZeroUsize::new(capped_units).unwrap_or(NonZeroUsize::MIN),
            line_count: settings
                .lines_per_unit_count
                .unwrap_or(CubeMapMicrokernelSettings::DEFAULT.line_count),
        };
        let microkernel = CubeMapMicrokernel::best(hw, &item, &mk_settings)?;
        let store = specs.store;
        store.runs_on(hw)?;
        let run_elements = microkernel.run_element_count();
        let staged = store.owners_staged(
            hw,
            OwnerMemory {
                staged_elements: run_elements,
                element: specs.element,
                scratch_bytes: 0,
            },
        );
        let groups = (settings.planes_per_cube_count as usize)
            .max(groups_to_fit)
            .min((max_units / microkernel.unit_count().max(1)).max(1))
            .min(staged)
            .max(1);
        let run_box = [
            vec![(ROWS, 1)],
            specs.restricted_dims.clone(),
            store.width_dimensions(run_elements),
        ]
        .concat();
        let levels = Levels::leaf(&run_box)
            .planes(&[(ROWS, groups)])
            .cubes(&[ROWS, store.cut()])
            .build();
        let partitioning = Partitioning::new(specs.work_space(), levels);
        let width = specs.settled_width(hw, stage, &partitioning, |v| {
            microkernel.vectorize(&(), v);
        });
        let settled_item = MapWorkItem {
            lane_count: width,
            ..item
        };
        let cube_box = partitioning.box_of(ComputeScope::Cube);
        let stage_bytes = store.stage_bytes(groups.saturating_mul(run_elements), specs.element);
        let element_count = specs.row_count.saturating_mul(specs.dim_count);
        RowStorePreparer::prepare_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: microkernel.unit_count() as u32,
                    shared_memory: stage_bytes,
                },
                lane_count: width,
                output_element_count: element_count,
                out_elem_size_bytes: specs.out_elem_size_bytes,
                supports_sink: true,
                workspace_layout: None,
            },
            false,
            store,
            MicrokernelNode::Map(MapMicrokernel::Cube {
                microkernel: Box::new(microkernel),
                store,
            }),
            |grid, estimate| {
                estimate.staging = Some(specs.cube_staging(&cube_box));
                microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
            },
        )
    }
}

fn extract_float_element(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    out_elem: ElemType,
) -> Result<(ElemType, Option<TensorId>), Decline> {
    let mut tensor_count = 0usize;
    let mut scalar_id: Option<TensorId> = None;
    let mut shared: Option<ElemType> = None;
    for &id in stage.problem.inputs() {
        classify_map_input(
            extractor,
            id,
            &mut tensor_count,
            &mut scalar_id,
            &mut shared,
        )?;
    }
    let elem = match shared {
        Some(elem) => elem,
        None => RowStorePreparer::require_float(out_elem, NON_FLOAT_ELEMENT)?,
    };
    Ok((elem, scalar_id))
}

fn classify_map_input(
    extractor: &StageExtractor<'_>,
    id: TensorId,
    tensor_count: &mut usize,
    scalar_id: &mut Option<TensorId>,
    shared: &mut Option<ElemType>,
) -> Result<(), Decline> {
    let operand = extractor.extract_operand(id, UNSUPPORTED_POINTWISE)?;
    if operand.spec.is_scalar {
        return match scalar_id.replace(id) {
            Some(_) => Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            }),
            None => Ok(()),
        };
    }
    *tensor_count += 1;
    if *tensor_count > MAX_MAP_INPUT_COUNT {
        return Err(Decline::Unserved {
            why: TOO_MANY_INPUT_VIEWS,
        });
    }
    let binding = operand.binding_or(UNSUPPORTED_POINTWISE)?;
    let elem = RowStorePreparer::require_float(binding.storage_elem, NON_FLOAT_ELEMENT)?;
    if shared.is_some_and(|prev| prev != elem) {
        return Err(Decline::Unserved {
            why: INPUT_ELEMENT_MISMATCH,
        });
    }
    *shared = Some(elem);
    Ok(())
}

struct ProgramCompiler<'a> {
    stage: &'a StagePlan,
    extractor: &'a StageExtractor<'a>,
    out_dims: &'a [Dimension],
    scalar_id: Option<TensorId>,
    store: RowStore,
    used_scalar: bool,
    inputs: [MapInputView; MAX_MAP_INPUT_COUNT],
    input_count: usize,
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    /// Unique restricted role dimensions and their extents, preserved in first-seen order.
    /// Arrival Usage and Membership Usage.
    restricted_dims: Vec<(Dimension, usize)>,
    /// Mapping from graph tensor ids to compiled map operands.
    /// Keyed Usage and Arrival Usage.
    values: Vec<(TensorId, MapOperand)>,
}

impl<'a> ProgramCompiler<'a> {
    fn compile_node(&mut self, node: &ProblemNode) -> Result<(), Decline> {
        let ElementaryProblem::Map(op) = node.problem else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        };
        let [dst_id] = *node.outputs.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        };
        self.extractor
            .operand_with_dims(dst_id, self.out_dims, UNSUPPORTED_POINTWISE)?;
        if let MapOp::Restrict { dim, index } = op {
            return self.compile_restrict(node, dim, index, dst_id);
        }
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_POINTWISE, |id| {
                self.resolve_operand(id)
            })?;
        let step_idx = RowStorePreparer::push_map_step(
            &mut self.steps,
            &mut self.step_count,
            step,
            TOO_MANY_STEPS,
        )?;
        self.values.push((dst_id, MapOperand::Step(step_idx)));
        Ok(())
    }

    fn compile_restrict(
        &mut self,
        node: &ProblemNode,
        dim: Dimension,
        index: usize,
        dst_id: TensorId,
    ) -> Result<(), Decline> {
        let [src_id] = *node.inputs.as_slice() else {
            return Err(Decline::Unserved {
                why: INVALID_RESTRICT,
            });
        };
        let operand_index = self.external_tensor_input_index(src_id)?;
        let src = self
            .extractor
            .extract_operand(src_id, INVALID_RESTRICT)?
            .spec;
        let extent = self.stage.problem.space().extent(dim);
        if self.out_dims.contains(&dim)
            || collides_with_row_store(self.store, dim)
            || !src.dims.contains(&dim)
            || index >= extent
            || !src
                .dims
                .iter()
                .copied()
                .filter(|&d| d != dim)
                .eq(self.out_dims.iter().copied())
        {
            return Err(Decline::Unserved {
                why: INVALID_RESTRICT,
            });
        }
        if !self.restricted_dims.iter().any(|&(d, _)| d == dim) {
            self.restricted_dims.push((dim, extent));
        }
        let view_idx = self.register_view(MapInputView {
            operand_index,
            restricted_dim: Some((dim, index)),
        })?;
        self.values.push((dst_id, MapOperand::Input(view_idx)));
        Ok(())
    }

    fn resolve_operand(&mut self, id: TensorId) -> Result<MapOperand, Decline> {
        if let Ok(operand) =
            RowStorePreparer::lookup_map_operand(&self.values, id, UNSUPPORTED_POINTWISE)
        {
            return Ok(operand);
        }
        if self.scalar_id == Some(id) {
            self.used_scalar = true;
            return Ok(MapOperand::Scalar0);
        }
        let operand_index = self.external_tensor_input_index(id)?;
        self.extractor
            .operand_with_dims(id, self.out_dims, UNSUPPORTED_POINTWISE)?;
        let view_idx = self.register_view(MapInputView {
            operand_index,
            restricted_dim: None,
        })?;
        let operand = MapOperand::Input(view_idx);
        self.values.push((id, operand));
        Ok(operand)
    }

    fn external_tensor_input_index(&self, id: TensorId) -> Result<u8, Decline> {
        self.stage
            .problem
            .inputs()
            .iter()
            .copied()
            .filter(|&candidate| self.scalar_id != Some(candidate))
            .position(|candidate| candidate == id)
            .and_then(|index| u8::try_from(index).ok())
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            })
    }

    fn register_view(&mut self, view: MapInputView) -> Result<u8, Decline> {
        if let Some(existing) = self.inputs[..self.input_count]
            .iter()
            .position(|&entry| entry == view)
        {
            return Ok(existing as u8);
        }
        if self.input_count >= MAX_MAP_INPUT_COUNT {
            return Err(Decline::Unserved {
                why: TOO_MANY_INPUT_VIEWS,
            });
        }
        let idx = self.input_count as u8;
        self.inputs[self.input_count] = view;
        self.input_count += 1;
        Ok(idx)
    }
}

fn collides_with_row_store(store: RowStore, dim: Dimension) -> bool {
    store.rows_dimensions(1).iter().any(|&(d, _)| d == dim)
        || store
            .width_dimensions(store.owner_run_step())
            .iter()
            .any(|&(d, _)| d == dim)
}

fn compile_program(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    out_dims: &[Dimension],
    out_id: TensorId,
    scalar_id: Option<TensorId>,
    store: RowStore,
) -> Result<(MapProgram, Vec<(Dimension, usize)>), Decline> {
    let mut compiler = ProgramCompiler {
        stage,
        extractor,
        out_dims,
        scalar_id,
        store,
        used_scalar: false,
        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        input_count: 0,
        steps: [MapStep::UNUSED; MAX_MAP_STEP_COUNT],
        step_count: 0,
        restricted_dims: Vec::new(),
        values: Vec::new(),
    };
    for node in stage.problem.nodes() {
        compiler.compile_node(node)?;
    }
    let target = compiler.resolve_operand(out_id)?;
    let program = RowStorePreparer::finish_map_program(
        compiler.input_count,
        compiler.inputs,
        compiler.steps,
        compiler.step_count,
        target,
        compiler.used_scalar,
        TOO_MANY_STEPS,
        UNSUPPORTED_POINTWISE,
    )?;
    Ok((program, compiler.restricted_dims))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Space;
    use cubek_microkernel::map::{MapOperand, MapStepOp};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::planning::{MapMicrokernel, MicrokernelNode};
    use crate::problem::{MapOp, ProblemComposition};
    use crate::routines::CubeRoutine;
    use crate::settings::CubeCompositionSettings;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn non_swiglu_multi_op_pointwise_compiles_and_prepares_to_cube_map() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 16), (K, 512)]));
        let a = pc.input(&[M, K]);
        let b = pc.input(&[M, K]);
        let sum = pc.map(MapOp::Add, &[a, b]);
        let act = pc.map(MapOp::Silu, &[sum]);
        let out = pc.map(MapOp::Mul, &[act, b]);
        pc.output(out).dynamic(&[M]);

        let bindings = [
            OperandBindingSpec::plain(a, F16),
            OperandBindingSpec::plain(b, F16),
            OperandBindingSpec::plain(out, F16),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("multi-op map compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];
        assert!(stage.problem.is_pointwise());

        assert!(!CubeRoutine::settings(&h100, stage).is_empty());
        let prepared =
            CubeRoutine::prepare(&h100, stage, &CubeCompositionSettings::DEFAULT, None, true)
                .expect("multi-op map prepares");

        let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, store })) =
            prepared.blueprint.node_at(0)
        else {
            panic!("expected MapMicrokernel::Cube");
        };
        assert_eq!(*store, RowStore::Plain);
        let program = microkernel.program();
        assert_eq!(program.input_count, 2);
        assert_eq!(program.distinct_operand_count(), 2);
        assert_eq!(program.step_count, 3);
        assert_eq!(program.steps[0].op, MapStepOp::Add);
        assert_eq!(program.steps[1].op, MapStepOp::Silu);
        assert_eq!(program.steps[2].op, MapStepOp::Mul);
        assert_eq!(program.steps[2].lhs, MapOperand::Step(1));
        assert_eq!(program.steps[2].rhs, MapOperand::Input(1));
        assert_eq!(program.output_step_index, 2);
        assert!(
            prepared
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );
    }

    #[test]
    fn relu_mul_pointwise_prepares_to_cube_map() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 256)]));
        let x = pc.input(&[M, K]);
        let y = pc.input(&[M, K]);
        let out = pc.map(MapOp::ReluMul, &[x, y]);
        pc.output(out).dynamic(&[M]);

        let bindings = [
            OperandBindingSpec::plain(x, F32),
            OperandBindingSpec::plain(y, F32),
            OperandBindingSpec::plain(out, F32),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("relu_mul compiles");
        let stage = &plan.stages()[0];
        let prepared =
            CubeRoutine::prepare(&h100, stage, &CubeCompositionSettings::DEFAULT, None, true)
                .expect("relu_mul prepares");
        let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, .. })) =
            prepared.blueprint.node_at(0)
        else {
            panic!("expected MapMicrokernel::Cube");
        };
        assert_eq!(microkernel.program().step_count, 1);
        assert_eq!(microkernel.program().steps[0].op, MapStepOp::ReluMul);
    }

    #[test]
    fn restricted_gated_pointwise_prepares_on_cube_and_declines_encoded_without_planes() {
        use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
        use cubek_std::matmul_dimensions::S;
        use cubek_std::operand::TensorId;

        let build = |rows: usize, dim: usize| {
            let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (S, 2), (K, dim)]));
            let input = pc.input(&[M, S, K]);
            let gate = pc.restrict(input, S, 0);
            let up = pc.restrict(input, S, 1);
            let silu = pc.map(MapOp::Silu, &[gate]);
            let out = pc.map(MapOp::Mul, &[silu, up]);
            pc.output(out).dynamic(&[M]);
            pc
        };
        let bindings = |out_scheme: QuantScheme| {
            let out_elem = match out_scheme.store == QuantStore::Native {
                true => F16,
                false => ElemType::UInt(cubecl::ir::UIntKind::U32),
            };
            [
                OperandBindingSpec::plain(TensorId::new(0), F16),
                OperandBindingSpec::stored(TensorId::new(4), out_elem, out_scheme),
            ]
        };

        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let h100 = devices::h100();
        let plan = ExecutionPlan::plan(&h100, build(8, 512), &bindings(plain))
            .expect("restricted gated map compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];
        assert!(stage.problem.is_pointwise());

        assert!(!CubeRoutine::settings(&h100, stage).is_empty());
        let prepared =
            CubeRoutine::prepare(&h100, stage, &CubeCompositionSettings::DEFAULT, None, true)
                .expect("cube restricted map prepares");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::Cube {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            prepared
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );

        let no_sub = devices::wgpu_no_subgroups();
        let scaled = QuantScheme::fp8_per_row();
        let stage_scaled = ExecutionPlan::plan(&no_sub, build(8, 512), &bindings(scaled))
            .expect("compiles")
            .stages()[0]
            .clone();
        let err = CubeRoutine::prepare(
            &no_sub,
            &stage_scaled,
            &CubeCompositionSettings::DEFAULT,
            None,
            true,
        )
        .expect_err("encoded map declines without plane ops");
        assert!(!err.is_broken());
    }

    #[test]
    fn plain_output_element_mismatch_declines_unserved() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = pc.input(&[M, K]);
        let out = pc.map(MapOp::Silu, &[x]);
        pc.output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let err = super::MapSpecs::extract(&stage).expect_err("mismatched plain output declines");
        assert!(!err.is_broken());
    }

    #[test]
    fn restricted_dim_colliding_with_row_store_declines_unserved() {
        use cubecl::tile::Dimension;
        use cubek_microkernel::row_store::WIDTH;

        const R: Dimension = Dimension(0);
        const D: Dimension = Dimension(1);
        const H: Dimension = WIDTH;

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (H, 2), (D, 128)]));
        let input = pc.input(&[R, H, D]);
        let gate = pc.restrict(input, H, 0);
        let up = pc.restrict(input, H, 1);
        let out = pc.map(MapOp::Mul, &[gate, up]);
        pc.output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            pc,
            &[
                OperandBindingSpec::plain(input, F16),
                OperandBindingSpec::plain(out, F16),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let err = super::MapSpecs::extract(&stage)
            .expect_err("restricted dim colliding with RowStore WIDTH must decline");
        assert!(!err.is_broken());
    }
}
