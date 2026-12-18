//! Pure structural extraction and scope-indexed launch preparation for generic fused
//! `Map* -> Reduce(Monoid) -> Map*` row-reduction stages.

use core::num::NonZeroUsize;

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Levels, Monoid, Partitioning, Space};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::{
    B, D, R, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
};
use cubek_microkernel::row_store::{OwnerMemory, RowStore};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream, Microkernel};
use cubek_std::operand::{OperandSpec, TensorId};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, ProblemNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::StageExtractor;
use crate::prepare::preparer::PreparedStage;
use crate::prepare::row_store::{RowStoreLaunch, RowStorePreparer};
use crate::problem::{ElementaryProblem, MapOp};
use crate::settings::{CubeCompositionSettings, CubeRowNormMode, PlaneCompositionSettings};

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const NON_FLOAT_ELEMENT: &str = "row-reduce microkernels require floating-point input elements";
const AUX_ELEMENT_MISMATCH: &str =
    "row-reduce auxiliary input element must match the primary input element";
const TOO_MANY_STEPS: &str = "row-reduce stage exceeds MapProgram step capacity";
const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane row reduction requires a plain output store; encoded stores require cube scope";
const ZERO_PLANES: &str = "plane composition requires at least one plane per cube";

const PROLOGUE_INPUT_COUNT: usize = 1;
const SCALAR_POST_INPUT_COUNT: usize = 3;
const EPILOGUE_BASE_INPUT_COUNT: usize = 2;
const EPILOGUE_AUX_INPUT_COUNT: usize = 3;

/// Extracted geometry, compiled `Map -> Reduce -> Map` program, element type, and output storage
/// layout of a fused row-reduction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowReduceSpecs {
    /// Compiled `Map -> Reduce -> Map` bytecode executed on each row.
    pub program: RowReduceProgram,
    /// Number of independent batch entries.
    pub batch_count: usize,
    /// Number of rows per batch entry.
    pub row_count: usize,
    /// Number of elements along the reduced row dimension.
    pub dim_count: usize,
    /// Floating-point element type shared by primary and optional auxiliary inputs.
    pub element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

impl RowReduceSpecs {
    /// Structurally extracts and compiles a fused `Map* -> Reduce(Monoid) -> Map*` `stage` into a
    /// [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a single trailing-dimension monoid
    /// reduction with float inputs, optional auxiliary and scalar inputs, and a supported
    /// [`RowStore`] output scheme.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let reduce = find_unique_monoid_reduce(stage)?;
        let out_id = single_output_id(stage)?;
        let out = extractor.operand(out_id, UNSUPPORTED_ROW_REDUCE)?;
        if out.is_scalar || out.dims.last().copied() != Some(reduce.dim) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        let row_dims = out.dims.as_slice();
        let reduced_dims = &row_dims[..row_dims.len() - 1];
        let reduce_out = extractor.operand(reduce.out_id, UNSUPPORTED_ROW_REDUCE)?;
        if reduce_out.dims != reduced_dims {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }

        let inputs = classify_external_inputs(stage, &extractor, row_dims, reduce.dim)?;
        let element = validate_input_elements(&extractor, inputs.primary.id, inputs.aux)?;
        let out_binding = extractor.binding(out_id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
        let space = stage.problem.space();
        let dim_count = space.extent(reduce.dim);
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;

        let program = compile_row_reduce_program(
            stage,
            &extractor,
            &reduce,
            &inputs,
            row_dims,
            reduced_dims,
            out_id,
        )?;
        let (batch_count, row_count) = split_batch_and_rows(space, reduced_dims);

        Ok(Self {
            program,
            batch_count,
            row_count,
            dim_count,
            element,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Builds the canonical row-reduce space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            vec![(B, self.batch_count)],
            self.store.rows_dimensions(self.row_count),
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for this row reduction.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> RowReduceWorkItem {
        let lane_count = RowStorePreparer::widest_row_lane_count(
            hw,
            stage,
            self.element,
            RowReduceOperand::Input,
            RowReduceOperand::along_run(self.dim_count, self.program.has_aux_input),
        );
        RowReduceWorkItem {
            program: self.program,
            element: self.element,
            dim: self.dim_count,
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
        vectorize: impl FnOnce(&mut Vectorization<RowReduceOperand>),
    ) -> usize {
        RowStorePreparer::settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            RowReduceOperand::active(self.program.has_aux_input),
            vectorize,
        )
    }

    /// Returns total logical output elements across batch, row, and reduced dimensions.
    pub fn element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.row_count)
            .saturating_mul(self.dim_count)
    }

    /// Computes single-stage global memory traffic for one cube covering `rows` rows with
    /// contiguous per-owner run length `run`.
    pub fn cube_staging(&self, rows: usize, run: usize) -> CubeStaging {
        let size = self.element.size();
        let ops = self.program.per_element_operation_count();
        let stream = |elements: usize| GlobalStream::new((elements * size) as u64, run * size);
        let reads = match self.program.has_aux_input {
            true => vec![stream(rows * self.dim_count), stream(self.dim_count)],
            false => vec![stream(rows * self.dim_count)],
        };
        RowStorePreparer::single_stage_cube_staging(
            (ops * rows * self.dim_count) as f64,
            reads,
            vec![stream(rows * self.dim_count)],
        )
    }
}

/// Pure launch preparer for plane, cube, and cube-groups fused row-reduction stages.
pub struct RowReducePreparer;

impl RowReducePreparer {
    /// Prepares a plane-scope fused row-reduction `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `stage` is not a plain-store row reduction, `hw` lacks a committed
    /// plane width, or the launch grid or `contract` cannot fit.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        if settings.planes_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_PLANES });
        }
        let specs = RowReduceSpecs::extract(stage)?;
        if specs.store != RowStore::Plain {
            return Err(Decline::Unserved {
                why: ENCODED_STORE_NEEDS_CUBE,
            });
        }
        let item = specs.widest_width(hw, stage);
        let microkernel =
            PlaneRowReduceMicrokernel::best(hw, &item, &PlaneRowReduceMicrokernelSettings)?;
        let planes = settings.planes_per_cube_count as usize;
        let levels = Levels::leaf(&[(R, 1), (D, specs.dim_count)])
            .launch_planes(
                &[R, B],
                PlaneOrder::new(&[(R, planes)], CubeOrder::RowMajor),
            )
            .build();
        let partitioning = Partitioning::new(specs.work_space(), levels);
        let width = specs.settled_width(hw, stage, &partitioning, |v| {
            microkernel.vectorize(&(), v);
        });
        let settled_item = RowReduceWorkItem {
            lane_count: width,
            ..item
        };
        let rows = partitioning.box_of(ComputeScope::Plane).extent(R) * planes;
        let staging = specs.cube_staging(rows, specs.dim_count);
        RowStorePreparer::finalize(
            hw,
            stage,
            contract,
            RowStoreLaunch {
                scope: Scope::Plane,
                partitioning,
                resources: CubeResources {
                    plane_width: microkernel.lanes() as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                element_count: specs.element_count(),
                out_elem_size_bytes: specs.out_elem_size_bytes,
                include_batch: true,
                store: RowStore::Plain,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(microkernel)),
            |grid, estimate| {
                estimate.staging = Some(staging);
                microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a cube-scope fused row-reduction `stage` on `hw`, dispatching to
    /// [`CubeRowReduceMicrokernel`] or [`CubeGroupsRowReduceMicrokernel`] per `settings.row_norm`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `stage` is not a supported row reduction, the selected microkernel
    /// or row store declines on `hw`, or the launch grid or `contract` cannot fit.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let specs = RowReduceSpecs::extract(stage)?;
        let item = specs.widest_width(hw, stage);
        let target_planes =
            NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
        let plane_mk_settings = CubeRowReduceMicrokernelSettings {
            plane: PlaneRowReduceMicrokernelSettings,
            planes: target_planes,
        };

        match settings.row_norm {
            CubeRowNormMode::Auto => prepare_cube_auto(
                hw,
                stage,
                contract,
                &specs,
                item,
                settings,
                &plane_mk_settings,
            ),
            CubeRowNormMode::Plane => {
                prepare_cube_plane(hw, stage, contract, &specs, item, &plane_mk_settings)
            }
            CubeRowNormMode::Groups => {
                finalize_cube_groups_row_reduce(hw, stage, contract, &specs, item, settings)
            }
        }
    }
}

fn prepare_cube_plane(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    plane_mk_settings: &CubeRowReduceMicrokernelSettings,
) -> Result<PreparedStage, Decline> {
    let microkernel = CubeRowReduceMicrokernel::best(hw, &item, plane_mk_settings)?;
    finalize_cube_row_reduce(hw, stage, contract, specs, item, microkernel)
}

fn prepare_cube_auto(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    settings: &CubeCompositionSettings,
    plane_mk_settings: &CubeRowReduceMicrokernelSettings,
) -> Result<PreparedStage, Decline> {
    if let Ok(microkernel) = CubeRowReduceMicrokernel::best(hw, &item, plane_mk_settings) {
        return finalize_cube_row_reduce(hw, stage, contract, specs, item, microkernel);
    }
    finalize_cube_groups_row_reduce(hw, stage, contract, specs, item, settings)
}

fn finalize_cube_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    microkernel: CubeRowReduceMicrokernel,
) -> Result<PreparedStage, Decline> {
    let store = specs.store;
    store.runs_on(hw)?;
    let plane_box = [
        vec![(R, 1)],
        store.width_dimensions(microkernel.run_element_count()),
    ]
    .concat();
    let levels = Levels::leaf(&plane_box)
        .planes(&[(store.cut(), microkernel.planes())])
        .cubes(&[R])
        .batches(&[B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let stage_bytes = store.stage_bytes(specs.dim_count, specs.element);
    let staging = specs.cube_staging(1, microkernel.run_element_count());
    RowStorePreparer::finalize(
        hw,
        stage,
        contract,
        RowStoreLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lanes() as u32,
                shared_memory: microkernel.shared_memory() + stage_bytes,
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn finalize_cube_groups_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    settings: &CubeCompositionSettings,
) -> Result<PreparedStage, Decline> {
    let mk_settings = CubeGroupsRowReduceMicrokernelSettings {
        units: settings
            .units_per_group_count
            .unwrap_or(CubeGroupsRowReduceMicrokernelSettings::DEFAULT.units),
    };
    let microkernel = CubeGroupsRowReduceMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: specs.dim_count,
            element: specs.element,
            scratch_bytes: microkernel.shared_memory(),
        },
    );
    let max_by_units =
        (hw.properties.hardware.max_units_per_cube as usize / microkernel.units().max(1)).max(1);
    let target_groups =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let groups = target_groups.get().min(max_by_units).min(staged).max(1);
    let row_box = [vec![(R, 1)], store.width_dimensions(specs.dim_count)].concat();
    let levels = Levels::leaf(&row_box)
        .planes(&[(R, groups)])
        .cubes(&[R])
        .batches(&[B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Cube).extent(R);
    let staging = specs.cube_staging(rows, specs.dim_count);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(specs.dim_count), specs.element);
    RowStorePreparer::finalize(
        hw,
        stage,
        contract,
        RowStoreLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.units() as u32,
                shared_memory: groups
                    .saturating_mul(microkernel.shared_memory())
                    .saturating_add(stage_bytes),
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

struct ReduceNodeInfo {
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
}

struct ExternalInputs<'a> {
    primary: &'a OperandSpec,
    aux: Option<&'a OperandSpec>,
    scalar: Option<TensorId>,
}

fn single_output_id(stage: &StagePlan) -> Result<TensorId, Decline> {
    match *stage.problem.outputs() {
        [out_id] => Ok(out_id),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn find_unique_monoid_reduce(stage: &StagePlan) -> Result<ReduceNodeInfo, Decline> {
    let mut found: Option<ReduceNodeInfo> = None;
    for (index, node) in stage.problem.nodes().iter().enumerate() {
        match &node.problem {
            ElementaryProblem::Map(_) => {}
            ElementaryProblem::Reduce {
                algebra: Algebra::Monoid(monoid),
                dims,
                runtime_k_input: None,
            } => record_monoid_reduce(index, *monoid, dims, node, &mut found)?,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCE,
                });
            }
        }
    }
    found.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn record_monoid_reduce(
    index: usize,
    monoid: Monoid,
    dims: &[Dimension],
    node: &ProblemNode,
    found: &mut Option<ReduceNodeInfo>,
) -> Result<(), Decline> {
    let info = parse_monoid_reduce_node(index, monoid, dims, node)?;
    if found.replace(info).is_some() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok(())
}

fn parse_monoid_reduce_node(
    index: usize,
    monoid: Monoid,
    dims: &[Dimension],
    node: &ProblemNode,
) -> Result<ReduceNodeInfo, Decline> {
    let [dim] = *dims else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    let ([in_id], [out_id]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    Ok(ReduceNodeInfo {
        index,
        monoid,
        dim,
        in_id: *in_id,
        out_id: *out_id,
    })
}

fn classify_external_inputs<'a>(
    stage: &'a StagePlan,
    extractor: &StageExtractor<'a>,
    row_dims: &[Dimension],
    reduce_dim: Dimension,
) -> Result<ExternalInputs<'a>, Decline> {
    let mut tensors: Vec<&'a OperandSpec> = Vec::new();
    let mut scalar: Option<TensorId> = None;
    for &id in stage.problem.inputs() {
        let spec = extractor.operand(id, UNSUPPORTED_ROW_REDUCE)?;
        record_external_input(spec, &mut tensors, &mut scalar)?;
    }
    let (primary, aux) = match tensors.as_slice() {
        [primary] => (*primary, None),
        [primary, aux] => (*primary, Some(*aux)),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    if primary.dims != row_dims {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    if let Some(aux_spec) = aux
        && !is_valid_aux_dims(&aux_spec.dims, row_dims, reduce_dim)
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok(ExternalInputs {
        primary,
        aux,
        scalar,
    })
}

fn record_external_input<'a>(
    spec: &'a OperandSpec,
    tensors: &mut Vec<&'a OperandSpec>,
    scalar: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if !spec.is_scalar {
        tensors.push(spec);
        return Ok(());
    }
    if scalar.replace(spec.id).is_some() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok(())
}

fn is_valid_aux_dims(
    aux_dims: &[Dimension],
    row_dims: &[Dimension],
    reduce_dim: Dimension,
) -> bool {
    if aux_dims.last().copied() != Some(reduce_dim) {
        return false;
    }
    aux_dims.iter().all(|dim| row_dims.contains(dim))
}

fn validate_input_elements(
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    aux: Option<&OperandSpec>,
) -> Result<ElemType, Decline> {
    let primary_binding = extractor.binding(primary_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    if !matches!(primary_binding.storage_elem, ElemType::Float(_)) {
        return Err(Decline::Unserved {
            why: NON_FLOAT_ELEMENT,
        });
    }
    if let Some(aux_spec) = aux {
        let aux_binding = extractor.binding(aux_spec.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })?;
        if aux_binding.storage_elem != primary_binding.storage_elem {
            return Err(Decline::Unserved {
                why: AUX_ELEMENT_MISMATCH,
            });
        }
    }
    Ok(primary_binding.storage_elem)
}

fn compile_row_reduce_program(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    reduce: &ReduceNodeInfo,
    inputs: &ExternalInputs<'_>,
    row_dims: &[Dimension],
    reduced_dims: &[Dimension],
    out_id: TensorId,
) -> Result<RowReduceProgram, Decline> {
    let nodes = stage.problem.nodes();
    let prologue = compile_prologue(
        &nodes[..reduce.index],
        extractor,
        inputs.primary.id,
        row_dims,
        reduce.in_id,
    )?;

    let post_nodes = &nodes[reduce.index + 1..];
    let mut scalar_compiler = ScalarPostCompiler::new(reduce.out_id, inputs.scalar, reduce.dim);
    let mut epilogue_nodes: Vec<&ProblemNode> = Vec::new();
    for node in post_nodes {
        let dst = single_map_output(node, extractor)?;
        route_post_node(
            node,
            dst,
            reduced_dims,
            row_dims,
            &mut scalar_compiler,
            &mut epilogue_nodes,
        )?;
    }

    let (epilogue, selected_post_scalar, has_aux_input) = compile_epilogue(
        &epilogue_nodes,
        inputs.primary.id,
        inputs.aux.map(|spec| spec.id),
        &scalar_compiler,
        out_id,
    )?;
    if inputs.aux.is_some() && !has_aux_input {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let (scalar_post, has_scalar_input) = scalar_compiler.finish(selected_post_scalar)?;
    if inputs.scalar.is_some() && !has_scalar_input {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }

    Ok(RowReduceProgram {
        monoid: reduce.monoid,
        prologue,
        scalar_post,
        epilogue,
        has_aux_input,
        has_scalar_input,
    })
}

fn route_post_node<'a>(
    node: &'a ProblemNode,
    dst: &OperandSpec,
    reduced_dims: &[Dimension],
    row_dims: &[Dimension],
    scalar_compiler: &mut ScalarPostCompiler,
    epilogue_nodes: &mut Vec<&'a ProblemNode>,
) -> Result<(), Decline> {
    if dst.dims == reduced_dims {
        return scalar_compiler.compile_node(node, dst.id);
    }
    if dst.dims == row_dims {
        epilogue_nodes.push(node);
        return Ok(());
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn single_map_output<'a>(
    node: &ProblemNode,
    extractor: &StageExtractor<'a>,
) -> Result<&'a OperandSpec, Decline> {
    if !matches!(node.problem, ElementaryProblem::Map(_)) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let [dst_id] = *node.outputs.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    extractor.operand(dst_id, UNSUPPORTED_ROW_REDUCE)
}

fn compile_prologue(
    nodes: &[ProblemNode],
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    row_dims: &[Dimension],
    reduce_in_id: TensorId,
) -> Result<MapProgram, Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(primary_id, MapOperand::Input(0))];

    for node in nodes {
        let dst = single_map_output(node, extractor)?;
        if dst.dims != row_dims {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        let step = compile_map_step(node, |id| lookup_operand(&values, id))?;
        let idx = push_step(&mut steps, &mut step_count, step)?;
        values.push((dst.id, MapOperand::Step(idx)));
    }

    let target = lookup_operand(&values, reduce_in_id)?;
    let output_step = ensure_output_step(&mut steps, &mut step_count, target)?;
    Ok(build_program(
        PROLOGUE_INPUT_COUNT,
        steps,
        step_count,
        output_step,
    ))
}

struct ScalarPostCompiler {
    reduce_out_id: TensorId,
    scalar_id: Option<TensorId>,
    reduce_dim: Dimension,
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    values: Vec<(TensorId, MapOperand)>,
    used_scalar: bool,
}

impl ScalarPostCompiler {
    fn new(reduce_out_id: TensorId, scalar_id: Option<TensorId>, reduce_dim: Dimension) -> Self {
        Self {
            reduce_out_id,
            scalar_id,
            reduce_dim,
            steps: [MapStep::UNUSED; MAX_MAP_STEP_COUNT],
            step_count: 0,
            values: vec![(reduce_out_id, MapOperand::Input(0))],
            used_scalar: false,
        }
    }

    fn contains(&self, id: TensorId) -> bool {
        self.values.iter().any(|&(tid, _)| tid == id)
    }

    fn compile_node(&mut self, node: &ProblemNode, dst_id: TensorId) -> Result<(), Decline> {
        let ElementaryProblem::Map(op) = node.problem else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        let step = match op {
            MapOp::DivExtent { dim } => self.compile_div_extent(dim, &node.inputs)?,
            _ => compile_map_step(node, |id| self.resolve(id))?,
        };
        let idx = push_step(&mut self.steps, &mut self.step_count, step)?;
        self.values.push((dst_id, MapOperand::Step(idx)));
        Ok(())
    }

    fn compile_div_extent(
        &mut self,
        dim: Dimension,
        inputs: &[TensorId],
    ) -> Result<MapStep, Decline> {
        if dim != self.reduce_dim {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        let [lhs_id] = *inputs else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        let lhs = self.resolve(lhs_id)?;
        Ok(MapStep {
            op: MapStepOp::Div,
            lhs,
            rhs: MapOperand::Input(2),
        })
    }

    fn resolve(&mut self, id: TensorId) -> Result<MapOperand, Decline> {
        if let Some(&(_, operand)) = self.values.iter().find(|&&(tid, _)| tid == id) {
            return Ok(operand);
        }
        if self.scalar_id == Some(id) {
            self.used_scalar = true;
            return Ok(MapOperand::Input(1));
        }
        Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })
    }

    fn finish(mut self, target_id: Option<TensorId>) -> Result<(MapProgram, bool), Decline> {
        let id = target_id.unwrap_or(self.reduce_out_id);
        let operand = lookup_operand(&self.values, id)?;
        let output_step = ensure_output_step(&mut self.steps, &mut self.step_count, operand)?;
        let program = build_program(
            SCALAR_POST_INPUT_COUNT,
            self.steps,
            self.step_count,
            output_step,
        );
        Ok((program, self.used_scalar))
    }
}

fn compile_epilogue(
    nodes: &[&ProblemNode],
    primary_id: TensorId,
    aux_id: Option<TensorId>,
    scalar_compiler: &ScalarPostCompiler,
    out_id: TensorId,
) -> Result<(MapProgram, Option<TensorId>, bool), Decline> {
    if nodes.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(primary_id, MapOperand::Input(0))];
    let mut selected_scalar: Option<TensorId> = None;
    let mut used_aux = false;

    for node in nodes {
        let [dst_id] = *node.outputs.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        let step = compile_map_step(node, |id| {
            resolve_epilogue_operand(
                id,
                &values,
                aux_id,
                scalar_compiler,
                &mut selected_scalar,
                &mut used_aux,
            )
        })?;
        let idx = push_step(&mut steps, &mut step_count, step)?;
        values.push((dst_id, MapOperand::Step(idx)));
    }

    let target = lookup_operand(&values, out_id)?;
    let output_step = ensure_output_step(&mut steps, &mut step_count, target)?;
    let input_count = match used_aux {
        true => EPILOGUE_AUX_INPUT_COUNT,
        false => EPILOGUE_BASE_INPUT_COUNT,
    };
    let program = build_program(input_count, steps, step_count, output_step);
    Ok((program, selected_scalar, used_aux))
}

fn resolve_epilogue_operand(
    id: TensorId,
    values: &[(TensorId, MapOperand)],
    aux_id: Option<TensorId>,
    scalar_compiler: &ScalarPostCompiler,
    selected_scalar: &mut Option<TensorId>,
    used_aux: &mut bool,
) -> Result<MapOperand, Decline> {
    if let Some(&(_, operand)) = values.iter().find(|&&(tid, _)| tid == id) {
        return Ok(operand);
    }
    if aux_id == Some(id) {
        *used_aux = true;
        return Ok(MapOperand::Input(2));
    }
    if scalar_compiler.contains(id) {
        return bind_selected_scalar(id, selected_scalar);
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn bind_selected_scalar(
    id: TensorId,
    selected_scalar: &mut Option<TensorId>,
) -> Result<MapOperand, Decline> {
    if let Some(prev) = *selected_scalar {
        return match prev == id {
            true => Ok(MapOperand::Input(1)),
            false => Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            }),
        };
    }
    *selected_scalar = Some(id);
    Ok(MapOperand::Input(1))
}

fn compile_map_step(
    node: &ProblemNode,
    mut resolve: impl FnMut(TensorId) -> Result<MapOperand, Decline>,
) -> Result<MapStep, Decline> {
    let ElementaryProblem::Map(op) = node.problem else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    let step_op = map_step_op(op)?;
    let (lhs, rhs) = match (step_op, node.inputs.as_slice()) {
        (MapStepOp::Zero, []) => (MapOperand::Unused, MapOperand::Unused),
        (MapStepOp::Identity | MapStepOp::Silu | MapStepOp::Exp2, [a]) => {
            (resolve(*a)?, MapOperand::Unused)
        }
        (
            MapStepOp::Add
            | MapStepOp::Sub
            | MapStepOp::Mul
            | MapStepOp::Div
            | MapStepOp::RsqrtEps
            | MapStepOp::ReluMul,
            [a, b],
        ) => (resolve(*a)?, resolve(*b)?),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    Ok(MapStep {
        op: step_op,
        lhs,
        rhs,
    })
}

fn map_step_op(op: MapOp) -> Result<MapStepOp, Decline> {
    match op {
        MapOp::Identity => Ok(MapStepOp::Identity),
        MapOp::Add => Ok(MapStepOp::Add),
        MapOp::Sub => Ok(MapStepOp::Sub),
        MapOp::Mul => Ok(MapStepOp::Mul),
        MapOp::Div => Ok(MapStepOp::Div),
        MapOp::RsqrtEps => Ok(MapStepOp::RsqrtEps),
        MapOp::Silu => Ok(MapStepOp::Silu),
        MapOp::Exp2 => Ok(MapStepOp::Exp2),
        MapOp::ReluMul => Ok(MapStepOp::ReluMul),
        MapOp::Zero => Ok(MapStepOp::Zero),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn lookup_operand(values: &[(TensorId, MapOperand)], id: TensorId) -> Result<MapOperand, Decline> {
    values
        .iter()
        .find(|&&(tid, _)| tid == id)
        .map(|&(_, operand)| operand)
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        })
}

fn push_step(
    steps: &mut [MapStep; MAX_MAP_STEP_COUNT],
    step_count: &mut usize,
    step: MapStep,
) -> Result<u8, Decline> {
    if *step_count >= MAX_MAP_STEP_COUNT {
        return Err(Decline::Unserved {
            why: TOO_MANY_STEPS,
        });
    }
    let idx = *step_count as u8;
    steps[*step_count] = step;
    *step_count += 1;
    Ok(idx)
}

fn ensure_output_step(
    steps: &mut [MapStep; MAX_MAP_STEP_COUNT],
    step_count: &mut usize,
    operand: MapOperand,
) -> Result<u8, Decline> {
    match operand {
        MapOperand::Step(idx) => Ok(idx),
        MapOperand::Input(input_idx) => push_step(
            steps,
            step_count,
            MapStep {
                op: MapStepOp::Identity,
                lhs: MapOperand::Input(input_idx),
                rhs: MapOperand::Unused,
            },
        ),
        MapOperand::Unused => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn build_program(
    input_count: usize,
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    output_step: u8,
) -> MapProgram {
    MapProgram {
        input_count,
        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        step_count,
        steps,
        output_step,
    }
}

fn split_batch_and_rows(space: &Space, leading: &[Dimension]) -> (usize, usize) {
    match leading.split_last() {
        None => (1, 1),
        Some((&row_dim, batch_dims)) => {
            let batch_count = batch_dims
                .iter()
                .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));
            (batch_count, space.extent(row_dim))
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Monoid, Space};
    use cubek_microkernel::map::{MapOperand, MapStepOp};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::sink::SinkContract;

    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::plane::PlaneLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{CubeCompositionSettings, PlaneCompositionSettings, ScopeSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn scaled_rms_norm_stage(
        hw: &cubek_std::Hardware,
        rows: usize,
        dim: usize,
        out_scheme: QuantScheme,
    ) -> crate::planning::StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (K, dim)]));
        let input = pc.input(&[M, K]);
        let weight = pc.input(&[K]);
        let eps = pc.scalar();
        let sq = pc.map(MapOp::Mul, &[input, input]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[input, rsqrt]);
        let out = pc.map(MapOp::Mul, &[norm, weight]);
        pc.output(out).dynamic(&[M]);

        let out_elem = match out_scheme.store == QuantStore::Native {
            true => F16,
            false => ElemType::UInt(cubecl::ir::UIntKind::U32),
        };
        let bindings = [
            OperandBindingSpec::plain(input, F16),
            OperandBindingSpec::plain(weight, F16),
            OperandBindingSpec::stored(out, out_elem, out_scheme),
        ];
        let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("scaled rms norm compiles");
        assert_eq!(plan.stages().len(), 1);
        plan.stages()[0].clone()
    }

    #[test]
    fn scaled_rms_norm_compiles_to_row_reduce_and_prepares_across_scopes() {
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let h100 = devices::h100();
        let stage_a = scaled_rms_norm_stage(&h100, 4, 256, plain);
        let stage_b = scaled_rms_norm_stage(&h100, 32, 256, plain);
        assert!(stage_a.problem.has_reduction());

        let plane_prep = PlaneLaunchPreparer::new();
        let plane_settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        assert!(!plane_prep.prepare_settings(&h100, &stage_a).is_empty());
        let p_a = plane_prep
            .prepare(&h100, &stage_a, &plane_settings, None)
            .expect("plane row reduce prepares");
        let p_b = plane_prep
            .prepare(&h100, &stage_b, &plane_settings, None)
            .expect("plane row reduce prepares");
        assert!(matches!(
            p_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(mk)))
                if mk.program().has_aux_input && mk.program().has_scalar_input
        ));
        assert!(p_a.estimate.as_ref().is_some_and(|e| e.staging.is_some()));
        assert_eq!(p_a.blueprint, p_b.blueprint);

        let tight = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        assert!(
            plane_prep
                .prepare(&h100, &stage_a, &plane_settings, Some(&tight))
                .is_err()
        );

        let cube_prep = CubeLaunchPreparer::new();
        let cube_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let c_h100 = cube_prep
            .prepare(&h100, &stage_a, &cube_settings, None)
            .expect("cube row reduce prepares on h100");
        assert!(matches!(
            c_h100.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            c_h100
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = scaled_rms_norm_stage(&no_sub, 4, 256, plain);
        assert!(
            plane_prep
                .prepare_settings(&no_sub, &stage_no_sub)
                .is_empty()
        );
        let c_floor = cube_prep
            .prepare(&no_sub, &stage_no_sub, &cube_settings, None)
            .expect("cube groups row reduce prepares without subgroups");
        assert!(matches!(
            c_floor.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            c_floor
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );
    }

    #[test]
    fn unscaled_rms_norm_prepares_without_aux_input_across_scopes() {
        let build = |hw: &cubek_std::Hardware| {
            let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 512)]));
            let input = pc.input(&[M, K]);
            let eps = pc.scalar();
            let sq = pc.map(MapOp::Mul, &[input, input]);
            let sum = pc.reduce(sq, Monoid::Sum, &[K]);
            let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
            let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
            let out = pc.map(MapOp::Mul, &[input, rsqrt]);
            pc.output(out).dynamic(&[M]);
            let bindings = [
                OperandBindingSpec::plain(input, F16),
                OperandBindingSpec::plain(out, F16),
            ];
            ExecutionPlan::plan(hw, pc, &bindings)
                .expect("unscaled rms norm compiles")
                .stages()[0]
                .clone()
        };

        let h100 = devices::h100();
        let stage = build(&h100);
        let plane = PlaneLaunchPreparer::new()
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                None,
            )
            .expect("plane unscaled prepares");
        let Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(plane_mk))) =
            plane.blueprint.node_at(0)
        else {
            panic!("expected PlaneRow");
        };
        let prog = plane_mk.program();
        assert_eq!(prog.monoid, Monoid::Sum);
        assert!(!prog.has_aux_input);
        assert!(prog.has_scalar_input);
        assert_eq!(prog.per_element_operation_count(), 3);
        assert_eq!(prog.scalar_post.step_count, 2);
        assert_eq!(prog.scalar_post.steps[0].op, MapStepOp::Div);
        assert_eq!(prog.scalar_post.steps[0].rhs, MapOperand::Input(2));
        assert_eq!(prog.scalar_post.steps[1].op, MapStepOp::RsqrtEps);
        assert_eq!(prog.epilogue.step_count, 1);

        let cube = CubeLaunchPreparer::new()
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect("cube unscaled prepares");
        assert!(matches!(
            cube.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, .. }))
                if !microkernel.program().has_aux_input && microkernel.program().has_scalar_input
        ));

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = build(&no_sub);
        let groups = CubeLaunchPreparer::new()
            .prepare(
                &no_sub,
                &stage_no_sub,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect("cube groups unscaled prepares");
        assert!(matches!(
            groups.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, .. }))
                if !microkernel.program().has_aux_input && microkernel.program().has_scalar_input
        ));
    }

    #[test]
    fn row_max_centering_prepares_across_plane_cube_and_cube_groups() {
        let build = |hw: &cubek_std::Hardware| {
            let mut pc = ProblemComposition::new(Space::new(&[(M, 16), (K, 256)]));
            let x = pc.input(&[M, K]);
            let row_max = pc.reduce(x, Monoid::Max, &[K]);
            let out = pc.map(MapOp::Sub, &[x, row_max]);
            pc.output(out).dynamic(&[M]);
            let bindings = [
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ];
            let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("row max centering compiles");
            assert_eq!(plan.stages().len(), 1);
            plan.stages()[0].clone()
        };

        let h100 = devices::h100();
        let stage = build(&h100);

        let plane = PlaneLaunchPreparer::new()
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                None,
            )
            .expect("plane max centering prepares");
        let Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(plane_mk))) =
            plane.blueprint.node_at(0)
        else {
            panic!("expected PlaneRow");
        };
        let prog = plane_mk.program();
        assert_eq!(prog.monoid, Monoid::Max);
        assert!(!prog.has_aux_input);
        assert!(!prog.has_scalar_input);
        assert_eq!(prog.prologue.steps[0].op, MapStepOp::Identity);
        assert_eq!(prog.scalar_post.steps[0].op, MapStepOp::Identity);
        assert_eq!(prog.epilogue.steps[0].op, MapStepOp::Sub);
        assert_eq!(prog.epilogue.steps[0].lhs, MapOperand::Input(0));
        assert_eq!(prog.epilogue.steps[0].rhs, MapOperand::Input(1));
        assert_eq!(prog.per_element_operation_count(), 2);

        let cube = CubeLaunchPreparer::new()
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect("cube max centering prepares");
        assert!(matches!(
            cube.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, .. }))
                if microkernel.program().monoid == Monoid::Max
                    && !microkernel.program().has_aux_input
                    && !microkernel.program().has_scalar_input
        ));

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = build(&no_sub);
        let groups = CubeLaunchPreparer::new()
            .prepare(
                &no_sub,
                &stage_no_sub,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect("cube groups max centering prepares");
        assert!(matches!(
            groups.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, .. }))
                if microkernel.program().monoid == Monoid::Max
                    && !microkernel.program().has_aux_input
                    && !microkernel.program().has_scalar_input
        ));
    }
}
