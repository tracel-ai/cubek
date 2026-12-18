//! Shared pure extraction and preparation helpers for row-normalization and gated pointwise
//! composition stages.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{BlockExtent, QuantScheme, QuantStore, QuantValue};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
use cubek_microkernel::rms_norm::{B, RmsNormOperand, RmsNormWorkItem};
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::swiglu::{H, R as SWIGLU_R, SwigluOperand, SwigluWorkItem};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate};
use cubek_std::operand::{OperandSpec, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};

const UNSUPPORTED_ROW_REDUCTION: &str =
    "row-reduction launch preparer currently serves RMS normalization stages";
const UNSUPPORTED_POINTWISE: &str =
    "pointwise launch preparer currently serves gated SiLU (SwiGLU) stages";
const NON_FLOAT_ELEMENT: &str = "row microkernels require floating-point input elements";
const WEIGHT_ELEMENT_MISMATCH: &str =
    "RMS normalization weight element must match the input element";
const EMPTY_ROW_DIM: &str = "row microkernels require a non-empty innermost dimension";
const MISSING_EPS_SCALAR: &str = "RMS normalization requires a scalar epsilon input operand";
const INVALID_GATED_ROLE_DIM: &str = "gated SiLU requires a role dimension of extent two";
const UNSUPPORTED_OUTPUT_SCHEME: &str = "row output quantization scheme is not served by RowStore";

/// Extracted dimensions, element type, and row storage format of an RMS normalization stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormSpecs {
    /// Number of independent batch entries.
    pub batch_count: usize,
    /// Number of rows per batch entry.
    pub row_count: usize,
    /// Number of elements along the normalized dimension.
    pub dim_count: usize,
    /// Floating-point input and weight element type.
    pub element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

/// Extracted dimensions, element type, and row storage format of a SwiGLU stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwigluSpecs {
    /// Number of fused `[gate | up]` rows.
    pub row_count: usize,
    /// Number of elements per half (and per output row).
    pub dim_count: usize,
    /// Floating-point input element type.
    pub element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

impl RmsNormSpecs {
    /// Extracts an RMS normalization specification structurally from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match the `Reduce(Add)` + `Map(RsqrtEps)` +
    /// `Map(Mul)` pattern with float input and weight tensors, a scalar epsilon input, and a
    /// supported [`RowStore`] output scheme.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let reduce_dim = find_single_add_reduce_dim(stage)?;
        let eps_id = find_rsqrt_eps_input(stage)?;
        let eps_spec = extractor.operand(eps_id, UNSUPPORTED_ROW_REDUCTION)?;
        if !eps_spec.is_scalar {
            return Err(Decline::Unserved {
                why: MISSING_EPS_SCALAR,
            });
        }
        let has_mul = stage
            .problem
            .nodes()
            .iter()
            .any(|node| matches!(node.problem, ElementaryProblem::Map(MapOp::Mul)));
        if !has_mul {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCTION,
            });
        }

        let [out_id] = stage.problem.outputs() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCTION,
            });
        };
        let out = extractor.operand(*out_id, UNSUPPORTED_ROW_REDUCTION)?;
        if out.dims.last().copied() != Some(reduce_dim) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCTION,
            });
        }

        let mut input: Option<&OperandSpec> = None;
        let mut weight: Option<&OperandSpec> = None;
        for &id in stage.problem.inputs() {
            if id == eps_id {
                continue;
            }
            let spec = extractor.operand(id, UNSUPPORTED_ROW_REDUCTION)?;
            if spec.is_scalar || spec.dims.last().copied() != Some(reduce_dim) {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCTION,
                });
            }
            if input.is_none() && spec.dims == out.dims {
                input = Some(spec);
            } else if weight.is_none() {
                weight = Some(spec);
            } else {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCTION,
                });
            }
        }
        let (Some(input), Some(weight)) = (input, weight) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCTION,
            });
        };
        let input_binding = extractor.binding(input.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCTION,
        })?;
        let weight_binding = extractor.binding(weight.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCTION,
        })?;
        let out_binding = extractor.binding(out.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCTION,
        })?;
        if !matches!(input_binding.storage_elem, ElemType::Float(_)) {
            return Err(Decline::Unserved {
                why: NON_FLOAT_ELEMENT,
            });
        }
        if weight_binding.storage_elem != input_binding.storage_elem {
            return Err(Decline::Unserved {
                why: WEIGHT_ELEMENT_MISMATCH,
            });
        }

        let space = stage.problem.space();
        let dim_count = space.extent(reduce_dim);
        let (batch_count, row_count) =
            split_batch_and_rows(space, &input.dims[..input.dims.len() - 1]);
        let store = row_store_of_scheme(&out_binding.scheme, dim_count)?;

        Ok(Self {
            batch_count,
            row_count,
            dim_count,
            element: input_binding.storage_elem,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Builds the canonical RMS-norm space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            vec![(B, self.batch_count)],
            self.store.rows_dimensions(self.row_count),
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for RMS-norm rows.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> RmsNormWorkItem {
        let lane_count = widest_row_lane_count(
            hw,
            stage,
            self.element,
            RmsNormOperand::Input,
            RmsNormOperand::along_run(self.dim_count),
        );
        RmsNormWorkItem {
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
        vectorize: impl FnOnce(&mut Vectorization<RmsNormOperand>),
    ) -> usize {
        settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            &RmsNormOperand::ALL,
            vectorize,
        )
    }

    /// Returns total logical output elements across batch, row, and normalized axes.
    pub fn element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.row_count)
            .saturating_mul(self.dim_count)
    }

    /// Computes single-stage global memory traffic for one cube covering `rows` rows with
    /// contiguous per-owner run length `run`.
    pub fn cube_staging(&self, rows: usize, run: usize) -> CubeStaging {
        let size = self.element.size();
        let stream = |elements: usize| GlobalStream {
            bytes: (elements * size) as u64,
            run_bytes: run * size,
        };
        single_stage_cube_staging(
            (4 * rows * self.dim_count) as f64,
            vec![stream(rows * self.dim_count), stream(self.dim_count)],
            vec![stream(rows * self.dim_count)],
        )
    }
}

impl SwigluSpecs {
    /// Extracts a gated SiLU (SwiGLU) specification structurally from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `Map(GatedSilu { role_dim })` node
    /// over a float fused tensor whose `role_dim` has extent 2 and whose output uses a supported
    /// [`RowStore`].
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_POINTWISE)?;
        let ElementaryProblem::Map(MapOp::GatedSilu { role_dim }) = node.problem else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        };
        let ([input_id], [out_id]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        };
        let input = extractor.operand(*input_id, UNSUPPORTED_ROW_REDUCTION)?;
        let out = extractor.operand(*out_id, UNSUPPORTED_ROW_REDUCTION)?;
        let space = stage.problem.space();
        if space.extent(role_dim) != 2
            || !input.dims.contains(&role_dim)
            || out.dims.contains(&role_dim)
        {
            return Err(Decline::Unserved {
                why: INVALID_GATED_ROLE_DIM,
            });
        }
        let input_binding = extractor.binding(input.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCTION,
        })?;
        let out_binding = extractor.binding(out.id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCTION,
        })?;
        if !matches!(input_binding.storage_elem, ElemType::Float(_)) {
            return Err(Decline::Unserved {
                why: NON_FLOAT_ELEMENT,
            });
        }
        let Some(&dim) = out.dims.last() else {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        };
        let dim_count = space.extent(dim);
        let row_count = out.dims[..out.dims.len() - 1]
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));
        let store = row_store_of_scheme(&out_binding.scheme, dim_count)?;

        Ok(Self {
            row_count,
            dim_count,
            element: input_binding.storage_elem,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Builds the canonical SwiGLU space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            self.store.rows_dimensions(self.row_count),
            vec![(H, 2)],
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for SwiGLU rows.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> SwigluWorkItem {
        let lane_count = widest_row_lane_count(
            hw,
            stage,
            self.element,
            SwigluOperand::Input,
            SwigluOperand::along_run(self.dim_count),
        );
        SwigluWorkItem {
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
        vectorize: impl FnOnce(&mut Vectorization<SwigluOperand>),
    ) -> usize {
        settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            &SwigluOperand::ALL,
            vectorize,
        )
    }

    /// Computes single-stage global memory traffic for one cube covering `cube_box`.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(SWIGLU_R);
        let run = cube_box.cells() / rows / 2;
        let size = self.element.size();
        let stream = || GlobalStream {
            bytes: (rows * run * size) as u64,
            run_bytes: run * size,
        };
        single_stage_cube_staging(
            (5 * rows * run) as f64,
            vec![stream(), stream()],
            vec![stream()],
        )
    }
}

/// Dispatch geometry passed to [`RowOpPreparer::finalize`].
pub struct RowOpLaunch {
    /// Execution scope hosting the row kernel.
    pub scope: Scope,
    /// Full partitioning before marking runtime-dynamic dimensions.
    pub partitioning: Partitioning,
    /// Cube resource footprint for the launch grid.
    pub resources: CubeResources,
    /// Vector lane count of the row operand.
    pub lane_count: usize,
    /// Total logical output elements.
    pub element_count: usize,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Whether the leading batch axis `B` is dynamic.
    pub include_batch: bool,
    /// Output row storage layout.
    pub store: RowStore,
}

/// Shared finalizer for row-normalization and gated pointwise stages.
pub struct RowOpPreparer;

impl RowOpPreparer {
    /// Marks the runtime-dynamic dimensions on a row-op kernel partitioning.
    pub fn with_dynamic_dims(
        partitioning: &Partitioning,
        include_batch: bool,
        store: RowStore,
    ) -> Partitioning {
        let mut dynamic = Vec::new();
        if include_batch {
            dynamic.push(B);
        }
        dynamic.extend_from_slice(store.dynamic_dimensions());
        StageExtractor::with_dynamic_dims(partitioning, &dynamic)
    }

    /// Builds the launch grid, checks `contract`, populates the estimate, and wraps `node` into a
    /// [`PreparedStage`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    pub fn finalize(
        hw: &Hardware,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        launch: RowOpLaunch,
        node: MicrokernelNode,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let grid = Grid::new(hw, &launch.partitioning, launch.resources)?;
        let output_shape = StageSinkCheck::row_major(
            launch.scope,
            launch.lane_count,
            launch.element_count,
            launch.out_elem_size_bytes,
            true,
        )
        .validate(hw, &grid, contract)?;
        let mut estimate = KernelEstimate::from(&grid);
        estimate_fn(&grid, &mut estimate);
        let kernel_partitioning =
            Self::with_dynamic_dims(&launch.partitioning, launch.include_batch, launch.store);
        let blueprint = CompositionBlueprint::single(launch.scope, kernel_partitioning, node);
        Ok(PreparedStage {
            blueprint,
            grid,
            output_shape,
            workspace_bytes: StageExtractor::new(stage).workspace_bytes(),
            estimate: Some(estimate),
        })
    }
}

fn widest_row_lane_count<O: Copy + Eq>(
    hw: &Hardware,
    stage: &StagePlan,
    element: ElemType,
    operand: O,
    requirements: impl IntoIterator<Item = VectorRequirement<O>>,
) -> usize {
    let mut vectorization = Vectorization::new();
    for requirement in requirements {
        vectorization.require(requirement);
    }
    StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, operand, element);
    vectorization.width(operand, |_| hw.vector_ceiling(element))
}

fn settle_row_width<O: Copy + Eq>(
    hw: &Hardware,
    stage: &StagePlan,
    element: ElemType,
    store: RowStore,
    partitioning: &Partitioning,
    operands: &[O],
    vectorize: impl FnOnce(&mut Vectorization<O>),
) -> usize {
    let primary = operands[0];
    let mut vectorization = Vectorization::new();
    vectorize(&mut vectorization);
    StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, primary, element);
    for &operand in operands {
        if let Some(mask) = store.mask(operand, partitioning) {
            vectorization.require(mask);
        }
    }
    vectorization.width(primary, |_| hw.vector_ceiling(element))
}

fn single_stage_cube_staging(
    operations: f64,
    reads: Vec<GlobalStream>,
    writes: Vec<GlobalStream>,
) -> CubeStaging {
    CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations,
        reads,
        writes,
        stages: 1,
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: 0,
    }
}

fn find_single_add_reduce_dim(stage: &StagePlan) -> Result<Dimension, Decline> {
    let mut found = None;
    for node in stage.problem.nodes() {
        if let ElementaryProblem::Reduce {
            algebra: Algebra::Monoid(Monoid::Sum),
            dims,
            runtime_k_input: None,
        } = &node.problem
        {
            let [dim] = dims.as_slice() else {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCTION,
                });
            };
            if found.replace(*dim).is_some() {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_ROW_REDUCTION,
                });
            }
        }
    }
    found.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCTION,
    })
}

fn find_rsqrt_eps_input(stage: &StagePlan) -> Result<TensorId, Decline> {
    for node in stage.problem.nodes() {
        if node.problem == ElementaryProblem::Map(MapOp::RsqrtEps)
            && let Some(&eps_input) = node.inputs.get(1)
        {
            return Ok(eps_input);
        }
    }
    Err(Decline::Unserved {
        why: MISSING_EPS_SCALAR,
    })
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

fn row_store_of_scheme(scheme: &QuantScheme, dim_count: usize) -> Result<RowStore, Decline> {
    if scheme.levels().next().is_none() && scheme.store == QuantStore::Native {
        return Ok(RowStore::Plain);
    }
    if scheme.store == QuantStore::Native
        && matches!(scheme.value, QuantValue::E4M3 | QuantValue::E5M2)
        && scheme.levels().count() == 1
        && matches!(
            scheme.levels().next().map(|l| l.size.extents[0]),
            Some(BlockExtent::WholeAxis)
        )
    {
        return Ok(RowStore::Scaled);
    }
    RowStore::packed(scheme, dim_count).map_err(|_| Decline::Unserved {
        why: UNSUPPORTED_OUTPUT_SCHEME,
    })
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Monoid, Semiring, Space};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::matmul_dimensions::{K, M, N, S};
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
    use cubek_std::sink::SinkContract;

    use crate::plan::ExecutionPlan;
    use crate::planning::{
        MapMicrokernel, MicrokernelNode, ProblemCompositionParts, ProblemNode, RowNormMicrokernel,
    };
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::plane::PlaneLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::problem::{ElementaryProblem, MapOp, ProblemComposition};
    use crate::settings::{CubeCompositionSettings, PlaneCompositionSettings, ScopeSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn scalar(id: u16) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: Vec::new(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: true,
        }
    }

    fn rms_norm_composition(rows: usize, dim: usize) -> ProblemComposition {
        ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, rows), (K, dim)]),
            operands: vec![
                operand(0, &[M, K]),
                operand(1, &[K]),
                scalar(2),
                operand(3, &[M, K]),
                operand(4, &[M]),
                operand(5, &[M]),
                operand(6, &[M, K]),
                operand(7, &[M, K]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(0)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Monoid(Monoid::Sum),
                        dims: vec![K],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(3)],
                    outputs: vec![TensorId::new(4)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Map(MapOp::RsqrtEps),
                    inputs: vec![TensorId::new(4), TensorId::new(2)],
                    outputs: vec![TensorId::new(5)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(3),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(5)],
                    outputs: vec![TensorId::new(6)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(4),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(6), TensorId::new(1)],
                    outputs: vec![TensorId::new(7)],
                    subspace_dims: vec![M, K],
                },
            ],
            inputs: vec![TensorId::new(0), TensorId::new(1), TensorId::new(2)],
            outputs: vec![TensorId::new(7)],
            dynamic_dims: vec![M],
        })
    }

    fn rms_norm_bindings(out_scheme: QuantScheme) -> [OperandBindingSpec; 3] {
        let out_elem = if out_scheme.store == QuantStore::Native {
            F16
        } else {
            ElemType::UInt(cubecl::ir::UIntKind::U32)
        };
        [
            OperandBindingSpec::plain(TensorId::new(0), F16),
            OperandBindingSpec::plain(TensorId::new(1), F16),
            OperandBindingSpec::stored(TensorId::new(7), out_elem, out_scheme),
        ]
    }

    fn swiglu_composition(rows: usize, dim: usize) -> ProblemComposition {
        ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, rows), (S, 2), (K, dim)]),
            operands: vec![operand(0, &[M, S, K]), operand(1, &[M, K])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::GatedSilu { role_dim: S }),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![M, S, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![M],
        })
    }

    fn swiglu_bindings(out_scheme: QuantScheme) -> [OperandBindingSpec; 2] {
        let out_elem = if out_scheme.store == QuantStore::Native {
            F16
        } else {
            ElemType::UInt(cubecl::ir::UIntKind::U32)
        };
        [
            OperandBindingSpec::plain(TensorId::new(0), F16),
            OperandBindingSpec::stored(TensorId::new(1), out_elem, out_scheme),
        ]
    }

    #[test]
    fn rms_norm_compiles_to_row_reduction_and_prepares_across_scopes() {
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let bindings = rms_norm_bindings(plain);
        let h100 = devices::h100();
        let plan_a = ExecutionPlan::plan(&h100, rms_norm_composition(4, 256), &bindings)
            .expect("rms norm compiles");
        assert_eq!(plan_a.stages().len(), 1);
        let stage_a = &plan_a.stages()[0];
        assert!(stage_a.problem.has_reduction());

        let plan_b = ExecutionPlan::plan(&h100, rms_norm_composition(32, 256), &bindings)
            .expect("rms norm compiles");
        let stage_b = &plan_b.stages()[0];

        let plane_prep = PlaneLaunchPreparer::new();
        let plane_settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        assert!(!plane_prep.prepare_settings(&h100, stage_a).is_empty());
        let p_a = plane_prep
            .prepare(&h100, stage_a, &plane_settings, None)
            .expect("plane rms norm prepares");
        let p_b = plane_prep
            .prepare(&h100, stage_b, &plane_settings, None)
            .expect("plane rms norm prepares");
        assert!(matches!(
            p_a.blueprint.node_at(0),
            Some(MicrokernelNode::RowNorm(RowNormMicrokernel::PlaneRmsNorm(
                _
            )))
        ));
        assert!(p_a.estimate.as_ref().is_some_and(|e| e.staging.is_some()));
        assert_eq!(p_a.blueprint, p_b.blueprint);

        let tight = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        assert!(
            plane_prep
                .prepare(&h100, stage_a, &plane_settings, Some(&tight))
                .is_err()
        );

        let cube_prep = CubeLaunchPreparer::new();
        let cube_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let c_h100 = cube_prep
            .prepare(&h100, stage_a, &cube_settings, None)
            .expect("cube rms norm prepares on h100");
        assert!(matches!(
            c_h100.blueprint.node_at(0),
            Some(MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm {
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
        let stage_no_sub = ExecutionPlan::plan(&no_sub, rms_norm_composition(4, 256), &bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        assert!(
            plane_prep
                .prepare_settings(&no_sub, &stage_no_sub)
                .is_empty()
        );
        let c_floor = cube_prep
            .prepare(&no_sub, &stage_no_sub, &cube_settings, None)
            .expect("cube groups rms norm prepares without subgroups");
        assert!(matches!(
            c_floor.blueprint.node_at(0),
            Some(MicrokernelNode::RowNorm(
                RowNormMicrokernel::CubeGroupsRmsNorm {
                    store: RowStore::Plain,
                    ..
                }
            ))
        ));
        assert!(
            c_floor
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );
    }

    #[test]
    fn swiglu_compiles_to_pointwise_and_prepares_on_cube() {
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let h100 = devices::h100();
        let plan = ExecutionPlan::plan(&h100, swiglu_composition(8, 512), &swiglu_bindings(plain))
            .expect("swiglu compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];
        assert!(stage.problem.is_pointwise());

        let cube_prep = CubeLaunchPreparer::new();
        let cube_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(!cube_prep.prepare_settings(&h100, stage).is_empty());
        let prepared = cube_prep
            .prepare(&h100, stage, &cube_settings, None)
            .expect("cube swiglu prepares");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::CubeSwiglu {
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
        let stage_scaled = ExecutionPlan::plan(
            &no_sub,
            swiglu_composition(8, 512),
            &swiglu_bindings(scaled),
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let err = cube_prep
            .prepare(&no_sub, &stage_scaled, &cube_settings, None)
            .expect_err("encoded swiglu declines without plane ops");
        assert!(!err.is_broken());
    }

    #[test]
    fn gated_swiglu_compiles_with_and_without_amax_reduction() {
        let h100 = devices::h100();
        let build = |with_amax: bool| {
            let mut operands = vec![
                operand(0, &[M, K]),
                operand(1, &[K, S, N]),
                operand(2, &[M, S, N]),
                operand(3, &[M, N]),
            ];
            let mut nodes = vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![K],
                        accum_elem: F32,
                    },
                    inputs: vec![TensorId::new(0), TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M, S, N, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::GatedSilu { role_dim: S }),
                    inputs: vec![TensorId::new(2)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M, S, N],
                },
            ];
            let mut outputs = vec![TensorId::new(3)];
            if with_amax {
                operands.push(scalar(4));
                nodes.push(ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::MaxAbs,
                        dims: vec![M, N],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(3)],
                    outputs: vec![TensorId::new(4)],
                    subspace_dims: vec![M, N],
                });
                outputs.push(TensorId::new(4));
            }
            ProblemComposition::from_parts(ProblemCompositionParts {
                space: Space::new(&[(M, 16), (S, 2), (N, 64), (K, 128)]),
                operands,
                nodes,
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs,
                dynamic_dims: vec![M],
            })
        };

        let plain = ExecutionPlan::plan(&h100, build(false), &[]).expect("gated swiglu compiles");
        assert_eq!(plain.stages().len(), 1);
        assert!(plain.stages()[0].problem.has_contraction());

        let with_amax =
            ExecutionPlan::plan(&h100, build(true), &[]).expect("gated swiglu + amax compiles");
        assert_eq!(with_amax.stages().len(), 2);
        assert!(with_amax.stages()[0].problem.has_contraction());
        assert!(with_amax.stages()[1].problem.has_reduction());
    }
}
