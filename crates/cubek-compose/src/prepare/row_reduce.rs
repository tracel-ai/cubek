//! Pure structural extraction and scope-indexed launch preparation for generic fused
//! `Map* -> Reduce(Monoid) -> Map*` row-reduction stages.

use core::num::NonZeroUsize;

use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Level, Levels, Monoid, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, RowDotOperand, RowDotWorkItem,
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
use crate::prepare::extract::{ExtractedOperand, StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::problem::MapOp;
use crate::settings::{
    CubeCompositionSettings, CubeRowReduceMode, PlaneCompositionSettings, PlaneStageSettings,
    RowDotSettings,
};

const UNSUPPORTED_ROW_REDUCE: &str =
    "stage does not match a fused float Map* -> Reduce(Monoid) -> Map* row reduction";
const NON_FLOAT_ELEMENT: &str = "row-reduce microkernels require floating-point input elements";
const AUX_ELEMENT_MISMATCH: &str =
    "row-reduce auxiliary input element must match the primary input element";
const OUTPUT_ELEMENT_MISMATCH: &str =
    "plain row-reduce output element must match the input floating-point element";
const EMPTY_ROW_DIM: &str = "row-reduce requires a non-empty reduced dimension";
const TOO_MANY_STEPS: &str = "row-reduce stage exceeds MapProgram step capacity";
/// Decline reason when a plane-scope row reduction is asked to write through an encoded store.
pub const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane row reduction requires a plain output store; encoded stores require cube scope";
/// Declined when a row reduction with fused `amax` output uses an encoded output store.
pub const ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE: Decline = Decline::Unserved {
    why: "fused row-reduce amax requires a plain output store",
};
/// Declined when a row reduction with fused `amax` output targets a device lacking global `u32`
/// atomic load-store and max.
pub const ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
    why: "fused row-reduce amax requires global u32 atomic load-store and max",
};
const UNSUPPORTED_ROW_DOT: &str =
    "stage does not match a float Map(Mul) -> Reduce(Sum) trailing-dimension row dot product";
const EMPTY_ROW_DOT_ROWS: &str = "row dot product requires non-zero row extents";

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
    /// Structurally extracts and compiles a fused
    /// `Map*(1..=2 in) -> Reduce(Monoid) -> Map* [+ Reduce(MaxAbs)]` `stage` into a
    /// [`RowReduceProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a single trailing-dimension monoid
    /// reduction with float inputs, optional second prologue input, optional live side output,
    /// optional auxiliary and scalar inputs, optional full-space `MaxAbs` output, and a supported
    /// [`RowStore`] output scheme.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let (reduce, amax) = find_reduce_nodes(stage)?;
        let outputs = classify_stage_outputs(stage, &extractor, &reduce, amax)?;
        let out_operand = extractor.extract_operand(outputs.out_id, UNSUPPORTED_ROW_REDUCE)?;
        let row_dims = out_operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE)?;
        let Some((&last_dim, reduced_dims)) = row_dims.split_last() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        };
        if last_dim != reduce.dim {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        extractor.operand_with_dims(reduce.out_id, reduced_dims, UNSUPPORTED_ROW_REDUCE)?;

        let inputs = classify_external_inputs(stage, &extractor, &reduce, amax, row_dims)?;
        let element = validate_elements(&extractor, &inputs, outputs.side_out_id, row_dims)?;
        let out_binding = out_operand.binding_or(UNSUPPORTED_ROW_REDUCE)?;
        let space = stage.problem.space();
        let dim_count = space.extent(reduce.dim);
        if dim_count == 0 {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        }
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;
        if store == RowStore::Plain {
            out_operand.native_elem_matching(element, OUTPUT_ELEMENT_MISMATCH)?;
        }

        let program = compile_row_reduce_program(
            stage,
            &extractor,
            &reduce,
            amax,
            &inputs,
            &outputs,
            row_dims,
            reduced_dims,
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
            RowReduceOperand::along_run(self.dim_count, self.program),
        );
        RowReduceWorkItem {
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
        vectorize: impl FnOnce(&mut Vectorization<RowReduceOperand>),
    ) -> usize {
        RowStorePreparer::settle_row_width(
            hw,
            stage,
            self.element,
            self.store,
            partitioning,
            RowReduceOperand::active_for(self.program),
            vectorize,
        )
    }

    /// Returns total logical output elements across batch, row, and reduced dimensions.
    pub fn element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.row_count)
            .saturating_mul(self.dim_count)
    }

    /// Returns whether this row reduction can write directly into a caller-supplied sink without
    /// side-band outputs (`side_out` or `amax`).
    pub const fn supports_sink(&self) -> bool {
        !self.program.has_side_output && !self.program.has_amax_output
    }

    /// Computes single-stage global memory traffic for one cube covering `rows` rows with
    /// contiguous per-owner run length `run`.
    pub fn cube_staging(&self, rows: usize, run: usize) -> CubeStaging {
        let size = self.element.size();
        let ops = self.program.per_element_operation_count();
        let row_stream = GlobalStream::new((rows * self.dim_count * size) as u64, run * size);
        let aux_stream = GlobalStream::new((self.dim_count * size) as u64, run * size);
        let reads: Vec<GlobalStream> = core::iter::once(row_stream)
            .chain(self.program.has_second_input.then_some(row_stream))
            .chain(self.program.has_aux_input.then_some(aux_stream))
            .collect();
        let writes: Vec<GlobalStream> = core::iter::once(row_stream)
            .chain(self.program.has_side_output.then_some(row_stream))
            .collect();
        let drain_atomics = u64::from(self.program.has_amax_output) * rows as u64;
        RowStorePreparer::cube_staging(
            (ops * rows * self.dim_count) as f64,
            reads,
            writes,
            0,
            drain_atomics,
        )
    }
}

/// Extracted geometry and bindings of a standalone `Map(Mul) -> Reduce(Sum)` trailing-dimension
/// row dot-product stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowDotSpecs {
    /// Leading batch/head dimensions preserved intact in the output.
    /// Arrival Usage.
    pub outer_dims: Vec<(Dimension, usize)>,
    /// Row dimension partitioned across units within each plane.
    pub row_dim: Dimension,
    /// Number of rows along [`row_dim`](Self::row_dim).
    pub row_count: usize,
    /// Innermost trailing dimension contracted by each row's dot product.
    pub reduce_dim: Dimension,
    /// Number of elements along [`reduce_dim`](Self::reduce_dim).
    pub reduce_count: usize,
    /// Primary input operand id.
    pub lhs_id: TensorId,
    /// Secondary input operand id.
    pub rhs_id: TensorId,
    /// Reduced output operand id.
    pub out_id: TensorId,
    /// Shared floating-point storage element of both inputs.
    pub in_elem: ElemType,
    /// Floating-point storage element of the reduced output.
    pub out_elem: ElemType,
}

impl RowDotSpecs {
    /// Structurally extracts a standalone 2-node `Map(Mul) -> Reduce(Sum)` stage dropping the
    /// trailing dimension of two equal-shape plain floating-point tensors.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match this 2-node row-dot topology.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let [mul_node, reduce_node] = stage.problem.nodes() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_DOT,
            });
        };
        mul_node
            .problem
            .as_map()
            .filter(|&op| op == MapOp::Mul)
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_ROW_DOT,
            })?;
        let reduce = reduce_node.problem.as_reduce().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_DOT,
        })?;
        let (Algebra::Monoid(Monoid::Sum), None, [reduce_dim]) =
            (reduce.algebra, reduce.runtime_k_input, reduce.dims)
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_DOT,
            });
        };
        let (prod_id, out_id) = reduce_node.unary_io().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_DOT,
        })?;
        let (lhs_id, rhs_id, mul_out) = mul_node.binary_io().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_DOT,
        })?;
        if mul_out != prod_id || !stage.problem.has_only_output(out_id) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_DOT,
            });
        }
        let extractor = StageExtractor::new(stage);
        let lhs = extractor.extract_operand(lhs_id, UNSUPPORTED_ROW_DOT)?;
        let rhs = extractor.extract_operand(rhs_id, UNSUPPORTED_ROW_DOT)?;
        let out = extractor.extract_operand(out_id, UNSUPPORTED_ROW_DOT)?;
        let lhs_dims = lhs.non_scalar_dims(UNSUPPORTED_ROW_DOT)?;
        let out_dims = out.non_scalar_dims(UNSUPPORTED_ROW_DOT)?;
        rhs.non_scalar_dims(UNSUPPORTED_ROW_DOT)?;
        rhs.require_dims(lhs_dims, UNSUPPORTED_ROW_DOT)?;
        let (&last_dim, prefix) = lhs_dims.split_last().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_DOT,
        })?;
        let (&row_dim, outer_slice) = out_dims.split_last().ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_DOT,
        })?;
        if last_dim != *reduce_dim || out_dims != prefix {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_DOT,
            });
        }
        let in_elem = lhs.native_float_elem(UNSUPPORTED_ROW_DOT)?;
        rhs.native_elem_matching(in_elem, UNSUPPORTED_ROW_DOT)?;
        let out_elem = out.native_float_elem(UNSUPPORTED_ROW_DOT)?;
        let space = stage.problem.space();
        let outer_dims = outer_slice.iter().map(|&d| (d, space.extent(d))).collect();
        Ok(Self {
            outer_dims,
            row_dim,
            row_count: space.extent(row_dim),
            reduce_dim: *reduce_dim,
            reduce_count: space.extent(*reduce_dim),
            lhs_id,
            rhs_id,
            out_id,
            in_elem,
            out_elem,
        })
    }

    /// Lists hardware-admitted plane-scope settings for this row dot-product stage.
    pub fn plane_settings(hw: &Hardware) -> Vec<PlaneCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        let mk_settings = PlaneRowDotMicrokernel::settings(hw);
        let mut out = Vec::with_capacity(mk_settings.len());
        for microkernel in mk_settings {
            out.push(PlaneCompositionSettings {
                planes_per_cube_count: 1,
                stage: Some(PlaneStageSettings::RowDot(RowDotSettings { microkernel })),
                ..PlaneCompositionSettings::DEFAULT
            });
        }
        out
    }

    /// Builds the coordinate space covering only the row-dot stage's operands.
    pub fn work_space(&self) -> Space {
        let mut dims = self.outer_dims.clone();
        dims.push((self.row_dim, self.row_count));
        dims.push((self.reduce_dim, self.reduce_count));
        Space::new(&dims)
    }

    /// Total number of output rows across all outer dimensions.
    pub fn total_rows(&self) -> usize {
        self.outer_dims
            .iter()
            .fold(self.row_count, |acc, &(_, ext)| acc.saturating_mul(ext))
    }
}

/// Pure launch preparer for plane, cube, and cube-groups fused row-reduction stages.
pub struct RowReducePreparer;

impl RowReducePreparer {
    /// Returns `true` when `program` either needs no `amax` output or `hw` supports global `u32`
    /// atomic load-store and max.
    pub fn supports_amax_on(hw: &Hardware, program: RowReduceProgram) -> bool {
        if !program.has_amax_output {
            return true;
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        hw.properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax)
    }

    /// Prepares a plane-scope unit-per-row dot-product `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `hw` lacks a committed plane width, `reduce_count == 0`, or the
    /// launch grid or `contract` cannot fit.
    pub fn prepare_plane_row_dot(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &RowDotSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.total_rows() == 0 {
            return Err(Decline::Unserved {
                why: EMPTY_ROW_DOT_ROWS,
            });
        }
        let item = RowDotWorkItem {
            row_dim: specs.row_dim,
            reduce_dim: specs.reduce_dim,
            unit_dim: None,
            reduce_extent_count: specs.reduce_count,
        };
        let mk_settings = settings
            .row_dot()
            .map_or(PlaneRowDotMicrokernelSettings::DEFAULT, |s| s.microkernel);
        let microkernel = PlaneRowDotMicrokernel::best(hw, &item, &mk_settings)?;
        let plane_width = hw.plane_dim()?;
        let planes_per_cube = (settings.planes_per_cube_count as usize).max(1);
        let partitioning = StageExtractor::row_plane_partitioning(
            specs.work_space(),
            microkernel.tiling(&item),
            specs.row_dim,
            &specs.outer_dims,
            planes_per_cube,
        );
        let extractor = StageExtractor::new(stage);
        let widths = settle_row_dot_widths(hw, &extractor, specs, &microkernel, &partitioning);
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let grid = StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
        let total_rows = specs.total_rows();
        let cube_rows = partitioning
            .box_of(ComputeScope::Plane)
            .extent(specs.row_dim)
            .saturating_mul(planes_per_cube) as u64;
        let dynamic_dims: Vec<Dimension> = stage
            .problem
            .dynamic_dims()
            .iter()
            .copied()
            .filter(|&dim| partitioning.space().contains(dim))
            .collect();
        let meta = StageBlueprintMeta {
            operand_widths: Some(widths),
            ..StageBlueprintMeta::default()
        };
        extractor.finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources,
                lane_count: widths[2],
                output_element_count: total_rows,
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: true,
                workspace_layout: None,
            },
            &dynamic_dims,
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRowDot(microkernel)),
            meta,
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                populate_row_dot_estimate(specs, total_rows, cube_rows, estimate);
            },
        )
    }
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
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = RowReduceSpecs::extract(stage)?;
        if specs.store != RowStore::Plain {
            return Err(Decline::Unserved {
                why: ENCODED_STORE_NEEDS_CUBE,
            });
        }
        check_amax_support(hw, &specs)?;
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
        RowStorePreparer::prepare_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources: CubeResources {
                    plane_width: microkernel.lane_count() as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                output_element_count: specs.element_count(),
                out_elem_size_bytes: specs.out_elem_size_bytes,
                supports_sink: specs.supports_sink(),
                workspace_layout: None,
            },
            true,
            RowStore::Plain,
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(Box::new(microkernel))),
            |grid, estimate| {
                estimate.staging = Some(specs.cube_staging(rows, specs.dim_count));
                microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a cube-scope fused row-reduction `stage` on `hw`, dispatching to
    /// [`CubeRowReduceMicrokernel`] or [`CubeGroupsRowReduceMicrokernel`] per
    /// `settings.row_reduce`.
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
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = RowReduceSpecs::extract(stage)?;
        check_amax_support(hw, &specs)?;
        let item = specs.widest_width(hw, stage);
        let target_planes =
            NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
        let plane_mk_settings = CubeRowReduceMicrokernelSettings {
            plane: PlaneRowReduceMicrokernelSettings,
            plane_count: target_planes,
        };

        let plane_microkernel = match settings.row_reduce {
            CubeRowReduceMode::Plane => Some(CubeRowReduceMicrokernel::best(
                hw,
                &item,
                &plane_mk_settings,
            )?),
            CubeRowReduceMode::Auto => {
                CubeRowReduceMicrokernel::best(hw, &item, &plane_mk_settings).ok()
            }
            CubeRowReduceMode::Groups => None,
        };
        match plane_microkernel {
            Some(microkernel) => finalize_cube_row_reduce(
                hw,
                stage,
                contract,
                include_estimate,
                &specs,
                item,
                microkernel,
            ),
            None => finalize_cube_groups_row_reduce(
                hw,
                stage,
                contract,
                include_estimate,
                &specs,
                item,
                settings,
            ),
        }
    }
}

fn settle_row_dot_widths(
    hw: &Hardware,
    extractor: &StageExtractor<'_>,
    specs: &RowDotSpecs,
    microkernel: &PlaneRowDotMicrokernel,
    partitioning: &Partitioning,
) -> [usize; 3] {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let in_bytes = specs.in_elem.size();
    extractor.apply_optional_binding_alignment(
        &mut vectorization,
        RowDotOperand::Lhs,
        specs.lhs_id,
        in_bytes,
    );
    extractor.apply_optional_binding_alignment(
        &mut vectorization,
        RowDotOperand::Rhs,
        specs.rhs_id,
        in_bytes,
    );
    extractor.apply_optional_binding_alignment(
        &mut vectorization,
        RowDotOperand::Out,
        specs.out_id,
        specs.out_elem.size(),
    );
    StageExtractor::apply_overhang_masks(
        &mut vectorization,
        partitioning,
        specs.reduce_dim,
        &[RowDotOperand::Lhs, RowDotOperand::Rhs],
    );
    let in_ceiling = hw.vector_ceiling(specs.in_elem);
    [
        vectorization.width(RowDotOperand::Lhs, |_| in_ceiling),
        vectorization.width(RowDotOperand::Rhs, |_| in_ceiling),
        vectorization.width(RowDotOperand::Out, |_| hw.vector_ceiling(specs.out_elem)),
    ]
}

fn populate_row_dot_estimate(
    specs: &RowDotSpecs,
    total_rows: usize,
    cube_rows: u64,
    estimate: &mut cubek_std::microkernel::KernelEstimate,
) {
    let reduce_count = specs.reduce_count as u64;
    let in_size = specs.in_elem.size() as u64;
    let out_size = specs.out_elem.size() as u64;
    let total_in_bytes = total_rows * specs.reduce_count * specs.in_elem.size();
    let total_out_bytes = total_rows * specs.out_elem.size();
    estimate.demand = Some(Work {
        compute_ops: 2 * total_rows * specs.reduce_count,
        bytes: 2 * total_in_bytes + total_out_bytes,
    });
    let read_stream = GlobalStream::new(
        cube_rows * reduce_count * in_size,
        (reduce_count * in_size) as usize,
    );
    let write_stream = GlobalStream::new(cube_rows * out_size, (cube_rows * out_size) as usize);
    estimate.staging = Some(RowStorePreparer::cube_staging_plain(
        (2 * cube_rows * reduce_count) as f64,
        vec![read_stream, read_stream],
        vec![write_stream],
    ));
}

fn build_row_levels(store: RowStore, width: usize, plane_axis: (Dimension, usize)) -> Vec<Level> {
    let leaf_box = [vec![(R, 1)], store.width_dimensions(width)].concat();
    Levels::leaf(&leaf_box)
        .planes(&[plane_axis])
        .cubes(&[R])
        .batches(&[B])
        .build()
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn finalize_cube_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    microkernel: CubeRowReduceMicrokernel,
) -> Result<PreparedStage, Decline> {
    let store = specs.store;
    store.runs_on(hw)?;
    let levels = build_row_levels(
        store,
        microkernel.run_element_count(),
        (store.cut(), microkernel.plane_count()),
    );
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let stage_bytes = store.stage_bytes(specs.dim_count, specs.element);
    RowStorePreparer::prepare_stage(
        hw,
        stage,
        contract,
        include_estimate,
        StageLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lane_count() as u32,
                shared_memory: microkernel.shared_memory_bytes() + stage_bytes,
            },
            lane_count: width,
            output_element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            supports_sink: specs.supports_sink(),
            workspace_layout: None,
        },
        true,
        store,
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
            microkernel: Box::new(microkernel),
            store,
        }),
        |grid, estimate| {
            estimate.staging = Some(specs.cube_staging(1, microkernel.run_element_count()));
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn finalize_cube_groups_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    settings: &CubeCompositionSettings,
) -> Result<PreparedStage, Decline> {
    let mk_settings = CubeGroupsRowReduceMicrokernelSettings {
        unit_count: settings
            .units_per_group_count
            .unwrap_or(CubeGroupsRowReduceMicrokernelSettings::DEFAULT.unit_count),
    };
    let microkernel = CubeGroupsRowReduceMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: specs.dim_count,
            element: specs.element,
            scratch_bytes: microkernel.shared_memory_bytes(),
        },
    );
    let max_by_units = (hw.properties.hardware.max_units_per_cube as usize
        / microkernel.unit_count().max(1))
    .max(1);
    let target_groups =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let groups = target_groups.get().min(max_by_units).min(staged).max(1);
    let levels = build_row_levels(store, specs.dim_count, (R, groups));
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Cube).extent(R);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(specs.dim_count), specs.element);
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
                shared_memory: groups
                    .saturating_mul(microkernel.shared_memory_bytes())
                    .saturating_add(stage_bytes),
            },
            lane_count: width,
            output_element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            supports_sink: specs.supports_sink(),
            workspace_layout: None,
        },
        true,
        store,
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
            microkernel: Box::new(microkernel),
            store,
        }),
        |grid, estimate| {
            estimate.staging = Some(specs.cube_staging(rows, specs.dim_count));
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn check_amax_support(hw: &Hardware, specs: &RowReduceSpecs) -> Result<(), Decline> {
    if !specs.program.has_amax_output {
        return Ok(());
    }
    if specs.store != RowStore::Plain {
        return Err(ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE);
    }
    if !RowReducePreparer::supports_amax_on(hw, specs.program) {
        return Err(ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED);
    }
    Ok(())
}

struct ReduceNodeInfo {
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
}

#[derive(Clone, Copy)]
struct AmaxNodeInfo {
    pub index: usize,
    pub in_id: TensorId,
    pub out_id: TensorId,
}

struct StageOutputs {
    pub out_id: TensorId,
    pub side_out_id: Option<TensorId>,
    pub amax_out_id: Option<TensorId>,
}

struct ExternalInputs<'a> {
    pub primary: &'a OperandSpec,
    pub second: Option<&'a OperandSpec>,
    pub aux: Option<&'a OperandSpec>,
    pub scalar: Option<TensorId>,
}

fn find_reduce_nodes(stage: &StagePlan) -> Result<(ReduceNodeInfo, Option<AmaxNodeInfo>), Decline> {
    let mut found: Option<ReduceNodeInfo> = None;
    let mut amax: Option<AmaxNodeInfo> = None;
    for (index, node) in stage.problem.nodes().iter().enumerate() {
        record_stage_node(index, node, &mut found, &mut amax)?;
    }
    let reduce = found.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    Ok((reduce, amax))
}

fn record_stage_node(
    index: usize,
    node: &ProblemNode,
    found: &mut Option<ReduceNodeInfo>,
    amax: &mut Option<AmaxNodeInfo>,
) -> Result<(), Decline> {
    let Some(reduce) = node.problem.as_reduce() else {
        if amax.is_some() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        return node.problem.as_map().map(|_| ()).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    if reduce.runtime_k_input.is_some() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let (in_id, out_id) = node.unary_io().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    match (reduce.algebra, reduce.dims) {
        (Algebra::Monoid(monoid), [dim]) if found.is_none() && amax.is_none() => {
            set_reduce_node(found, index, monoid, *dim, in_id, out_id)
        }
        (Algebra::MaxAbs, dims) if !dims.is_empty() && found.is_some() && amax.is_none() => {
            set_amax_node(amax, index, in_id, out_id)
        }
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn set_reduce_node(
    found: &mut Option<ReduceNodeInfo>,
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
) -> Result<(), Decline> {
    *found = Some(ReduceNodeInfo {
        index,
        monoid,
        dim,
        in_id,
        out_id,
    });
    Ok(())
}

fn set_amax_node(
    amax: &mut Option<AmaxNodeInfo>,
    index: usize,
    in_id: TensorId,
    out_id: TensorId,
) -> Result<(), Decline> {
    *amax = Some(AmaxNodeInfo {
        index,
        in_id,
        out_id,
    });
    Ok(())
}

fn classify_stage_outputs(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    reduce: &ReduceNodeInfo,
    amax: Option<AmaxNodeInfo>,
) -> Result<StageOutputs, Decline> {
    let nodes = stage.problem.nodes();
    let mut out_id: Option<TensorId> = None;
    let mut side_out_id: Option<TensorId> = None;
    let mut amax_out_id: Option<TensorId> = None;

    for &id in stage.problem.outputs() {
        let producer = nodes
            .iter()
            .position(|node| node.outputs.contains(&id))
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            })?;
        record_stage_output(
            id,
            producer,
            reduce.index,
            amax,
            &mut out_id,
            &mut side_out_id,
            &mut amax_out_id,
        )?;
    }

    let out_id = out_id.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    validate_amax_output(extractor, amax, amax_out_id, out_id)?;
    Ok(StageOutputs {
        out_id,
        side_out_id,
        amax_out_id,
    })
}

fn validate_amax_output(
    extractor: &StageExtractor<'_>,
    amax: Option<AmaxNodeInfo>,
    amax_out_id: Option<TensorId>,
    out_id: TensorId,
) -> Result<(), Decline> {
    let Some(info) = amax else {
        return Ok(());
    };
    let amax_spec = extractor.extract_operand(info.out_id, UNSUPPORTED_ROW_REDUCE)?;
    if amax_out_id != Some(info.out_id) || info.in_id != out_id || !amax_spec.spec.dims.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok(())
}

fn record_stage_output(
    id: TensorId,
    producer: usize,
    reduce_index: usize,
    amax: Option<AmaxNodeInfo>,
    out_id: &mut Option<TensorId>,
    side_out_id: &mut Option<TensorId>,
    amax_out_id: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if amax.is_some_and(|info| info.out_id == id) {
        return set_unique_slot(amax_out_id, id);
    }
    match producer.cmp(&reduce_index) {
        core::cmp::Ordering::Less => set_unique_slot(side_out_id, id),
        core::cmp::Ordering::Greater => set_unique_slot(out_id, id),
        core::cmp::Ordering::Equal => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn set_unique_slot(slot: &mut Option<TensorId>, id: TensorId) -> Result<(), Decline> {
    match slot.replace(id) {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
        None => Ok(()),
    }
}

fn classify_external_inputs<'a>(
    stage: &'a StagePlan,
    extractor: &StageExtractor<'a>,
    reduce: &ReduceNodeInfo,
    amax: Option<AmaxNodeInfo>,
    row_dims: &[Dimension],
) -> Result<ExternalInputs<'a>, Decline> {
    let nodes = stage.problem.nodes();
    let prologue_reads = collect_phase_reads(&nodes[..reduce.index], Some(reduce.in_id), None);
    let epilogue_reads = collect_phase_reads(
        &nodes[reduce.index + 1..],
        None,
        amax.map(|info| info.index - (reduce.index + 1)),
    );

    let mut prologue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut epilogue_tensors: Vec<ExtractedOperand<'a>> = Vec::new();
    let mut scalar: Option<TensorId> = None;

    for &id in stage.problem.inputs() {
        let operand = extractor.extract_operand(id, UNSUPPORTED_ROW_REDUCE)?;
        push_external_input(
            operand,
            &prologue_reads,
            &epilogue_reads,
            &mut prologue_tensors,
            &mut epilogue_tensors,
            &mut scalar,
        )?;
    }

    let (primary, second) = match prologue_tensors.as_slice() {
        [primary] => (*primary, None),
        [primary, second] => (*primary, Some(*second)),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    let aux = match epilogue_tensors.as_slice() {
        [] => None,
        [aux] => Some(*aux),
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };

    primary.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    second.map_or(Ok(()), |op| {
        op.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)
    })?;
    if let Some(aux_op) = aux
        && (aux_op.spec.dims.last().copied() != Some(reduce.dim)
            || !aux_op.spec.dims.iter().all(|dim| row_dims.contains(dim)))
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }

    Ok(ExternalInputs {
        primary: primary.spec,
        second: second.map(|op| op.spec),
        aux: aux.map(|op| op.spec),
        scalar,
    })
}

fn collect_phase_reads(
    nodes: &[ProblemNode],
    extra: Option<TensorId>,
    skip_index: Option<usize>,
) -> Vec<TensorId> {
    let mut reads: Vec<TensorId> = extra.into_iter().collect();
    for (idx, node) in nodes.iter().enumerate() {
        if skip_index == Some(idx) {
            continue;
        }
        reads.extend(node.inputs.iter().copied());
    }
    reads
}

fn push_external_input<'a>(
    operand: ExtractedOperand<'a>,
    prologue_reads: &[TensorId],
    epilogue_reads: &[TensorId],
    prologue_tensors: &mut Vec<ExtractedOperand<'a>>,
    epilogue_tensors: &mut Vec<ExtractedOperand<'a>>,
    scalar: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE).is_err() {
        return set_unique_slot(scalar, operand.spec.id);
    }
    let id = operand.spec.id;
    if prologue_reads.contains(&id) {
        if !epilogue_tensors.is_empty() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        prologue_tensors.push(operand);
        return Ok(());
    }
    if epilogue_reads.contains(&id) {
        epilogue_tensors.push(operand);
        return Ok(());
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn validate_elements(
    extractor: &StageExtractor<'_>,
    inputs: &ExternalInputs<'_>,
    side_out_id: Option<TensorId>,
    row_dims: &[Dimension],
) -> Result<ElemType, Decline> {
    let primary_binding = extractor
        .extract_operand(inputs.primary.id, UNSUPPORTED_ROW_REDUCE)?
        .binding_or(UNSUPPORTED_ROW_REDUCE)?;
    let elem = RowStorePreparer::require_float(primary_binding.storage_elem, NON_FLOAT_ELEMENT)?;
    validate_optional_input_elem(extractor, inputs.second, elem)?;
    validate_optional_input_elem(extractor, inputs.aux, elem)?;
    validate_optional_side_out(extractor, side_out_id, elem, row_dims)?;
    Ok(elem)
}

fn validate_optional_input_elem(
    extractor: &StageExtractor<'_>,
    spec: Option<&OperandSpec>,
    elem: ElemType,
) -> Result<(), Decline> {
    let Some(spec) = spec else {
        return Ok(());
    };
    let op = extractor.extract_operand(spec.id, UNSUPPORTED_ROW_REDUCE)?;
    op.binding_or(UNSUPPORTED_ROW_REDUCE)?;
    op.elem_matching(elem, AUX_ELEMENT_MISMATCH)?;
    Ok(())
}

fn validate_optional_side_out(
    extractor: &StageExtractor<'_>,
    side_out_id: Option<TensorId>,
    elem: ElemType,
    row_dims: &[Dimension],
) -> Result<(), Decline> {
    let Some(side_id) = side_out_id else {
        return Ok(());
    };
    let side_op = extractor.extract_operand(side_id, UNSUPPORTED_ROW_REDUCE)?;
    side_op.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    side_op.native_elem_matching(elem, OUTPUT_ELEMENT_MISMATCH)?;
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "internal program compiler")]
fn compile_row_reduce_program(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    reduce: &ReduceNodeInfo,
    amax: Option<AmaxNodeInfo>,
    inputs: &ExternalInputs<'_>,
    outputs: &StageOutputs,
    row_dims: &[Dimension],
    reduced_dims: &[Dimension],
) -> Result<RowReduceProgram, Decline> {
    let nodes = stage.problem.nodes();
    let (prologue, prologue_values) = compile_prologue(
        &nodes[..reduce.index],
        extractor,
        inputs.primary.id,
        inputs.second.map(|spec| spec.id),
        row_dims,
        reduce.in_id,
    )?;

    let mut scalar_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let mut scalar_ids: Vec<TensorId> = vec![reduce.out_id];
    let mut epilogue_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let amax_offset = amax.map(|info| info.index);
    for (idx, node) in nodes.iter().enumerate().skip(reduce.index + 1) {
        if amax_offset == Some(idx) {
            continue;
        }
        let (op, dst) = single_map_output(node, extractor)?;
        classify_post_reduce_node(
            op,
            node,
            dst,
            reduced_dims,
            row_dims,
            &mut scalar_ids,
            &mut scalar_nodes,
            &mut epilogue_nodes,
        )?;
    }

    let (held_id, held_step_index) = resolve_held_value(
        &prologue_values,
        &epilogue_nodes,
        inputs.primary.id,
        outputs.side_out_id,
    )?;
    let aux_id = inputs.aux.map(|spec| spec.id);
    let (epilogue, selected_post_scalar, has_aux_input) = compile_epilogue(
        &epilogue_nodes,
        held_id,
        aux_id,
        &scalar_ids,
        outputs.out_id,
    )?;
    if aux_id.is_some() && !has_aux_input {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let (scalar_post, has_scalar_input) = compile_scalar_post(
        &scalar_nodes,
        reduce.out_id,
        inputs.scalar,
        reduce.dim,
        selected_post_scalar,
    )?;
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
        held_step_index,
        has_second_input: inputs.second.is_some(),
        has_aux_input,
        has_scalar_input,
        has_side_output: outputs.side_out_id.is_some(),
        has_amax_output: outputs.amax_out_id.is_some(),
    })
}

fn resolve_held_value(
    prologue_values: &[(TensorId, MapOperand)],
    epilogue_nodes: &[(MapOp, &ProblemNode, TensorId)],
    primary_id: TensorId,
    side_out_id: Option<TensorId>,
) -> Result<(TensorId, Option<u8>), Decline> {
    let mut epilogue_pre_reads: Vec<TensorId> = Vec::new();
    for &(_, node, _) in epilogue_nodes {
        for &id in &node.inputs {
            if prologue_values.iter().any(|&(tid, _)| tid == id)
                && !epilogue_pre_reads.contains(&id)
            {
                epilogue_pre_reads.push(id);
            }
        }
    }
    let held_id = match (side_out_id, epilogue_pre_reads.as_slice()) {
        (Some(sid), []) => sid,
        (Some(sid), [eid]) if *eid == sid => sid,
        (None, [eid]) => *eid,
        (None, []) => primary_id,
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
    };
    match RowStorePreparer::lookup_map_operand(prologue_values, held_id, UNSUPPORTED_ROW_REDUCE)? {
        MapOperand::Input(0) => Ok((held_id, None)),
        MapOperand::Step(idx) => Ok((held_id, Some(idx))),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal post-reduce node classifier"
)]
fn classify_post_reduce_node<'a>(
    op: MapOp,
    node: &'a ProblemNode,
    dst: &'a OperandSpec,
    reduced_dims: &[Dimension],
    row_dims: &[Dimension],
    scalar_ids: &mut Vec<TensorId>,
    scalar_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
    epilogue_nodes: &mut Vec<(MapOp, &'a ProblemNode, TensorId)>,
) -> Result<(), Decline> {
    if dst.dims == reduced_dims {
        scalar_ids.push(dst.id);
        scalar_nodes.push((op, node, dst.id));
        return Ok(());
    }
    if dst.dims == row_dims {
        epilogue_nodes.push((op, node, dst.id));
        return Ok(());
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn single_map_output<'a>(
    node: &ProblemNode,
    extractor: &StageExtractor<'a>,
) -> Result<(MapOp, &'a OperandSpec), Decline> {
    let op = node.problem.as_map().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    let dst_id = node.sole_output().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    Ok((
        op,
        extractor
            .extract_operand(dst_id, UNSUPPORTED_ROW_REDUCE)?
            .spec,
    ))
}

fn compile_prologue(
    nodes: &[ProblemNode],
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    second_id: Option<TensorId>,
    row_dims: &[Dimension],
    reduce_in_id: TensorId,
) -> Result<(MapProgram, Vec<(TensorId, MapOperand)>), Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(primary_id, MapOperand::Input(0))];
    if let Some(second) = second_id {
        values.push((second, MapOperand::Input(1)));
    }
    let input_count = 1 + usize::from(second_id.is_some());

    for node in nodes {
        let (op, dst) = single_map_output(node, extractor)?;
        extractor.operand_with_dims(dst.id, row_dims, UNSUPPORTED_ROW_REDUCE)?;
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                RowStorePreparer::lookup_map_operand(&values, id, UNSUPPORTED_ROW_REDUCE)
            })?;
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst.id, MapOperand::Step(idx)));
    }

    let target =
        RowStorePreparer::lookup_map_operand(&values, reduce_in_id, UNSUPPORTED_ROW_REDUCE)?;
    let program = RowStorePreparer::finish_map_program(
        input_count,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, values))
}

fn compile_scalar_post(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    reduce_out_id: TensorId,
    scalar_id: Option<TensorId>,
    reduce_dim: Dimension,
    target_id: Option<TensorId>,
) -> Result<(MapProgram, bool), Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(reduce_out_id, MapOperand::Input(0))];
    let mut used_scalar = false;

    for &(op, node, dst_id) in nodes {
        let resolve = |id: TensorId| -> Result<MapOperand, Decline> {
            if let Ok(operand) =
                RowStorePreparer::lookup_map_operand(&values, id, UNSUPPORTED_ROW_REDUCE)
            {
                return Ok(operand);
            }
            if scalar_id == Some(id) {
                used_scalar = true;
                return Ok(MapOperand::Input(1));
            }
            Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            })
        };
        let step = match op {
            MapOp::DivExtent { dim } => compile_div_extent_step(dim, reduce_dim, node, resolve)?,
            _ => RowStorePreparer::compile_map_step(
                op,
                &node.inputs,
                UNSUPPORTED_ROW_REDUCE,
                resolve,
            )?,
        };
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst_id, MapOperand::Step(idx)));
    }

    let target = RowStorePreparer::lookup_map_operand(
        &values,
        target_id.unwrap_or(reduce_out_id),
        UNSUPPORTED_ROW_REDUCE,
    )?;
    let program = RowStorePreparer::finish_map_program(
        SCALAR_POST_INPUT_COUNT,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        used_scalar,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, used_scalar))
}

fn compile_div_extent_step(
    dim: Dimension,
    reduce_dim: Dimension,
    node: &ProblemNode,
    mut resolve: impl FnMut(TensorId) -> Result<MapOperand, Decline>,
) -> Result<MapStep, Decline> {
    if dim != reduce_dim {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let [lhs_id] = *node.inputs.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    Ok(MapStep {
        op: MapStepOp::Div,
        lhs: resolve(lhs_id)?,
        rhs: MapOperand::Input(2),
    })
}

fn compile_epilogue(
    nodes: &[(MapOp, &ProblemNode, TensorId)],
    held_id: TensorId,
    aux_id: Option<TensorId>,
    scalar_ids: &[TensorId],
    out_id: TensorId,
) -> Result<(MapProgram, Option<TensorId>, bool), Decline> {
    if nodes.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(held_id, MapOperand::Input(0))];
    let mut selected_scalar: Option<TensorId> = None;
    let mut used_aux = false;

    for &(op, node, dst_id) in nodes {
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_ROW_REDUCE, |id| {
                resolve_epilogue_operand(
                    id,
                    &values,
                    aux_id,
                    scalar_ids,
                    &mut selected_scalar,
                    &mut used_aux,
                )
            })?;
        let idx =
            RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
        values.push((dst_id, MapOperand::Step(idx)));
    }

    let target = RowStorePreparer::lookup_map_operand(&values, out_id, UNSUPPORTED_ROW_REDUCE)?;
    let input_count = match used_aux {
        true => EPILOGUE_AUX_INPUT_COUNT,
        false => EPILOGUE_BASE_INPUT_COUNT,
    };
    let program = RowStorePreparer::finish_map_program(
        input_count,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )?;
    Ok((program, selected_scalar, used_aux))
}

fn resolve_epilogue_operand(
    id: TensorId,
    values: &[(TensorId, MapOperand)],
    aux_id: Option<TensorId>,
    scalar_ids: &[TensorId],
    selected_scalar: &mut Option<TensorId>,
    used_aux: &mut bool,
) -> Result<MapOperand, Decline> {
    if let Ok(operand) = RowStorePreparer::lookup_map_operand(values, id, UNSUPPORTED_ROW_REDUCE) {
        return Ok(operand);
    }
    if aux_id == Some(id) {
        *used_aux = true;
        return Ok(MapOperand::Input(2));
    }
    if scalar_ids.contains(&id) {
        if let Some(prev) = *selected_scalar
            && prev != id
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ROW_REDUCE,
            });
        }
        *selected_scalar = Some(id);
        return Ok(MapOperand::Input(1));
    }
    Err(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn split_batch_and_rows(space: &Space, leading: &[Dimension]) -> (usize, usize) {
    match leading.split_last() {
        None => (1, 1),
        Some((&row_dim, batch_dims)) => (
            batch_dims
                .iter()
                .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d))),
            space.extent(row_dim),
        ),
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
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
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

        let preparer = StagePreparer::new();
        let plane_default = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        let cube_default = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(
            preparer
                .all_settings(&h100, &stage_a)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Plane(_)))
        );
        let p_a = preparer
            .prepare(
                &h100,
                &stage_a,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("plane row reduce prepares");
        let p_b = preparer
            .prepare(
                &h100,
                &stage_b,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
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
            preparer
                .prepare(
                    &h100,
                    &stage_a,
                    &plane_default,
                    WorkspacePolicy::Absent,
                    Some(&tight),
                    true,
                )
                .is_err()
        );

        let c_h100 = preparer
            .prepare(
                &h100,
                &stage_a,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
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
            !preparer
                .all_settings(&no_sub, &stage_no_sub)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Plane(_)))
        );
        let c_floor = preparer
            .prepare(
                &no_sub,
                &stage_no_sub,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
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
        let preparer = StagePreparer::new();
        let plane = preparer
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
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

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = build(&no_sub);
        let groups = preparer
            .prepare(
                &no_sub,
                &stage_no_sub,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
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

    #[test]
    fn plain_output_element_mismatch_and_zero_dim_decline_unserved() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let row_max = pc.reduce(x, Monoid::Max, &[K]);
        let out = pc.map(MapOp::Sub, &[x, row_max]);
        pc.output(out);
        let mismatch_stage = ExecutionPlan::plan(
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
        let err = super::RowReduceSpecs::extract(&mismatch_stage)
            .expect_err("mismatched plain output declines");
        assert!(!err.is_broken());

        let mut zero_pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 0)]));
        let zx = zero_pc.input(&[M, K]);
        let zmax = zero_pc.reduce(zx, Monoid::Max, &[K]);
        let zout = zero_pc.map(MapOp::Sub, &[zx, zmax]);
        zero_pc.output(zout);
        let zero_stage = ExecutionPlan::plan(
            &h100,
            zero_pc,
            &[
                OperandBindingSpec::plain(zx, F32),
                OperandBindingSpec::plain(zout, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let zero_err =
            super::RowReduceSpecs::extract(&zero_stage).expect_err("zero reduced dim declines");
        assert!(!zero_err.is_broken());
    }

    #[test]
    fn row_dot_reduce_classifies_and_prepares_on_plane() {
        use cubek_microkernel::dual_contract::{B, DV, G, KV, Q};

        let h100 = devices::h100();
        let mut pc =
            ProblemComposition::new(Space::new(&[(B, 2), (KV, 4), (G, 2), (Q, 64), (DV, 128)]));
        let lhs = pc.input(&[B, KV, G, Q, DV]);
        let rhs = pc.input(&[B, KV, G, Q, DV]);
        let prod = pc.map(MapOp::Mul, &[lhs, rhs]);
        let out = pc.reduce(prod, Monoid::Sum, &[DV]);
        pc.output(out);
        let bindings = [
            OperandBindingSpec::plain(lhs, F16),
            OperandBindingSpec::plain(rhs, F16),
            OperandBindingSpec::plain(out, F32),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("row dot compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];

        let preparer = StagePreparer::new();
        let plane_default = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        let prepared = preparer
            .prepare(
                &h100,
                stage,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("PlaneRowDot prepares on h100");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRowDot(_)))
        ));
        assert!(
            prepared
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );

        let no_sub = devices::wgpu_no_subgroups();
        let err = preparer
            .prepare(
                &no_sub,
                stage,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect_err("PlaneRowDot declines without committed plane width");
        assert!(!err.is_broken());
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_stage(
        hw: &cubek_std::Hardware,
        rows: usize,
        dim: usize,
        with_weight: bool,
        with_side_out: bool,
        with_amax: bool,
        reverse_outputs: bool,
        out_scheme: QuantScheme,
    ) -> crate::planning::StagePlan {
        use cubecl::ir::UIntKind;
        use cubek_std::algebra::Algebra;

        let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (K, dim)]));
        let x = pc.input(&[M, K]);
        let residual = pc.input(&[M, K]);
        let weight = with_weight.then(|| pc.input(&[K]));
        let eps = pc.scalar();
        let added = pc.map(MapOp::Add, &[x, residual]);
        let sq = pc.map(MapOp::Mul, &[added, added]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[added, rsqrt]);
        let out = match weight {
            Some(w) => pc.map(MapOp::Mul, &[norm, w]),
            None => norm,
        };
        let amax = with_amax.then(|| pc.reduce(out, Algebra::MaxAbs, &[M, K]));
        let mut outs = Vec::new();
        if with_side_out {
            outs.push(added);
        }
        outs.push(out);
        if let Some(a) = amax {
            outs.push(a);
        }
        if reverse_outputs {
            outs.reverse();
        }
        for id in outs {
            pc.output(id);
        }
        pc.dynamic(&[M]);

        let out_elem = match out_scheme.store == QuantStore::Native {
            true => F16,
            false => ElemType::UInt(UIntKind::U32),
        };
        let mut bindings = vec![
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(residual, F16),
            OperandBindingSpec::stored(out, out_elem, out_scheme),
        ];
        if let Some(w) = weight {
            bindings.push(OperandBindingSpec::plain(w, F16));
        }
        if with_side_out {
            bindings.push(OperandBindingSpec::plain(added, F16));
        }
        if let Some(a) = amax {
            bindings.push(OperandBindingSpec::plain(a, ElemType::UInt(UIntKind::U32)));
        }
        let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("add rms norm compiles");
        assert_eq!(plan.stages().len(), 1);
        plan.stages()[0].clone()
    }

    #[test]
    fn add_rms_norm_with_side_out_and_amax_extracts_program_and_staging() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let stage = add_rms_norm_stage(&h100, 5, 256, true, true, true, true, plain);
        let specs = super::RowReduceSpecs::extract(&stage).expect("extracts");
        assert!(specs.program.has_second_input);
        assert!(specs.program.has_aux_input);
        assert!(specs.program.has_scalar_input);
        assert!(specs.program.has_side_output);
        assert!(specs.program.has_amax_output);
        assert_eq!(specs.program.held_step_index, Some(0));

        let staging = specs.cube_staging(4, 256);
        assert_eq!(staging.reads.len(), 3);
        assert_eq!(staging.writes.len(), 2);
        assert_eq!(staging.drain_atomics, 4);
    }

    #[test]
    fn add_rms_norm_with_side_out_and_amax_prepares_without_sink_across_scopes() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let stage = add_rms_norm_stage(&h100, 5, 256, true, true, true, true, plain);
        let preparer = StagePreparer::new();
        for settings in [
            ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings {
                row_reduce: crate::settings::CubeRowReduceMode::Groups,
                ..CubeCompositionSettings::DEFAULT
            }),
        ] {
            let prepared = preparer
                .prepare(
                    &h100,
                    &stage,
                    &settings,
                    WorkspacePolicy::Absent,
                    None,
                    true,
                )
                .expect("prepares");
            assert!(!prepared.supports_sink);
        }
    }

    #[test]
    fn unscaled_add_rms_norm_with_side_out_extracts_without_aux_or_amax() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let unscaled = add_rms_norm_stage(&h100, 5, 256, false, true, false, false, plain);
        let unscaled_specs = super::RowReduceSpecs::extract(&unscaled).expect("extracts");
        assert!(unscaled_specs.program.has_second_input);
        assert!(!unscaled_specs.program.has_aux_input);
        assert!(unscaled_specs.program.has_side_output);
        assert!(!unscaled_specs.program.has_amax_output);
        assert_eq!(unscaled_specs.program.held_step_index, Some(0));
    }

    #[test]
    fn row_reduce_amax_declines_without_u32_atomics() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let amax_stage = add_rms_norm_stage(&h100, 4, 256, true, true, true, false, plain);
        let preparer = StagePreparer::new();

        let no_features = devices::lacking_every_feature(h100);
        assert!(preparer.all_settings(&no_features, &amax_stage).is_empty());
        assert_eq!(
            preparer
                .prepare(
                    &no_features,
                    &amax_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect_err("amax declines without atomic support"),
            super::ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED
        );
    }

    #[test]
    fn row_reduce_amax_declines_on_encoded_stores() {
        use cubecl::quant::scheme::{BlockScale, BlockSize, ScaleDtype};

        let h100 = devices::h100();
        let preparer = StagePreparer::new();
        let per_row_fp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        let encoded_amax = add_rms_norm_stage(&h100, 4, 256, true, true, true, false, per_row_fp8);
        assert!(preparer.all_settings(&h100, &encoded_amax).is_empty());
        assert_eq!(
            preparer
                .prepare(
                    &h100,
                    &encoded_amax,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect_err("encoded store + amax declines"),
            super::ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE
        );
    }

    #[test]
    fn encoded_row_reduce_with_plain_side_out_prepares_in_cube_scope() {
        use cubecl::quant::scheme::{BlockScale, BlockSize, ScaleDtype};

        let h100 = devices::h100();
        let preparer = StagePreparer::new();
        let per_row_fp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        let encoded_side = add_rms_norm_stage(&h100, 4, 256, true, true, false, false, per_row_fp8);
        let prepared = preparer
            .prepare(
                &h100,
                &encoded_side,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("encoded store with plain side_out prepares in cube scope");
        assert!(!prepared.supports_sink);
    }

    #[test]
    fn row_reduce_declines_two_distinct_pre_reduce_reads() {
        let h100 = devices::h100();
        let mut two_reads = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = two_reads.input(&[M, K]);
        let r = two_reads.input(&[M, K]);
        let added = two_reads.map(MapOp::Add, &[x, r]);
        let row_max = two_reads.reduce(added, Monoid::Max, &[K]);
        let t0 = two_reads.map(MapOp::Sub, &[added, row_max]);
        let out = two_reads.map(MapOp::Add, &[t0, x]);
        two_reads.output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            two_reads,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        assert!(
            !super::RowReduceSpecs::extract(&stage)
                .unwrap_err()
                .is_broken()
        );
    }

    #[test]
    fn row_reduce_declines_epilogue_read_mismatching_side_out() {
        let h100 = devices::h100();
        let mut mismatch = ProblemComposition::new(Space::new(&[(M, 4), (K, 64)]));
        let x = mismatch.input(&[M, K]);
        let r = mismatch.input(&[M, K]);
        let added = mismatch.map(MapOp::Add, &[x, r]);
        let row_max = mismatch.reduce(added, Monoid::Max, &[K]);
        let out = mismatch.map(MapOp::Sub, &[x, row_max]);
        mismatch.output(added).output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            mismatch,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(r, F32),
                OperandBindingSpec::plain(added, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        assert!(
            !super::RowReduceSpecs::extract(&stage)
                .unwrap_err()
                .is_broken()
        );
    }
}
