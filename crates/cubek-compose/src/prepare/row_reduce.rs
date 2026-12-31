//! Pure structural extraction and scope-indexed launch preparation for generic fused
//! `Map* -> Reduce(Monoid) -> Map*` row-reduction stages, whose row may be the sum of two inputs.

use core::num::NonZeroUsize;

use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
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
const ROW_ELEMENT_MISMATCH: &str =
    "row-reduce addend and sum are plain tensors of the primary input element";
const OUTPUT_ELEMENT_MISMATCH: &str =
    "plain row-reduce output element must match the input floating-point element";
const EMPTY_ROW_DIM: &str = "row-reduce requires a non-empty reduced dimension";
const TOO_MANY_STEPS: &str = "row-reduce stage exceeds MapProgram step capacity";
/// Decline reason when a plane-scope row reduction is asked to write through an encoded store.
pub const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane row reduction requires a plain output store; encoded stores require cube scope";
const UNSUPPORTED_ROW_AMAX: &str =
    "a row reduce records one amax, of its whole written output, stored plain";
/// Decline reason when the device cannot raise the word of a row reduce's amax.
pub const ROW_AMAX_NEEDS_ATOMICS: &str =
    "a row reduce's amax needs global u32 atomic load, store, min and max";
const UNSUPPORTED_ROW_DOT: &str =
    "stage does not match a float Map(Mul) -> Reduce(Sum) trailing-dimension row dot product";
const EMPTY_ROW_DOT_ROWS: &str = "row dot product requires non-zero row extents";

const LOAD_INPUT_COUNT: usize = 2;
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
    /// Floating-point element type shared by primary, addend and auxiliary inputs.
    pub element: ElemType,
    /// The output receiving the row as held, where the stage writes the sum of its two inputs.
    sum: Option<TensorId>,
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
    /// [`RowStore`] output scheme. The row may be an `Add` of two inputs nothing else reads, and
    /// that sum may be a second output. A [`FiniteMaxAbs`](Algebra::FiniteMaxAbs) over every
    /// dimension of the written output, stored plain, is its amax.
    ///
    /// Whatever the graph's input order, a launch binds the row as `in0`, its weight as `in1`, the
    /// second input of the `Add` as `in2` and the sum as `aux_out`.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let amax = find_amax(stage)?;
        let reduce = find_unique_monoid_reduce(stage, amax)?;
        let add = find_leading_add(stage, reduce.index)?;
        let (out_id, sum) = classify_outputs(stage, add, amax)?;
        let out_operand = extractor.extract_operand(out_id, UNSUPPORTED_ROW_REDUCE)?;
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

        let (primary, aux, scalar) =
            classify_external_inputs(stage, &extractor, row_dims, reduce.dim, add)?;
        let element = validate_input_elements(&extractor, primary.id, aux)?;
        for id in add.map(|add| add.addend_id).into_iter().chain(sum) {
            validate_row_operand(&extractor, id, row_dims, element)?;
        }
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
        let plain_output = store == RowStore::Plain && !out_binding.is_tiled;
        amax.map_or(Ok(()), |amax| {
            validate_amax(stage, &extractor, amax, out_id, row_dims, plain_output)
        })?;

        let program = compile_row_reduce_program(
            stage,
            &extractor,
            &reduce,
            add,
            sum.is_some(),
            amax,
            primary.id,
            aux.map(|spec| spec.id),
            scalar,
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
            sum,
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
            RowReduceOperand::active_with_aux(self.program.has_aux_input),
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
        let row_stream = stream(rows * self.dim_count);
        let addend = self.program.load.map(|_| row_stream);
        let aux = self.program.has_aux_input.then(|| stream(self.dim_count));
        let sum = self.sum.map(|_| row_stream);
        RowStorePreparer::cube_staging_plain(
            (ops * rows * self.dim_count) as f64,
            [Some(row_stream), addend, aux]
                .into_iter()
                .flatten()
                .collect(),
            [Some(row_stream), sum].into_iter().flatten().collect(),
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
        check_amax_atomics(hw, specs.program)?;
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
                supports_sink: !specs.program.writes_amax,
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
        check_amax_atomics(hw, specs.program)?;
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
            supports_sink: !specs.program.writes_amax,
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
            supports_sink: !specs.program.writes_amax,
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

fn check_amax_atomics(hw: &Hardware, program: RowReduceProgram) -> Result<(), Decline> {
    let word = Type::atomic(ElemType::UInt(UIntKind::U32));
    let raises = hw
        .properties
        .atomic_type_usage(word)
        .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax);
    if program.writes_amax && !raises {
        return Err(Decline::Unserved {
            why: ROW_AMAX_NEEDS_ATOMICS,
        });
    }
    Ok(())
}

/// The `FiniteMaxAbs` of a stage, which the row reduce records as it writes.
#[derive(Debug, Clone, Copy)]
struct AmaxNode<'a> {
    index: usize,
    source_id: TensorId,
    out_id: TensorId,
    dims: &'a [Dimension],
}

fn find_amax(stage: &StagePlan) -> Result<Option<AmaxNode<'_>>, Decline> {
    let mut found = stage
        .problem
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(index, node)| amax_node(index, node));
    let first = found.next();
    match found.next() {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_AMAX,
        }),
        None => Ok(first),
    }
}

fn amax_node(index: usize, node: &ProblemNode) -> Option<AmaxNode<'_>> {
    let reduce = node.problem.as_reduce()?;
    let (Algebra::FiniteMaxAbs, None) = (reduce.algebra, reduce.runtime_k_input) else {
        return None;
    };
    let (source_id, out_id) = node.unary_io()?;
    Some(AmaxNode {
        index,
        source_id,
        out_id,
        dims: reduce.dims,
    })
}

fn validate_amax(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    amax: AmaxNode<'_>,
    out_id: TensorId,
    row_dims: &[Dimension],
    plain_output: bool,
) -> Result<(), Decline> {
    let whole_output = amax.source_id == out_id
        && amax.dims.len() == row_dims.len()
        && row_dims.iter().all(|dim| amax.dims.contains(dim));
    if !(whole_output && plain_output && stage.problem.outputs().contains(&amax.out_id)) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_AMAX,
        });
    }
    let word = extractor.extract_operand(amax.out_id, UNSUPPORTED_ROW_AMAX)?;
    word.require_dims(&[], UNSUPPORTED_ROW_AMAX)?;
    word.native_elem_matching(ElemType::Float(FloatKind::F32), UNSUPPORTED_ROW_AMAX)?;
    Ok(())
}

struct ReduceNodeInfo {
    index: usize,
    monoid: Monoid,
    dim: Dimension,
    in_id: TensorId,
    out_id: TensorId,
}

fn find_unique_monoid_reduce(
    stage: &StagePlan,
    amax: Option<AmaxNode<'_>>,
) -> Result<ReduceNodeInfo, Decline> {
    let mut found: Option<ReduceNodeInfo> = None;
    let amax_at = amax.map(|amax| amax.index);
    let others = stage
        .problem
        .nodes()
        .iter()
        .enumerate()
        .filter(|&(index, _)| Some(index) != amax_at);
    for (index, node) in others {
        record_monoid_reduce_node(index, node, &mut found)?;
    }
    found.ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })
}

fn record_monoid_reduce_node(
    index: usize,
    node: &ProblemNode,
    found: &mut Option<ReduceNodeInfo>,
) -> Result<(), Decline> {
    let Some(reduce) = node.problem.as_reduce() else {
        return node.problem.as_map().map(|_| ()).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    let (Algebra::Monoid(monoid), None, [dim]) =
        (reduce.algebra, reduce.runtime_k_input, reduce.dims)
    else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    };
    let (in_id, out_id) = node.unary_io().ok_or(Decline::Unserved {
        why: UNSUPPORTED_ROW_REDUCE,
    })?;
    let info = ReduceNodeInfo {
        index,
        monoid,
        dim: *dim,
        in_id,
        out_id,
    };
    match found.replace(info) {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
        None => Ok(()),
    }
}

/// An `Add` of two stage inputs ahead of the reduction, which the row is loaded as.
#[derive(Debug, Clone, Copy)]
struct LeadingAdd {
    index: usize,
    primary_id: TensorId,
    addend_id: TensorId,
    sum_id: TensorId,
}

fn find_leading_add(stage: &StagePlan, reduce_index: usize) -> Result<Option<LeadingAdd>, Decline> {
    let mut adds = stage.problem.nodes()[..reduce_index]
        .iter()
        .enumerate()
        .filter_map(|(index, node)| add_of_inputs(stage, index, node));
    let first = adds.next();
    match adds.next() {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
        None => Ok(first),
    }
}

fn add_of_inputs(stage: &StagePlan, index: usize, node: &ProblemNode) -> Option<LeadingAdd> {
    node.problem.as_map().filter(|&op| op == MapOp::Add)?;
    let (primary_id, addend_id, sum_id) = node.binary_io()?;
    let inputs = stage.problem.inputs();
    let both =
        primary_id != addend_id && inputs.contains(&primary_id) && inputs.contains(&addend_id);
    both.then_some(LeadingAdd {
        index,
        primary_id,
        addend_id,
        sum_id,
    })
}

/// The row-reduced output and, where the stage writes it, the sum: any output past them and the
/// amax declines.
fn classify_outputs(
    stage: &StagePlan,
    add: Option<LeadingAdd>,
    amax: Option<AmaxNode<'_>>,
) -> Result<(TensorId, Option<TensorId>), Decline> {
    let outputs = stage.problem.outputs();
    let sum = add
        .map(|add| add.sum_id)
        .filter(|sum| outputs.contains(sum));
    let amax = amax.map(|amax| amax.out_id);
    let mut others = outputs
        .iter()
        .copied()
        .filter(|&id| Some(id) != sum && Some(id) != amax);
    match (others.next(), others.next()) {
        (Some(out), None) => Ok((out, sum)),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
    }
}

fn validate_row_operand(
    extractor: &StageExtractor<'_>,
    id: TensorId,
    row_dims: &[Dimension],
    element: ElemType,
) -> Result<(), Decline> {
    let operand = extractor.extract_operand(id, UNSUPPORTED_ROW_REDUCE)?;
    operand.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    let binding = operand.native_elem_matching(element, ROW_ELEMENT_MISMATCH)?;
    match binding.scheme.levels().next() {
        None => Ok(()),
        Some(_) => Err(Decline::Unserved {
            why: ROW_ELEMENT_MISMATCH,
        }),
    }
}

fn classify_external_inputs<'a>(
    stage: &'a StagePlan,
    extractor: &StageExtractor<'a>,
    row_dims: &[Dimension],
    reduce_dim: Dimension,
    add: Option<LeadingAdd>,
) -> Result<(&'a OperandSpec, Option<&'a OperandSpec>, Option<TensorId>), Decline> {
    let primary = add
        .map(|add| extractor.extract_operand(add.primary_id, UNSUPPORTED_ROW_REDUCE))
        .transpose()?;
    let mut tensors: Vec<ExtractedOperand<'a>> = primary.into_iter().collect();
    let mut scalar: Option<TensorId> = None;
    let summed = add.map(|add| [add.primary_id, add.addend_id]);
    let others = stage
        .problem
        .inputs()
        .iter()
        .filter(|id| !summed.is_some_and(|summed| summed.contains(id)));
    for &id in others {
        let operand = extractor.extract_operand(id, UNSUPPORTED_ROW_REDUCE)?;
        push_external_input(operand, &mut tensors, &mut scalar)?;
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
    primary.require_dims(row_dims, UNSUPPORTED_ROW_REDUCE)?;
    if let Some(aux_op) = aux
        && (aux_op.spec.dims.last().copied() != Some(reduce_dim)
            || !aux_op.spec.dims.iter().all(|dim| row_dims.contains(dim)))
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    Ok((primary.spec, aux.map(|op| op.spec), scalar))
}

fn push_external_input<'a>(
    operand: ExtractedOperand<'a>,
    tensors: &mut Vec<ExtractedOperand<'a>>,
    scalar: &mut Option<TensorId>,
) -> Result<(), Decline> {
    if operand.non_scalar_dims(UNSUPPORTED_ROW_REDUCE).is_ok() {
        tensors.push(operand);
        return Ok(());
    }
    match scalar.replace(operand.spec.id) {
        Some(_) => Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        }),
        None => Ok(()),
    }
}

fn validate_input_elements(
    extractor: &StageExtractor<'_>,
    primary_id: TensorId,
    aux: Option<&OperandSpec>,
) -> Result<ElemType, Decline> {
    let primary_binding = extractor
        .extract_operand(primary_id, UNSUPPORTED_ROW_REDUCE)?
        .binding_or(UNSUPPORTED_ROW_REDUCE)?;
    let elem = RowStorePreparer::require_float(primary_binding.storage_elem, NON_FLOAT_ELEMENT)?;
    let Some(aux_spec) = aux else {
        return Ok(elem);
    };
    let aux_op = extractor.extract_operand(aux_spec.id, UNSUPPORTED_ROW_REDUCE)?;
    aux_op.binding_or(UNSUPPORTED_ROW_REDUCE)?;
    aux_op.elem_matching(elem, AUX_ELEMENT_MISMATCH)?;
    Ok(elem)
}

#[allow(clippy::too_many_arguments, reason = "internal program compiler")]
fn compile_row_reduce_program(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    reduce: &ReduceNodeInfo,
    add: Option<LeadingAdd>,
    writes_held: bool,
    amax: Option<AmaxNode<'_>>,
    primary_id: TensorId,
    aux_id: Option<TensorId>,
    scalar_id: Option<TensorId>,
    row_dims: &[Dimension],
    reduced_dims: &[Dimension],
    out_id: TensorId,
) -> Result<RowReduceProgram, Decline> {
    let nodes = stage.problem.nodes();
    let load = add.map(compile_load).transpose()?;
    let row_id = add.map_or(primary_id, |add| add.sum_id);
    let added_at = add.map(|add| add.index);
    let prologue = compile_prologue(
        nodes[..reduce.index]
            .iter()
            .enumerate()
            .filter(|&(index, _)| Some(index) != added_at)
            .map(|(_, node)| node),
        extractor,
        row_id,
        row_dims,
        reduce.in_id,
    )?;

    let mut scalar_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let mut scalar_ids: Vec<TensorId> = vec![reduce.out_id];
    let mut epilogue_nodes: Vec<(MapOp, &ProblemNode, TensorId)> = Vec::new();
    let amax_at = amax.map(|amax| amax.index);
    let post_reduce = nodes
        .iter()
        .enumerate()
        .skip(reduce.index + 1)
        .filter(|&(index, _)| Some(index) != amax_at);
    for (_, node) in post_reduce {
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

    let (epilogue, selected_post_scalar, has_aux_input) =
        compile_epilogue(&epilogue_nodes, row_id, aux_id, &scalar_ids, out_id)?;
    if aux_id.is_some() && !has_aux_input {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }
    let (scalar_post, has_scalar_input) = compile_scalar_post(
        &scalar_nodes,
        reduce.out_id,
        scalar_id,
        reduce.dim,
        selected_post_scalar,
    )?;
    if scalar_id.is_some() && !has_scalar_input {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_ROW_REDUCE,
        });
    }

    Ok(RowReduceProgram {
        monoid: reduce.monoid,
        load,
        writes_held,
        writes_amax: amax.is_some(),
        prologue,
        scalar_post,
        epilogue,
        has_aux_input,
        has_scalar_input,
    })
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

fn compile_load(add: LeadingAdd) -> Result<MapProgram, Decline> {
    let values = [
        (add.primary_id, MapOperand::Input(0)),
        (add.addend_id, MapOperand::Input(1)),
    ];
    let step = RowStorePreparer::compile_map_step(
        MapOp::Add,
        &[add.primary_id, add.addend_id],
        UNSUPPORTED_ROW_REDUCE,
        |id| RowStorePreparer::lookup_map_operand(&values, id, UNSUPPORTED_ROW_REDUCE),
    )?;
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let idx = RowStorePreparer::push_map_step(&mut steps, &mut step_count, step, TOO_MANY_STEPS)?;
    RowStorePreparer::finish_map_program(
        LOAD_INPUT_COUNT,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        MapOperand::Step(idx),
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )
}

fn compile_prologue<'a>(
    nodes: impl Iterator<Item = &'a ProblemNode>,
    extractor: &StageExtractor<'_>,
    row_id: TensorId,
    row_dims: &[Dimension],
    reduce_in_id: TensorId,
) -> Result<MapProgram, Decline> {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let mut step_count = 0usize;
    let mut values: Vec<(TensorId, MapOperand)> = vec![(row_id, MapOperand::Input(0))];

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
    RowStorePreparer::finish_map_program(
        PROLOGUE_INPUT_COUNT,
        [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        steps,
        step_count,
        target,
        false,
        TOO_MANY_STEPS,
        UNSUPPORTED_ROW_REDUCE,
    )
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
    row_id: TensorId,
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
    let mut values: Vec<(TensorId, MapOperand)> = vec![(row_id, MapOperand::Input(0))];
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
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{
        BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubecl::tile::launch::Decline;
    use cubecl::tile::{Monoid, Space};
    use cubek_microkernel::map::{MapOperand, MapStepOp};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::{OperandBindingSpec, TensorId};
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

    /// The graphs that add two rows ahead of a norm, each with one use the row reduce cannot
    /// honour.
    #[derive(Debug, Clone, Copy)]
    enum Unhonoured {
        AddendReadAgain,
        PrimaryReadAgain,
        SecondAdd,
        ThirdOutput,
        SumAlone,
        SumInAnotherElement,
        SumScaled,
    }

    fn per_row_fp8() -> QuantScheme {
        QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)])
    }

    fn residual_extraction(graph: Option<Unhonoured>) -> Result<super::RowReduceSpecs, Decline> {
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let other = matches!(graph, Some(Unhonoured::SecondAdd)).then(|| pc.input(&[M, K]));
        let added = pc.map(MapOp::Add, &[x, r]);
        let row = match other {
            Some(other) => pc.map(MapOp::Add, &[added, other]),
            None => added,
        };
        let sq = pc.map(MapOp::Mul, &[row, row]);
        let total = pc.reduce(sq, Monoid::Sum, &[K]);
        let eps = pc.scalar();
        let rsqrt = pc.map(MapOp::RsqrtEps, &[total, eps]);
        let scaled = match graph {
            Some(Unhonoured::AddendReadAgain) => r,
            Some(Unhonoured::PrimaryReadAgain) => x,
            _ => row,
        };
        let out = pc.map(MapOp::Mul, &[scaled, rsqrt]);
        let normed = (!matches!(graph, Some(Unhonoured::SumAlone))).then_some(out);
        let third = matches!(graph, Some(Unhonoured::ThirdOutput)).then_some(sq);
        for output in normed.into_iter().chain([added]).chain(third) {
            pc.output(output);
        }
        let sum_element = match graph {
            Some(Unhonoured::SumInAnotherElement) => F32,
            _ => F16,
        };
        let added_binding = match graph {
            Some(Unhonoured::SumScaled) => OperandBindingSpec::stored(added, F16, per_row_fp8()),
            _ => OperandBindingSpec::plain(added, sum_element),
        };
        let mut bindings = vec![
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(r, F16),
            added_binding,
        ];
        let others = other.into_iter().chain(normed).chain(third);
        bindings.extend(others.map(|id| OperandBindingSpec::plain(id, F16)));
        let plan = ExecutionPlan::plan(&hw, pc, &bindings).expect("residual norm compiles");
        assert_eq!(plan.stages().len(), 1);
        super::RowReduceSpecs::extract(&plan.stages()[0])
    }

    #[test]
    fn a_leading_add_is_the_row_and_its_sum_the_second_output() {
        let specs = residual_extraction(None).expect("the residual norm extracts");

        assert!(specs.program.load.is_some() && specs.sum.is_some());
    }

    #[test]
    fn the_addend_and_the_sum_are_estimated_as_traffic() {
        let specs = residual_extraction(None).expect("the residual norm extracts");

        let staging = specs.cube_staging(1, 128);

        assert_eq!((staging.reads.len(), staging.writes.len()), (2, 2));
    }

    #[test]
    fn a_graph_the_residual_row_reduce_half_runs_declines() {
        for graph in [
            Unhonoured::AddendReadAgain,
            Unhonoured::PrimaryReadAgain,
            Unhonoured::SecondAdd,
            Unhonoured::ThirdOutput,
            Unhonoured::SumAlone,
            Unhonoured::SumInAnotherElement,
            Unhonoured::SumScaled,
        ] {
            let declined = residual_extraction(Some(graph));

            assert!(
                declined.is_err_and(|why| !why.is_broken()),
                "{graph:?} extracts"
            );
        }
    }

    /// Where a norm's amax graph departs from the one the row reduce records.
    #[derive(Debug, Clone, Copy)]
    enum Misread {
        OfSum,
        OfIntermediate,
        Twice,
        OfPackedStore,
    }

    fn packed(out: TensorId) -> OperandBindingSpec {
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let (elem, scheme) = store.try_into_quant_scheme().unwrap().unwrap();
        OperandBindingSpec::stored(out, elem, scheme)
    }

    fn amax_norm_plan(graph: Option<Misread>) -> ExecutionPlan {
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let added = pc.map(MapOp::Add, &[x, r]);
        let sq = pc.map(MapOp::Mul, &[added, added]);
        let total = pc.reduce(sq, Monoid::Sum, &[K]);
        let eps = pc.scalar();
        let rsqrt = pc.map(MapOp::RsqrtEps, &[total, eps]);
        let normed = pc.map(MapOp::Mul, &[added, rsqrt]);
        let weight = pc.input(&[K]);
        let out = pc.map(MapOp::Mul, &[normed, weight]);
        let read = match graph {
            Some(Misread::OfSum) => added,
            Some(Misread::OfIntermediate) => normed,
            _ => out,
        };
        let amax = pc.reduce(read, Algebra::FiniteMaxAbs, &[M, K]);
        let twice = matches!(graph, Some(Misread::Twice))
            .then(|| pc.reduce(out, Algebra::FiniteMaxAbs, &[M, K]));
        for output in [out, added, amax].into_iter().chain(twice) {
            pc.output(output);
        }
        let out_binding = match graph {
            Some(Misread::OfPackedStore) => packed(out),
            _ => OperandBindingSpec::plain(out, F16),
        };
        let mut bindings = vec![
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(r, F16),
            OperandBindingSpec::plain(added, F16),
            OperandBindingSpec::plain(weight, F16),
            out_binding,
        ];
        let words = [amax].into_iter().chain(twice);
        bindings.extend(words.map(|id| OperandBindingSpec::plain(id, F32)));
        ExecutionPlan::plan(&hw, pc, &bindings).expect("the amax norm compiles")
    }

    fn amax_extraction(graph: Option<Misread>) -> Result<super::RowReduceSpecs, Decline> {
        let plan = amax_norm_plan(graph);
        assert_eq!(plan.stages().len(), 1, "{graph:?}");
        super::RowReduceSpecs::extract(&plan.stages()[0])
    }

    #[test]
    fn a_finite_amax_of_the_written_output_is_recorded() {
        let specs = amax_extraction(None).expect("the amax norm extracts");

        assert!(specs.program.writes_amax && specs.sum.is_some());
    }

    #[test]
    fn an_amax_the_row_reduce_does_not_record_declines() {
        for graph in [
            Misread::OfIntermediate,
            Misread::Twice,
            Misread::OfPackedStore,
        ] {
            let declined = amax_extraction(Some(graph));

            assert_eq!(
                declined.err(),
                Some(Decline::Unserved {
                    why: super::UNSUPPORTED_ROW_AMAX
                }),
                "{graph:?}"
            );
        }
    }

    /// The sum's amax is ready before the row's squares are reduced, so the fuser orders it there
    /// and the second reduction starts a stage of its own.
    #[test]
    fn an_amax_of_the_sum_splits_the_stage_and_none_records_it() {
        let plan = amax_norm_plan(Some(Misread::OfSum));

        let extracted = plan.stages().iter().map(super::RowReduceSpecs::extract);
        let recorded: Vec<bool> = extracted
            .map(|specs| specs.is_ok_and(|specs| specs.program.writes_amax))
            .collect();

        assert_eq!(recorded, [false, false]);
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
}
