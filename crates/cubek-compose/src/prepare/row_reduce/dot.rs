//! Pure structural extraction and plane-scope launch preparation for standalone
//! `Map(Mul) -> Reduce(Sum)` trailing-dimension row dot-product stages.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, RowDotOperand, RowDotWorkItem,
};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{GlobalStream, KernelEstimate, Microkernel};
use cubek_std::operand::TensorId;
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::problem::MapOp;
use crate::settings::{PlaneCompositionSettings, PlaneStageSettings, RowDotSettings};

const UNSUPPORTED_ROW_DOT: &str =
    "stage does not match a float Map(Mul) -> Reduce(Sum) trailing-dimension row dot product";
const EMPTY_ROW_DOT_ROWS: &str = "row dot product requires non-zero row extents";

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

/// Pure launch preparer for plane-scope row dot-product stages.
pub struct RowDotPreparer;

impl RowDotPreparer {
    /// Prepares a plane-scope unit-per-row dot-product `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `hw` lacks a committed plane width, `reduce_count == 0`, or the
    /// launch grid or `contract` cannot fit.
    pub fn prepare_plane(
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
    estimate: &mut KernelEstimate,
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

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Monoid, Space};
    use cubek_microkernel::dual_contract::{B, DV, G, KV, Q};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{PlaneCompositionSettings, ScopeSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn row_dot_reduce_classifies_and_prepares_on_plane() {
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
