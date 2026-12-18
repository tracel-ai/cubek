//! Shared stage-operand extraction, dynamic-dimension tagging, alignment, and sink validation.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{CubeOrder, UnitCube};
use cubecl::tile::{Dimension, Partitioning};
use cubek_std::Hardware;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::planning::{ProblemNode, StagePlan};

/// Read-only view over a [`StagePlan`] providing shared structural extraction and alignment queries.
#[derive(Clone, Copy)]
pub struct StageExtractor<'a> {
    stage: &'a StagePlan,
}

impl<'a> StageExtractor<'a> {
    /// Wraps `stage` for extraction queries.
    pub const fn new(stage: &'a StagePlan) -> Self {
        Self { stage }
    }

    /// Returns the sole node of `stage`, or [`Decline::Unserved`] with `why`.
    pub fn single_node(&self, why: &'static str) -> Result<&'a ProblemNode, Decline> {
        match self.stage.problem.nodes() {
            [node] => Ok(node),
            _ => Err(Decline::Unserved { why }),
        }
    }

    /// Looks up operand metadata for `id`, returning [`Decline::Unserved`] with `why` if absent.
    pub fn operand(&self, id: TensorId, why: &'static str) -> Result<&'a OperandSpec, Decline> {
        self.stage
            .problem
            .operands()
            .iter()
            .find(|spec| spec.id == id)
            .ok_or(Decline::Unserved { why })
    }

    /// Finds the optional runtime binding specification for `id`.
    pub fn binding(&self, id: TensorId) -> Option<&'a OperandBindingSpec> {
        self.stage.bindings.iter().find(|spec| spec.id == id)
    }

    /// Sums the aligned byte sizes of all non-retained scratch buffers in the stage.
    pub fn workspace_bytes(&self) -> usize {
        self.stage
            .scratch
            .iter()
            .filter(|spec| !spec.is_arrival_counter)
            .fold(0usize, |acc, spec| {
                let align = spec.alignment_bytes.max(1);
                let bytes = spec.element_count.saturating_mul(spec.elem.size().max(1));
                acc.saturating_add(bytes.next_multiple_of(align))
            })
    }

    /// Applies dense-row alignment requirements from every non-scalar stage boundary binding to
    /// `operand`.
    pub fn apply_binding_alignment<O: Copy + Eq>(
        &self,
        vectorization: &mut Vectorization<O>,
        operand: O,
        element: ElemType,
    ) {
        let elem_bytes = element.size().max(1);
        for binding in &self.stage.bindings {
            if !self.is_non_scalar_boundary(binding.id) {
                continue;
            }
            Self::apply_single_binding_alignment(vectorization, operand, binding, elem_bytes);
        }
    }

    /// Applies dense-row alignment requirements from a single `binding` to `operand`.
    pub fn apply_single_binding_alignment<O: Copy + Eq>(
        vectorization: &mut Vectorization<O>,
        operand: O,
        binding: &OperandBindingSpec,
        elem_bytes: usize,
    ) {
        if binding.alignment_bytes > 0 {
            require_byte_alignment(vectorization, operand, binding.alignment_bytes, elem_bytes);
        } else {
            require_placement_alignment(vectorization, operand, binding, elem_bytes);
        }
    }

    /// Returns a clone of `partitioning` with `dynamic` marked as runtime-dynamic dimensions.
    pub fn with_dynamic_dims(partitioning: &Partitioning, dynamic: &[Dimension]) -> Partitioning {
        Partitioning::new(
            partitioning.space().clone().with_dynamic(dynamic),
            partitioning.levels().to_vec(),
        )
    }

    /// Splits `target_units` into `(plane_width, unit_cube)` bounded by `hw`'s dispatch plane size.
    pub fn unit_cube(hw: &Hardware, target_units: u32) -> (u32, UnitCube) {
        let dispatch_plane = hw.dispatch_plane_size().max(1);
        let plane_width = target_units.min(dispatch_plane).max(1);
        let plane_count = (target_units / plane_width).max(1) as usize;
        (
            plane_width,
            UnitCube {
                plane_unit_count: plane_width as usize,
                plane_count,
            },
        )
    }
}

impl<'a> StageExtractor<'a> {
    fn is_non_scalar_boundary(&self, id: TensorId) -> bool {
        let problem = &self.stage.problem;
        let is_boundary = problem.inputs().contains(&id) || problem.outputs().contains(&id);
        let is_scalar = problem
            .operands()
            .iter()
            .any(|spec| spec.id == id && spec.is_scalar);
        is_boundary && !is_scalar
    }
}

fn require_byte_alignment<O: Copy + Eq>(
    vectorization: &mut Vectorization<O>,
    operand: O,
    alignment_bytes: u32,
    elem_bytes: usize,
) {
    let elems = (alignment_bytes as usize) / elem_bytes;
    let alignment = ElemAlignment::dense_rows(elems.max(1));
    vectorization.require(VectorRequirement::Aligned { operand, alignment });
}

fn require_placement_alignment<O: Copy + Eq>(
    vectorization: &mut Vectorization<O>,
    operand: O,
    binding: &OperandBindingSpec,
    elem_bytes: usize,
) {
    let start = ElemAlignment::at_start(binding.placement.start_bytes, elem_bytes);
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: binding.placement.elem_alignment,
    });
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: start,
    });
}

/// Output-shape and capability parameters used to validate an optional [`SinkContract`].
#[derive(Clone, Copy)]
pub struct StageSinkCheck {
    /// Execution scope emitting the output.
    pub scope: Scope,
    /// Output vector width, in elements.
    pub width_count: usize,
    /// Total number of logical output elements.
    pub element_count: usize,
    /// Size in bytes of one output storage element.
    pub elem_size_bytes: usize,
    /// Cube traversal order used to emit the output.
    pub cube_order: CubeOrder,
    /// Whether the stage can write directly into a fused sink.
    pub supports_sink: bool,
    /// Whether the stage supports region handoff into a downstream consumer.
    pub supports_region_handoff: bool,
}

impl StageSinkCheck {
    /// Constructs a row-major sink check without region handoff.
    pub const fn row_major(
        scope: Scope,
        width_count: usize,
        element_count: usize,
        elem_size_bytes: usize,
        supports_sink: bool,
    ) -> Self {
        Self {
            scope,
            width_count,
            element_count,
            elem_size_bytes,
            cube_order: CubeOrder::RowMajor,
            supports_sink,
            supports_region_handoff: false,
        }
    }

    /// Builds a [`SinkOutputShape`] and validates `contract` against `hw` and `grid` when present.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `contract` is violated on `hw`.
    pub fn validate(
        self,
        hw: &Hardware,
        grid: &Grid,
        contract: Option<&SinkContract>,
    ) -> Result<SinkOutputShape, Decline> {
        let output_shape = SinkOutputShape {
            width_count: self.width_count,
            element_count: self.element_count,
            elem_size_bytes: self.elem_size_bytes,
            cube_dim: grid.launch.cube_dim,
            cube_count: grid.launch.cube_count.clone(),
            cube_order: self.cube_order,
        };
        if let Some(sink_contract) = contract {
            let validation = SinkValidationInput {
                contract: *sink_contract,
                output_shape: output_shape.clone(),
                base_shared_memory_bytes: grid.shared_memory,
                scope: self.scope,
                supports_sink: self.supports_sink,
                has_uniform_control_flow: true,
                supports_region_handoff: self.supports_region_handoff,
            };
            SinkValidator::new()
                .validate(hw, &validation)
                .map_err(SinkError::into_decline)?;
        }
        Ok(output_shape)
    }
}
