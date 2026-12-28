//! Shared stage-operand extraction, dynamic-dimension tagging, alignment, and launch finalization.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Dimension, Partitioning};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::contract_meta::ContractBindMeta;
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::planning::{MicrokernelNode, ProblemNode, StagePlan};
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::WorkspaceLayout;

/// Additional blueprint and sink metadata passed to [`StageExtractor::finalize_stage_meta`].
pub struct StageBlueprintMeta {
    /// Shared-memory stage storage layout for the blueprint.
    pub storage: cubecl::tile::StageStorage,
    /// Number of tile slots allocated in shared memory.
    pub tile_slot_count: u16,
    /// Settled `[in0, in1, out]` operand vector widths, when distinct from the single lane width.
    pub operand_widths: Option<[usize; 3]>,
    /// Whether output overhang masking is forced regardless of runtime extent.
    pub masks_out: bool,
    /// Cube traversal order reported to sink validation.
    pub cube_order: CubeOrder,
    /// Whether the stage stores outputs via TMA bulk tensor copies.
    pub uses_tma_store: bool,
    /// Whether the stage drains each cube's region whole for region handoff.
    pub supports_region_handoff: bool,
    /// Optional compiled partitioning placed in the blueprint when its extents differ from
    /// `launch.partitioning` (for example whole-rows padding).
    pub compiled_partitioning: Option<Partitioning>,
    /// Optional tiled-contraction runtime binding metadata settled during preparation.
    pub contract_meta: Option<Box<ContractBindMeta>>,
}

impl Default for StageBlueprintMeta {
    fn default() -> Self {
        Self {
            storage: cubecl::tile::StageStorage::STRIDED,
            tile_slot_count: 1,
            operand_widths: None,
            masks_out: false,
            cube_order: CubeOrder::RowMajor,
            uses_tma_store: false,
            supports_region_handoff: false,
            compiled_partitioning: None,
            contract_meta: None,
        }
    }
}

/// Dispatch geometry and sink capability parameters passed to [`StageExtractor::finalize_stage`].
pub struct StageLaunch {
    /// Execution scope hosting the kernel.
    pub scope: Scope,
    /// Full concrete partitioning before marking runtime-dynamic dimensions.
    pub partitioning: Partitioning,
    /// Cube resource footprint for the launch grid.
    pub resources: CubeResources,
    /// Settled vector width, in elements.
    pub lane_count: usize,
    /// Total logical output elements.
    pub output_element_count: usize,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Whether the stage can write directly into a fused sink.
    pub supports_sink: bool,
    /// Structured scratch buffer layout for multi-cube split stages, when required.
    pub workspace_layout: Option<WorkspaceLayout>,
}

/// Operand specification and optional runtime binding extracted for one tensor id.
#[derive(Clone, Copy)]
pub struct ExtractedOperand<'a> {
    /// Graph-level operand metadata.
    pub spec: &'a OperandSpec,
    /// Runtime physical binding specification, when present in the stage.
    pub binding: Option<&'a OperandBindingSpec>,
}

impl<'a> ExtractedOperand<'a> {
    /// Returns the runtime binding specification or [`Decline::Unserved`] with `why`.
    pub fn binding_or(&self, why: &'static str) -> Result<&'a OperandBindingSpec, Decline> {
        self.binding.ok_or(Decline::Unserved { why })
    }
}

/// Read-only view over a [`StagePlan`] providing shared structural extraction, alignment, and
/// launch finalization queries.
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

    /// Extracts operand metadata and optional runtime binding for `id`, returning
    /// [`Decline::Unserved`] with `why` if the operand is absent.
    pub fn extract_operand(
        &self,
        id: TensorId,
        why: &'static str,
    ) -> Result<ExtractedOperand<'a>, Decline> {
        let spec = self
            .stage
            .problem
            .operands()
            .iter()
            .find(|spec| spec.id == id)
            .ok_or(Decline::Unserved { why })?;
        Ok(ExtractedOperand {
            spec,
            binding: self.binding(id),
        })
    }

    /// Looks up operand metadata for `id` and checks that its dimensions match `expected`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when `id` is absent or its dimensions differ from
    /// `expected`.
    pub fn operand_with_dims(
        &self,
        id: TensorId,
        expected: &[Dimension],
        why: &'static str,
    ) -> Result<&'a OperandSpec, Decline> {
        let extracted = self.extract_operand(id, why)?;
        match extracted.spec.dims.as_slice() == expected {
            true => Ok(extracted.spec),
            false => Err(Decline::Unserved { why }),
        }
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
        }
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

    /// Applies binding alignment for `id` to `operand` when `stage` carries a binding for `id`.
    pub fn apply_optional_binding_alignment<O: Copy + Eq>(
        &self,
        vectorization: &mut Vectorization<O>,
        operand: O,
        id: TensorId,
        elem_bytes: usize,
    ) {
        if let Some(binding) = self.binding(id) {
            Self::apply_single_binding_alignment(vectorization, operand, binding, elem_bytes);
        }
    }

    /// Applies line-extent alignment and access requirements for `id` to `operand`, returning the
    /// resolved binding if present.
    pub fn apply_line_binding_alignment<O: Copy + Eq>(
        &self,
        vectorization: &mut Vectorization<O>,
        operand: O,
        id: TensorId,
        element: ElemType,
        line_extent: usize,
    ) -> Option<&'a OperandBindingSpec> {
        let binding = self.binding(id);
        match binding {
            Some(binding) => {
                apply_bound_line_alignment(vectorization, operand, binding, element, line_extent);
            }
            None => vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::dense_rows(line_extent.max(1)),
            }),
        }
        binding
    }

    /// Returns a clone of `partitioning` with `dynamic` marked as runtime-dynamic dimensions.
    pub fn with_dynamic_dims(partitioning: &Partitioning, dynamic: &[Dimension]) -> Partitioning {
        Partitioning::new(
            partitioning.space().clone().with_dynamic(dynamic),
            partitioning.levels().to_vec(),
        )
    }

    /// Validates and builds the launch [`Grid`] for `partitioning` and producer `resources`,
    /// adding any [`SinkContract::extra_shared_memory_bytes`] before checking device limits.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::SharedMemoryPastDevice`] or [`Decline::CubePastDevice`] when the grid
    /// including `contract`'s extra shared memory exceeds `hw`.
    pub fn grid_for_contract(
        hw: &Hardware,
        partitioning: &Partitioning,
        resources: CubeResources,
        contract: Option<&SinkContract>,
    ) -> Result<Grid, Decline> {
        let extra = contract.map_or(0, |c| c.extra_shared_memory_bytes);
        Grid::new(
            hw,
            partitioning,
            CubeResources {
                shared_memory: resources.shared_memory.saturating_add(extra),
                ..resources
            },
        )
    }

    /// Builds the grid, validates `contract`, optionally populates the estimate, marks
    /// `dynamic_dims` on the blueprint partitioning, and wraps `node` into a [`PreparedStage`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared stage finalizer unifying grid, sink validation, estimate, and blueprint"
    )]
    pub fn finalize_stage(
        &self,
        hw: &Hardware,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        launch: StageLaunch,
        dynamic_dims: &[Dimension],
        node: MicrokernelNode,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        self.finalize_stage_meta(
            hw,
            contract,
            include_estimate,
            launch,
            dynamic_dims,
            node,
            StageBlueprintMeta::default(),
            estimate_fn,
        )
    }

    /// As [`finalize_stage`](Self::finalize_stage), with explicit stage storage, tile-slot count,
    /// multi-operand vector widths, and forced output-masking flag.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared stage finalizer unifying grid, sink validation, estimate, and contraction blueprint metadata"
    )]
    pub fn finalize_stage_with(
        &self,
        hw: &Hardware,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        launch: StageLaunch,
        dynamic_dims: &[Dimension],
        node: MicrokernelNode,
        storage: cubecl::tile::StageStorage,
        tile_slot_count: u16,
        operand_widths: Option<[usize; 3]>,
        masks_out: bool,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let meta = StageBlueprintMeta {
            storage,
            tile_slot_count,
            operand_widths,
            masks_out,
            ..StageBlueprintMeta::default()
        };
        self.finalize_stage_meta(
            hw,
            contract,
            include_estimate,
            launch,
            dynamic_dims,
            node,
            meta,
            estimate_fn,
        )
    }

    /// As [`finalize_stage`](Self::finalize_stage), with full [`StageBlueprintMeta`] covering
    /// stage storage, cube order, TMA-store/region-handoff flags, and optional compiled
    /// partitioning override.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared stage finalizer unifying grid, sink validation, estimate, and blueprint metadata"
    )]
    pub fn finalize_stage_meta(
        &self,
        hw: &Hardware,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        launch: StageLaunch,
        dynamic_dims: &[Dimension],
        node: MicrokernelNode,
        meta: StageBlueprintMeta,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let grid = Self::grid_for_contract(hw, &launch.partitioning, launch.resources, contract)?;
        self.finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            dynamic_dims,
            node,
            meta,
            estimate_fn,
        )
    }

    /// Finalizes a stage whose [`Grid`] has already been validated against `hw` (for callers that
    /// run post-grid checks such as storage-tile verification before building the blueprint).
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `contract` validation declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared stage finalizer unifying pre-built grid, sink validation, estimate, and blueprint metadata"
    )]
    pub fn finalize_prepared_grid(
        &self,
        hw: &Hardware,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        grid: Grid,
        launch: StageLaunch,
        dynamic_dims: &[Dimension],
        node: MicrokernelNode,
        meta: StageBlueprintMeta,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let output_shape = validate_sink_output(hw, &grid, &launch, &meta, contract)?;
        let estimate = include_estimate.then(|| {
            let mut est = KernelEstimate::from(&grid);
            estimate_fn(&grid, &mut est);
            est
        });
        let concrete_space = launch.partitioning.space().clone();
        let kernel_partitioning = match meta.compiled_partitioning {
            Some(compiled) => compiled,
            None if dynamic_dims.is_empty() => launch.partitioning,
            None => Self::with_dynamic_dims(&launch.partitioning, dynamic_dims),
        };
        let blueprint = CompositionBlueprint::single_with(
            launch.scope,
            kernel_partitioning,
            node,
            meta.storage,
            meta.tile_slot_count,
            1,
        );
        let extra_bytes = launch
            .workspace_layout
            .map_or(0, |layout| layout.non_retained_bytes());
        Ok(PreparedStage {
            blueprint,
            concrete_space,
            grid,
            output_shape,
            operand_widths: meta.operand_widths,
            masks_out: meta.masks_out,
            uses_tma_store: meta.uses_tma_store,
            supports_sink: launch.supports_sink && !meta.uses_tma_store,
            supports_region_handoff: meta.supports_region_handoff,
            contract_meta: meta.contract_meta,
            workspace_bytes: self.workspace_bytes().saturating_add(extra_bytes),
            workspace_layout: launch.workspace_layout,
            estimate,
        })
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
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: ElemAlignment::dense_rows(elems.max(1)),
    });
}

fn apply_bound_line_alignment<O: Copy + Eq>(
    vectorization: &mut Vectorization<O>,
    operand: O,
    binding: &OperandBindingSpec,
    element: ElemType,
    line_extent: usize,
) {
    StageExtractor::apply_single_binding_alignment(
        vectorization,
        operand,
        binding,
        element.size().max(1),
    );
    vectorization.require(VectorRequirement::Access {
        operand,
        elements: line_extent,
    });
}

fn validate_sink_output(
    hw: &Hardware,
    grid: &Grid,
    launch: &StageLaunch,
    meta: &StageBlueprintMeta,
    contract: Option<&SinkContract>,
) -> Result<SinkOutputShape, Decline> {
    let output_shape = SinkOutputShape {
        width_count: launch.lane_count,
        element_count: launch.output_element_count,
        elem_size_bytes: launch.out_elem_size_bytes,
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: meta.cube_order,
    };
    let Some(sink_contract) = contract else {
        return Ok(output_shape);
    };
    let validation = SinkValidationInput {
        contract: *sink_contract,
        output_shape: output_shape.clone(),
        base_shared_memory_bytes: launch.resources.shared_memory,
        scope: launch.scope,
        supports_sink: launch.supports_sink && !meta.uses_tma_store,
        has_uniform_control_flow: true,
        supports_region_handoff: meta.supports_region_handoff,
    };
    SinkValidator::new()
        .validate(hw, &validation)
        .map_err(SinkError::into_decline)?;
    Ok(output_shape)
}

#[cfg(test)]
mod tests {
    use super::StageExtractor;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Vectorization;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_std::operand::{OperandBindingSpec, TensorId};
    use cubek_std::tensor::Placement;

    #[test]
    fn alignment_bytes_still_applies_placement_start_offset() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let mut binding =
            OperandBindingSpec::plain(TensorId::new(0), f32_elem).with_placement(Placement {
                elem_alignment: ElemAlignment::dense_rows(16),
                start_bytes: 4,
            });
        binding.alignment_bytes = 16;

        let mut vectorization = Vectorization::new();
        StageExtractor::apply_single_binding_alignment(
            &mut vectorization,
            0u8,
            &binding,
            f32_elem.size(),
        );
        assert_eq!(vectorization.width(0u8, |_| 4), 1);
    }
}
