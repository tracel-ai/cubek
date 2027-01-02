//! Shared stage-operand extraction, dynamic-dimension tagging, alignment, and launch finalization.

use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::operand::{
    OperandBindingSpec, OperandSpec, ProjectionKind, TensorId, WindowDirection,
};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::bind_meta::StageBindMeta;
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
    /// Optional pure stage binding metadata settled during preparation.
    pub bind_meta: Option<Box<StageBindMeta>>,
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
            bind_meta: None,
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

/// Borrowed view of a [`ProjectionKind::Windowed`] operand projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowedProjectionView<'a> {
    /// Stride along each windowed axis, in elements.
    pub stride_counts: &'a [usize],
    /// Dilation along each windowed axis, in elements.
    pub dilation_counts: &'a [usize],
    /// Padding along each windowed axis, in elements.
    pub padding_counts: &'a [usize],
    /// Traversal direction of the sliding window.
    pub direction: WindowDirection,
    /// Whether stride phases are split into disjoint phase groups.
    pub is_phased: bool,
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

    /// Returns `true` when this operand uses [`ProjectionKind::Direct`].
    pub fn is_direct_projection(&self) -> bool {
        self.spec.projection == ProjectionKind::Direct
    }

    /// Returns a borrowed [`WindowedProjectionView`] or [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when the operand projection is not windowed.
    pub fn windowed_projection(
        &self,
        why: &'static str,
    ) -> Result<WindowedProjectionView<'a>, Decline> {
        match &self.spec.projection {
            ProjectionKind::Windowed {
                stride_counts,
                dilation_counts,
                padding_counts,
                direction,
                is_phased,
            } => Ok(WindowedProjectionView {
                stride_counts: stride_counts.as_slice(),
                dilation_counts: dilation_counts.as_slice(),
                padding_counts: padding_counts.as_slice(),
                direction: *direction,
                is_phased: *is_phased,
            }),
            _ => Err(Decline::Unserved { why }),
        }
    }

    /// Returns `(run_dim, total_extent_count)` when this operand uses
    /// [`ProjectionKind::RunDelimited`].
    pub fn run_delimited(&self) -> Option<(Dimension, Option<usize>)> {
        match self.spec.projection {
            ProjectionKind::RunDelimited {
                run_dim,
                total_extent_count,
                ..
            } => Some((run_dim, total_extent_count)),
            _ => None,
        }
    }

    /// Returns `true` when this operand has a binding stored under [`QuantStore::Native`].
    pub fn is_native_store(&self) -> bool {
        self.binding
            .is_some_and(|binding| binding.scheme.store == QuantStore::Native)
    }

    /// Returns the runtime binding when stored under [`QuantStore::Native`], or
    /// [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when unbound or stored non-natively.
    pub fn native_binding(&self, why: &'static str) -> Result<&'a OperandBindingSpec, Decline> {
        let binding = self.binding_or(why)?;
        (binding.scheme.store == QuantStore::Native)
            .then_some(binding)
            .ok_or(Decline::Unserved { why })
    }

    /// Returns the floating-point storage [`ElemType`] of a native binding, or
    /// [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when unbound, non-native, or non-floating-point.
    pub fn native_float_elem(&self, why: &'static str) -> Result<ElemType, Decline> {
        let binding = self.native_binding(why)?;
        binding
            .storage_elem
            .is_float()
            .then_some(binding.storage_elem)
            .ok_or(Decline::Unserved { why })
    }

    /// Returns the runtime binding when its storage element equals `expected`, or
    /// [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when unbound or element types differ.
    pub fn elem_matching(
        &self,
        expected: ElemType,
        why: &'static str,
    ) -> Result<&'a OperandBindingSpec, Decline> {
        let binding = self.binding_or(why)?;
        (binding.storage_elem == expected)
            .then_some(binding)
            .ok_or(Decline::Unserved { why })
    }

    /// Returns the native binding when its storage element equals `expected`, or
    /// [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when unbound, non-native, or element types differ.
    pub fn native_elem_matching(
        &self,
        expected: ElemType,
        why: &'static str,
    ) -> Result<&'a OperandBindingSpec, Decline> {
        self.native_binding(why)?;
        self.elem_matching(expected, why)
    }

    /// Returns the operand's dimensions when it is non-scalar, or [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when the operand is a scalar leaf.
    pub fn non_scalar_dims(&self, why: &'static str) -> Result<&'a [Dimension], Decline> {
        (!self.spec.is_scalar)
            .then_some(self.spec.dims.as_slice())
            .ok_or(Decline::Unserved { why })
    }

    /// Checks that this operand's dimensions equal `expected`, returning [`Decline::Unserved`]
    /// with `why` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when the dimensions differ from `expected`.
    pub fn require_dims(&self, expected: &[Dimension], why: &'static str) -> Result<(), Decline> {
        (self.spec.dims.as_slice() == expected)
            .then_some(())
            .ok_or(Decline::Unserved { why })
    }

    /// Checks that this operand is a bound scalar integer operand and returns its storage
    /// [`ElemType`], or [`Decline::Unserved`] with `why`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `why` when unbound, non-scalar, or non-integer.
    pub fn require_scalar_int(&self, why: &'static str) -> Result<ElemType, Decline> {
        let binding = self.binding_or(why)?;
        let elem = binding.storage_elem;
        let is_int = matches!(elem, ElemType::Int(_) | ElemType::UInt(_) | ElemType::Index);
        (self.spec.is_scalar && is_int)
            .then_some(elem)
            .ok_or(Decline::Unserved { why })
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
        self.stage
            .problem
            .sole_node()
            .ok_or(Decline::Unserved { why })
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
        extracted.require_dims(expected, why)?;
        Ok(extracted.spec)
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
        let fallback_bytes = element.size().max(1);
        for binding in &self.stage.bindings {
            if !self.is_non_scalar_boundary(binding.id) {
                continue;
            }
            let elem_bytes = match binding.scheme.store == QuantStore::Native {
                true => binding.storage_elem.size().max(1),
                false => fallback_bytes,
            };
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
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::dense_rows(
                    ((binding.alignment_bytes as usize) / elem_bytes).max(1),
                ),
            });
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
        if let Some(binding) = self.binding(id) {
            Self::apply_single_binding_alignment(
                vectorization,
                operand,
                binding,
                element.size().max(1),
            );
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: line_extent,
            });
            return Some(binding);
        }
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::dense_rows(line_extent.max(1)),
        });
        None
    }

    /// Adds masked vectorization requirements for every operand in `operands` along `dim` when
    /// `partitioning` overhangs `dim`.
    pub fn apply_overhang_masks<O: Copy + Eq>(
        vectorization: &mut Vectorization<O>,
        partitioning: &Partitioning,
        dim: Dimension,
        operands: &[O],
    ) {
        if !partitioning.overhangs(dim) {
            return;
        }
        for &operand in operands {
            vectorization.require(VectorRequirement::masked(
                operand,
                partitioning.space(),
                dim,
            ));
        }
    }

    /// Builds a leaf-to-cubes [`Partitioning`] over `space`.
    pub fn cube_partitioning(
        space: Space,
        leaf: &[(Dimension, usize)],
        cubes: &[Dimension],
    ) -> Partitioning {
        Partitioning::new(space, Levels::leaf(leaf).cubes(cubes).build())
    }

    /// Builds a leaf-to-units [`Partitioning`] over `space`.
    pub fn unit_partitioning(
        space: Space,
        leaf: &[(Dimension, usize)],
        dims: &[Dimension],
        unit_cube: UnitCube,
    ) -> Partitioning {
        Partitioning::new(
            space,
            Levels::leaf(leaf).launch_units(dims, unit_cube).build(),
        )
    }

    /// Builds a row-major plane [`Partitioning`] launching along `row_dim` and reversed
    /// `outer_dims` with `planes_per_cube.max(1)` planes along `row_dim`.
    pub fn row_plane_partitioning(
        space: Space,
        tiling: Levels,
        row_dim: Dimension,
        outer_dims: &[(Dimension, usize)],
        planes_per_cube: usize,
    ) -> Partitioning {
        let launch_dims: Vec<Dimension> = core::iter::once(row_dim)
            .chain(outer_dims.iter().rev().map(|&(dim, _)| dim))
            .collect();
        Partitioning::new(
            space,
            tiling
                .launch_planes(
                    &launch_dims,
                    PlaneOrder::new(&[(row_dim, planes_per_cube.max(1))], CubeOrder::RowMajor),
                )
                .build(),
        )
    }

    /// Clamps `hw.dispatch_plane_size()` so `plane_count` planes fit within `max_units_per_cube`.
    pub fn clamped_plane_width(hw: &Hardware, plane_count: usize) -> u32 {
        (hw.properties.hardware.max_units_per_cube / plane_count.max(1) as u32)
            .min(hw.dispatch_plane_size())
            .max(1)
    }

    /// Verifies that `hw` supports both atomic add and load/store on `u32`, returning `decline`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Returns `decline` when `u32` atomics lack `Add | LoadStore`.
    pub fn require_u32_atomic_counter(hw: &Hardware, decline: Decline) -> Result<(), Decline> {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(decline);
        }
        Ok(())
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
        let kernel_partitioning = meta.compiled_partitioning.unwrap_or_else(|| {
            if dynamic_dims.is_empty() {
                launch.partitioning
            } else {
                Self::with_dynamic_dims(&launch.partitioning, dynamic_dims)
            }
        });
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
            bind_meta: meta.bind_meta,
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
            .any(|spec| spec.id == id && (spec.is_scalar || spec.dims.is_empty()));
        is_boundary && !is_scalar
    }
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
    use super::{ExtractedOperand, StageExtractor, WindowedProjectionView};
    use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::launch::{Decline, Vectorization};
    use cubecl::tile::layout::ElemAlignment;
    use cubecl::tile::{Dimension, Levels, Partitioning, Space};
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{
        OperandBindingSpec, OperandSpec, ProjectionKind, TensorId, WindowDirection,
    };
    use cubek_std::tensor::Placement;

    const WHY: &str = "precondition failed";
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const D0: Dimension = Dimension(0);
    const D1: Dimension = Dimension(1);

    fn spec(dims: &[Dimension], projection: ProjectionKind, is_scalar: bool) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(0),
            dims: dims.to_vec(),
            projection,
            roles: ColumnRoles::Single,
            is_scalar,
        }
    }

    #[test]
    fn alignment_bytes_still_applies_placement_start_offset() {
        let mut binding =
            OperandBindingSpec::plain(TensorId::new(0), F32).with_placement(Placement {
                elem_alignment: ElemAlignment::dense_rows(16),
                start_bytes: 4,
            });
        binding.alignment_bytes = 16;

        let mut vectorization = Vectorization::new();
        StageExtractor::apply_single_binding_alignment(
            &mut vectorization,
            0u8,
            &binding,
            F32.size(),
        );
        assert_eq!(vectorization.width(0u8, |_| 4), 1);
    }

    #[test]
    fn extracted_operand_queries_enforce_preconditions() {
        let direct_spec = spec(&[D0, D1], ProjectionKind::Direct, false);
        let windowed_spec = spec(
            &[D0, D1],
            ProjectionKind::Windowed {
                stride_counts: vec![2],
                dilation_counts: vec![1],
                padding_counts: vec![0],
                direction: WindowDirection::Gradient,
                is_phased: true,
            },
            false,
        );
        let run_spec = spec(
            &[D0],
            ProjectionKind::RunDelimited {
                ends_input: TensorId::new(1),
                run_dim: D0,
                total_extent_count: Some(64),
            },
            false,
        );
        let scalar_spec = spec(&[], ProjectionKind::Direct, true);

        let f32_bind = OperandBindingSpec::plain(TensorId::new(0), F32);
        let i32_bind = OperandBindingSpec::plain(TensorId::new(0), I32);
        let u32_bind = OperandBindingSpec::plain(TensorId::new(0), U32);
        let packed_bind = OperandBindingSpec::stored(
            TensorId::new(0),
            U32,
            QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0)),
        );

        let direct = ExtractedOperand {
            spec: &direct_spec,
            binding: Some(&f32_bind),
        };
        assert!(direct.is_direct_projection());
        assert_eq!(direct.run_delimited(), None);
        assert!(matches!(
            direct.windowed_projection(WHY),
            Err(Decline::Unserved { why: WHY })
        ));
        assert!(direct.is_native_store());
        assert_eq!(direct.native_binding(WHY), Ok(&f32_bind));
        assert_eq!(direct.native_float_elem(WHY), Ok(F32));
        assert_eq!(direct.native_elem_matching(F32, WHY), Ok(&f32_bind));
        assert!(matches!(
            direct.native_elem_matching(F16, WHY),
            Err(Decline::Unserved { why: WHY })
        ));
        assert_eq!(direct.non_scalar_dims(WHY), Ok(&[D0, D1][..]));
        assert_eq!(direct.require_dims(&[D0, D1], WHY), Ok(()));
        assert!(matches!(
            direct.require_dims(&[D0], WHY),
            Err(Decline::Unserved { why: WHY })
        ));
        assert!(matches!(
            direct.require_scalar_int(WHY),
            Err(Decline::Unserved { why: WHY })
        ));

        let windowed = ExtractedOperand {
            spec: &windowed_spec,
            binding: None,
        };
        assert!(!windowed.is_direct_projection());
        assert!(!windowed.is_native_store());
        assert_eq!(
            windowed.windowed_projection(WHY),
            Ok(WindowedProjectionView {
                stride_counts: &[2],
                dilation_counts: &[1],
                padding_counts: &[0],
                direction: WindowDirection::Gradient,
                is_phased: true,
            })
        );
        assert!(matches!(
            windowed.native_binding(WHY),
            Err(Decline::Unserved { why: WHY })
        ));

        let run = ExtractedOperand {
            spec: &run_spec,
            binding: Some(&packed_bind),
        };
        assert_eq!(run.run_delimited(), Some((D0, Some(64))));
        assert!(!run.is_native_store());
        assert!(matches!(
            run.native_binding(WHY),
            Err(Decline::Unserved { why: WHY })
        ));

        let scalar_i32 = ExtractedOperand {
            spec: &scalar_spec,
            binding: Some(&i32_bind),
        };
        assert_eq!(scalar_i32.require_scalar_int(WHY), Ok(I32));
        assert!(matches!(
            scalar_i32.non_scalar_dims(WHY),
            Err(Decline::Unserved { why: WHY })
        ));
        assert!(matches!(
            scalar_i32.native_float_elem(WHY),
            Err(Decline::Unserved { why: WHY })
        ));

        let scalar_u32 = ExtractedOperand {
            spec: &scalar_spec,
            binding: Some(&u32_bind),
        };
        assert_eq!(scalar_u32.require_scalar_int(WHY), Ok(U32));

        let index_bind = OperandBindingSpec::plain(TensorId::new(0), ElemType::Index);
        let scalar_index = ExtractedOperand {
            spec: &scalar_spec,
            binding: Some(&index_bind),
        };
        assert_eq!(scalar_index.require_scalar_int(WHY), Ok(ElemType::Index));

        let scalar_f32 = ExtractedOperand {
            spec: &scalar_spec,
            binding: Some(&f32_bind),
        };
        assert!(matches!(
            scalar_f32.require_scalar_int(WHY),
            Err(Decline::Unserved { why: WHY })
        ));
    }

    #[test]
    fn apply_overhang_masks_constrains_width_only_when_overhanging() {
        let levels = Levels::leaf(&[(D0, 4)]).cubes(&[D0]).build();
        let exact = Partitioning::new(Space::new(&[(D0, 16)]), levels.clone());
        let overhang = Partitioning::new(Space::new(&[(D0, 13)]), levels);

        let mut exact_vec = Vectorization::new();
        StageExtractor::apply_overhang_masks(&mut exact_vec, &exact, D0, &[0u8, 1u8]);
        assert_eq!(exact_vec.width(0u8, |_| 4), 4);
        assert_eq!(exact_vec.width(1u8, |_| 4), 4);

        let mut overhang_vec = Vectorization::new();
        StageExtractor::apply_overhang_masks(&mut overhang_vec, &overhang, D0, &[0u8, 1u8]);
        assert_eq!(overhang_vec.width(0u8, |_| 4), 1);
        assert_eq!(overhang_vec.width(1u8, |_| 4), 1);
    }

    #[test]
    fn require_u32_atomic_counter_accepts_and_declines_by_hardware_usage() {
        let h100 = cubek_std::devices::h100();
        let decline = Decline::Unserved { why: WHY };
        assert!(StageExtractor::require_u32_atomic_counter(&h100, decline.clone()).is_ok());

        let no_atomics = cubek_std::devices::lacking_every_feature(h100);
        assert_eq!(
            StageExtractor::require_u32_atomic_counter(&no_atomics, decline.clone()),
            Err(decline)
        );
    }

    #[test]
    fn zero_dim_boundary_output_does_not_clamp_vector_alignment() {
        use crate::plan::ExecutionPlan;
        use crate::problem::{MapOp, ProblemComposition};
        use cubecl::tile::Monoid;
        use cubek_std::algebra::Algebra;

        let h100 = cubek_std::devices::h100();
        let mut comp = ProblemComposition::new(Space::new(&[(D0, 4), (D1, 64)]));
        let x = comp.input(&[D0, D1]);
        let row_max = comp.reduce(x, Algebra::Monoid(Monoid::Max), &[D1]);
        let centered = comp.map(MapOp::Sub, &[x, row_max]);
        let amax = comp.reduce(centered, Algebra::MaxAbs, &[D0, D1]);
        comp.output(centered).output(amax);
        let mut amax_binding = OperandBindingSpec::plain(amax, U32);
        amax_binding.alignment_bytes = 4;
        amax_binding.placement = Placement {
            elem_alignment: ElemAlignment::ONE,
            start_bytes: 0,
        };
        let bindings = [
            OperandBindingSpec::plain(x, F16).with_placement(Placement {
                elem_alignment: ElemAlignment::dense_rows(64),
                start_bytes: 0,
            }),
            OperandBindingSpec::plain(centered, F16).with_placement(Placement {
                elem_alignment: ElemAlignment::dense_rows(64),
                start_bytes: 0,
            }),
            amax_binding,
        ];
        let plan = ExecutionPlan::plan(&h100, comp, &bindings).expect("compiles");
        let extractor = StageExtractor::new(&plan.stages()[0]);
        let mut vectorization = Vectorization::new();
        extractor.apply_binding_alignment(&mut vectorization, 0u8, F16);
        assert_eq!(vectorization.width(0u8, |_| 8), 8);
    }
}
