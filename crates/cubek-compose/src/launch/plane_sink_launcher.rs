//! Plane-scope sink launcher ([`PlaneSinkLauncher`]) and bound launch payload
//! ([`PlaneSinkBinding`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::{Decline, DestinationLaunch, StoredTileOperand, Unbound};
use cubek_std::Hardware;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::plane::plane_composition_kernel;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};

/// Fully bound runtime inputs and metadata required to launch a plane-scope sink without failing.
///
/// # Assumptions
///
/// - Every tensor in `operands` was bound through the same launcher that produced `partitioning`
///   and `unbound`, matching `blueprint` and `grid`.
/// - `elements` matches the `[accum, lhs, rhs, out]` element types expected by `blueprint`.
pub struct PlaneSinkBinding {
    /// Target device client on which the kernel launches.
    pub client: Client,
    /// Runtime partitioning argument carrying dynamic extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot operand bundle.
    pub operands: KernelOperandsLaunch,
    /// Unbound output specification handed to the caller's destination constructor.
    pub unbound: Unbound,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
    /// Immutable output shape and grid geometry exposed to the caller before launch.
    pub output_shape: SinkOutputShape,
    /// Contract imposed by the caller's external sink.
    pub contract: SinkContract,
    /// Compile-time blueprint crossed into [`plane_composition_kernel`].
    pub blueprint: CompositionBlueprint,
    /// Validated launch grid and cube shared-memory footprint.
    pub grid: Grid,
    /// Whether this binding admits an external output sink.
    pub supports_sink: bool,
    /// Whether this binding provides explicit region-handoff staging.
    pub supports_region_handoff: bool,
}

/// Validates and dispatches a plane-scope prepared sink into [`plane_composition_kernel`].
pub struct PlaneSinkLauncher {
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
    elements: [ElemType; 4],
    output_shape: SinkOutputShape,
    blueprint: CompositionBlueprint,
    grid: Grid,
}

impl PlaneSinkLauncher {
    /// Validates `binding` against `hw` and its [`SinkContract`], constructing a launcher whose
    /// [`launch`](Self::launch) is infallible.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn try_new(hw: &Hardware, binding: PlaneSinkBinding) -> Result<Self, Decline> {
        let input = SinkValidationInput {
            contract: binding.contract,
            output_shape: binding.output_shape.clone(),
            base_shared_memory_bytes: binding.grid.shared_memory,
            scope: Scope::Plane,
            supports_sink: binding.supports_sink,
            has_uniform_control_flow: true,
            supports_region_handoff: binding.supports_region_handoff,
        };
        SinkValidator::new()
            .validate(hw, &input)
            .map_err(SinkError::into_decline)?;
        Ok(Self::from_validated(binding))
    }

    /// Returns the immutable output shape and dispatch grid of this launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.output_shape.clone()
    }

    /// Launches [`plane_composition_kernel`] into `O`.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        launch_plane_kernel::<O>(
            &self.client,
            &self.grid,
            self.output_shape.width_count,
            self.operands,
            sink(self.unbound),
            self.partitioning,
            self.blueprint,
            self.elements,
        );
    }

    /// Dispatches [`plane_composition_kernel`] directly for a caller-supplied destination operand.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to plane_composition_kernel"
    )]
    pub fn launch_direct<O: DestinationLaunch>(
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        out: O::Operand,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        launch_plane_kernel::<O>(
            client,
            grid,
            output_width_count,
            operands,
            out,
            partitioning,
            blueprint,
            elements,
        );
    }
}

impl PlaneSinkLauncher {
    fn from_validated(binding: PlaneSinkBinding) -> Self {
        Self {
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
            elements: binding.elements,
            output_shape: binding.output_shape,
            blueprint: binding.blueprint,
            grid: binding.grid,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "single unsafe forwarding wrapper around plane_composition_kernel::launch_unchecked"
)]
fn launch_plane_kernel<O: DestinationLaunch>(
    client: &Client,
    grid: &Grid,
    output_width_count: usize,
    operands: KernelOperandsLaunch,
    out: O::Operand,
    partitioning: PartitioningArg,
    blueprint: CompositionBlueprint,
    elements: [ElemType; 4],
) {
    // SAFETY: every operand is bound through the validated launcher, which masks out-of-bounds
    // reads and writes; `grid` and `blueprint` were validated against the target device's plane
    // width and limits.
    unsafe {
        plane_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
            client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            output_width_count,
            operands,
            ComptimeOptionArgs::None,
            O::arg(out),
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            partitioning,
            blueprint,
            elements,
        );
    }
}
