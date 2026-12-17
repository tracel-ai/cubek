//! Cube-scope sink launcher ([`CubeSinkLauncher`]) and bound launch payload
//! ([`CubeSinkBinding`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::{Decline, DestinationLaunch, StoredTileOperand, TmaStored, Unbound};
use cubek_std::Hardware;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::cube::cube_composition_kernel;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};

/// Fully bound runtime inputs and metadata required to launch a cube-scope sink without failing.
///
/// # Assumptions
///
/// - Every tensor or descriptor in `operands` and `tma_output` was bound through the same launcher
///   that produced `partitioning` and `unbound`, matching `blueprint` and `grid`.
/// - `elements` matches the `[accum, lhs, rhs, out]` element types expected by `blueprint`.
pub struct CubeSinkBinding {
    /// Target device client on which the kernel launches.
    pub client: Client,
    /// Runtime partitioning argument carrying dynamic extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot operand bundle (plain tensors or TMA descriptors).
    pub operands: KernelOperandsLaunch,
    /// Unbound output specification handed to the caller's destination constructor.
    pub unbound: Unbound,
    /// Optional TMA output descriptor used when the prepared stage stores via TMA.
    pub tma_output: Option<TileTensorLaunch>,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
    /// Immutable output shape and grid geometry exposed to the caller before launch.
    pub output_shape: SinkOutputShape,
    /// Contract imposed by the caller's external sink.
    pub contract: SinkContract,
    /// Compile-time blueprint crossed into [`cube_composition_kernel`].
    pub blueprint: CompositionBlueprint,
    /// Validated launch grid and cube shared-memory footprint.
    pub grid: Grid,
    /// Execution scope owning the output region handed to the sink.
    pub output_scope: Scope,
    /// Whether this binding admits an external output sink.
    pub supports_sink: bool,
    /// Whether this binding provides explicit region-handoff staging.
    pub supports_region_handoff: bool,
}

/// Validates and dispatches a cube-scope prepared sink into [`cube_composition_kernel`].
pub struct CubeSinkLauncher {
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
    tma_output: Option<TileTensorLaunch>,
    elements: [ElemType; 4],
    output_shape: SinkOutputShape,
    blueprint: CompositionBlueprint,
    grid: Grid,
}

impl CubeSinkLauncher {
    /// Validates `binding` against `hw` and its [`SinkContract`], constructing a launcher whose
    /// [`launch`](Self::launch) is infallible.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn try_new(hw: &Hardware, binding: CubeSinkBinding) -> Result<Self, Decline> {
        let input = SinkValidationInput {
            contract: binding.contract,
            output_shape: binding.output_shape.clone(),
            base_shared_memory_bytes: binding.grid.shared_memory,
            scope: binding.output_scope,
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

    /// Launches [`cube_composition_kernel`] into `O`, or into [`TmaStored`] when a TMA output
    /// descriptor was bound.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        match self.tma_output {
            Some(tma_out) => launch_cube_kernel::<TmaStored>(
                &self.client,
                &self.grid,
                self.output_shape.width_count,
                self.operands,
                tma_out,
                self.partitioning,
                self.blueprint,
                self.elements,
            ),
            None => launch_cube_kernel::<O>(
                &self.client,
                &self.grid,
                self.output_shape.width_count,
                self.operands,
                sink(self.unbound),
                self.partitioning,
                self.blueprint,
                self.elements,
            ),
        }
    }

    /// Dispatches [`cube_composition_kernel`] directly for a caller-supplied destination operand.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to cube_composition_kernel"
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
        launch_cube_kernel::<O>(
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

impl CubeSinkLauncher {
    fn from_validated(binding: CubeSinkBinding) -> Self {
        Self {
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
            tma_output: binding.tma_output,
            elements: binding.elements,
            output_shape: binding.output_shape,
            blueprint: binding.blueprint,
            grid: binding.grid,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "single unsafe forwarding wrapper around cube_composition_kernel::launch_unchecked"
)]
fn launch_cube_kernel<O: DestinationLaunch>(
    client: &Client,
    grid: &Grid,
    output_width_count: usize,
    operands: KernelOperandsLaunch,
    out: O::Operand,
    partitioning: PartitioningArg,
    blueprint: CompositionBlueprint,
    elements: [ElemType; 4],
) {
    // SAFETY: every operand is bound through the validated launcher (masking out-of-bounds reads
    // and writes) or a TMA descriptor (zero-filling reads and clipping stores); `grid` and
    // `blueprint` were validated against the target device's limits and shared-memory budget.
    unsafe {
        cube_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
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
