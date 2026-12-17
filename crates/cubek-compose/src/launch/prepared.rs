//! Public prepared-launch facade ([`PreparedLaunch`]) and runtime payload ([`LaunchOperands`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, DestinationLaunch};
use cubek_std::routine::Grid;
use cubek_std::sink::SinkOutputShape;
use cubek_std::tensor::PlainTensor;

use crate::blueprint::CompositionBlueprint;
use crate::launch::cube_sink_launcher::CubeSinkLauncher;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::prepare::PreparedStage;

const WORKSPACE_TOO_SMALL: &str =
    "caller-supplied workspace buffer holds fewer bytes than PreparedLaunch::workspace_bytes";
const ZERO_OUTPUT_WIDTH: &str = "prepared launch output vector width is at least one element";
const EMPTY_COMPOSITION: &str = "prepared launch blueprint contains at least one microkernel node";

/// Runtime operand payload supplied to [`PreparedLaunch::execute`].
pub struct LaunchOperands {
    /// Partitioning argument carrying runtime extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot runtime operand bundle.
    pub operands: KernelOperandsLaunch,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
    /// Output vector width bound at the destination, in elements.
    pub output_width_count: usize,
}

/// Validated, client-independent composition launch ready to execute on a matching device.
///
/// # Assumptions
///
/// - Operands supplied to [`execute`](Self::execute) match the [`CompositionBlueprint`] and
///   [`Grid`] this launch was prepared for.
/// - Any supplied `workspace` lives on the same [`Client`] passed to [`execute`](Self::execute).
///
/// # Guarantees
///
/// - [`execute`](Self::execute) returns [`Decline::Broken`] before launching on the device if the
///   workspace is smaller than [`workspace_bytes`](Self::workspace_bytes), if `output_width_count`
///   is zero, or if the blueprint carries no nodes.
#[derive(Debug, Clone)]
pub struct PreparedLaunch {
    blueprint: CompositionBlueprint,
    grid: Grid,
    output_shape: SinkOutputShape,
    workspace_bytes: usize,
}

impl PreparedLaunch {
    /// Constructs a prepared cube-scope launch directly from validated parts.
    pub fn from_cube_parts(
        blueprint: CompositionBlueprint,
        grid: Grid,
        output_shape: SinkOutputShape,
        workspace_bytes: usize,
    ) -> Self {
        Self {
            blueprint,
            grid,
            output_shape,
            workspace_bytes,
        }
    }

    /// Borrows the compile-time blueprint crossed into the launch.
    pub fn blueprint(&self) -> &CompositionBlueprint {
        &self.blueprint
    }

    /// Borrows the validated launch grid.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Returns the output shape and dispatch grid geometry.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.output_shape.clone()
    }

    /// Returns the sum of non-retained scratch buffer bytes required by this launch.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    /// Validates launch preconditions and dispatches the composition kernel into `out` on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching when `workspace` has fewer bytes than
    /// [`workspace_bytes`](Self::workspace_bytes), when `operands.output_width_count` is zero, or
    /// when the blueprint contains no nodes.
    pub fn execute<O: DestinationLaunch>(
        &self,
        client: &Client,
        operands: LaunchOperands,
        out: O::Operand,
        workspace: Option<&PlainTensor>,
    ) -> Result<(), Decline> {
        check_execute_preconditions(
            self.workspace_bytes,
            workspace,
            operands.output_width_count,
            self.blueprint.composition.nodes.is_empty(),
        )?;
        CubeSinkLauncher::launch_direct::<O>(
            client,
            &self.grid,
            operands.output_width_count,
            operands.operands,
            out,
            operands.partitioning,
            self.blueprint.clone(),
            operands.elements,
        );
        Ok(())
    }
}

impl PreparedLaunch {
    pub(crate) fn from_stage(stage: PreparedStage) -> Self {
        Self {
            blueprint: stage.blueprint,
            grid: stage.grid,
            output_shape: stage.output_shape,
            workspace_bytes: stage.workspace_bytes,
        }
    }
}

fn check_execute_preconditions(
    required_bytes: usize,
    workspace: Option<&PlainTensor>,
    output_width_count: usize,
    nodes_empty: bool,
) -> Result<(), Decline> {
    let provided_bytes = workspace.map_or(0, PlainTensor::bytes);
    if provided_bytes < required_bytes {
        return Err(Decline::Broken {
            condition: WORKSPACE_TOO_SMALL,
            cause: None,
        });
    }
    if output_width_count == 0 {
        return Err(Decline::Broken {
            condition: ZERO_OUTPUT_WIDTH,
            cause: None,
        });
    }
    if nodes_empty {
        return Err(Decline::Broken {
            condition: EMPTY_COMPOSITION,
            cause: None,
        });
    }
    Ok(())
}
