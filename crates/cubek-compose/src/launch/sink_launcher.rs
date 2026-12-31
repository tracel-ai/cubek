//! Unified sink launcher ([`SinkLauncher`]).

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType};
use cubecl::prelude::LaunchArg;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::{Decline, DestinationLaunch, StoredTileOperand, TileOperand, Unbound};
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_std::Hardware;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::launch::sink_binding::{HypercubeExchange, SinkBinding};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::routines::{CubeRoutine, HypercubeRoutine, PlaneRoutine, UnitRoutine};

const HYPERCUBE_MISSING_EXCHANGE: &str =
    "hypercube sink binding requires scratch slots and arrival counters";
const HYPERCUBE_NEEDS_MERGE_ARGS: &str =
    "hypercube prepared launch requires execute_hypercube with bound scratch slots and arrivals";
const UNSUPPORTED_SINK_SCOPE: &str = "sink binding scope is not served by a composition kernel";
const UNSUPPORTED_EXECUTE_SCOPE: &str =
    "prepared launch scope is not served by a composition kernel";

enum SinkTarget {
    Unit,
    Plane,
    Cube,
    Hypercube(Box<HypercubeExchange>),
}

/// Validates and dispatches a prepared sink into the canonical scope routine matching its
/// [`Scope`].
pub struct SinkLauncher {
    target: SinkTarget,
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
    elements: [ElemType; 4],
    output_shape: SinkOutputShape,
    blueprint: CompositionBlueprint,
    grid: Grid,
}

impl SinkLauncher {
    /// Validates `binding` against `hw` and its [`SinkContract`](cubek_std::sink::SinkContract),
    /// constructing a launcher whose [`launch`](Self::launch) is infallible.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support (for
    /// [`Scope::Hypercube`]) or `binding` violates its sink contract on `hw`, and
    /// [`Decline::Broken`] when `binding.scope` is unsupported or omits required hypercube
    /// exchange buffers.
    pub fn try_new(hw: &Hardware, binding: SinkBinding) -> Result<Self, Decline> {
        let target = resolve_sink_target(hw, binding.scope, binding.hypercube)?;
        let input = SinkValidationInput {
            contract: binding.contract,
            output_shape: binding.output_shape.clone(),
            base_shared_memory_bytes: binding.grid.shared_memory,
            scope: binding.scope,
            supports_sink: binding.supports_sink,
            has_uniform_control_flow: true,
            supports_region_handoff: binding.supports_region_handoff,
        };
        SinkValidator::new()
            .validate(hw, &input)
            .map_err(SinkError::into_decline)?;
        Ok(Self {
            target,
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
            elements: binding.elements,
            output_shape: binding.output_shape,
            blueprint: binding.blueprint,
            grid: binding.grid,
        })
    }

    /// Returns the immutable output shape and dispatch grid of this launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.output_shape.clone()
    }

    /// Launches the validated sink kernel into `O`, passing pre-zeroed arrival counters for
    /// [`Scope::Hypercube`].
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let width = self.output_shape.width_count;
        // SAFETY: `try_new` validated `self.grid`, `self.blueprint`, and `self.target` against the
        // target hardware, and `SinkBinding`'s caller contract guarantees all operands match
        // `self.partitioning` and `self.blueprint` with non-aliasing destination `O`.
        unsafe {
            match self.target {
                SinkTarget::Unit => UnitRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::Plane => PlaneRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::Cube => CubeRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::Hypercube(exchange) => {
                    HypercubeRoutine::launch::<O, StoredTileOperand>(
                        &self.client,
                        &self.grid,
                        width,
                        self.operands,
                        None,
                        sink(self.unbound),
                        None,
                        None,
                        None,
                        Some(exchange.slots),
                        Some(exchange.arrivals.into_arg()),
                        self.partitioning,
                        self.blueprint,
                        self.elements,
                    )
                }
            }
        }
    }

    /// Dispatches the unit, plane, or cube canonical scope routine with optional caller-bound
    /// input, auxiliary tile output, and writable [`RawOutputsLaunch`] bundle.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] when `scope` is [`Scope::Hypercube`] or unsupported.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by
    ///   [`StagePreparer::prepare`](crate::prepare::StagePreparer::prepare) on `client`'s device.
    /// - Every operand in `operands`, `unbound_in`, `out`, `aux_out`, and `raw_outputs` was bound
    ///   through the launcher matching `partitioning`, `blueprint`, and `output_width_count`, with
    ///   writable outputs non-aliasing any input buffer.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to the owning scope routine"
    )]
    pub unsafe fn launch_scope<O: DestinationLaunch, I: TileOperand>(
        scope: Scope,
        client: &Client,
        grid: &Grid,
        address_type: AddressType,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        raw_outputs: Option<RawOutputsLaunch>,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) -> Result<(), Decline> {
        // SAFETY: caller upholds this function's `# Safety` contract for the owning scope routine.
        unsafe {
            match scope {
                Scope::Unit => UnitRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    address_type,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Plane => PlaneRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Cube | Scope::PlaneGroup(_) => CubeRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Hypercube => {
                    return Err(Decline::Broken {
                        condition: HYPERCUBE_NEEDS_MERGE_ARGS,
                        cause: None,
                    });
                }
                Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                    return Err(Decline::Broken {
                        condition: UNSUPPORTED_EXECUTE_SCOPE,
                        cause: None,
                    });
                }
            }
        }
        Ok(())
    }
}

fn resolve_sink_target(
    hw: &Hardware,
    scope: Scope,
    exchange: Option<HypercubeExchange>,
) -> Result<SinkTarget, Decline> {
    match scope {
        Scope::Unit => Ok(SinkTarget::Unit),
        Scope::Plane => Ok(SinkTarget::Plane),
        Scope::Cube | Scope::PlaneGroup(_) => Ok(SinkTarget::Cube),
        Scope::Hypercube => validate_hypercube_exchange(hw, exchange),
        Scope::UnitGroup(_) | Scope::CubeGroup(_) => Err(Decline::Broken {
            condition: UNSUPPORTED_SINK_SCOPE,
            cause: None,
        }),
    }
}

fn validate_hypercube_exchange(
    hw: &Hardware,
    exchange: Option<HypercubeExchange>,
) -> Result<SinkTarget, Decline> {
    HypercubeArrivalGate::runs_on(hw)?;
    let exchange = exchange.ok_or(Decline::Broken {
        condition: HYPERCUBE_MISSING_EXCHANGE,
        cause: None,
    })?;
    Ok(SinkTarget::Hypercube(Box::new(exchange)))
}
