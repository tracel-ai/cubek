//! Public prepared-launch facade ([`PreparedLaunch`]), runtime payload ([`LaunchOperands`]),
//! and hypercube merge bundle ([`HypercubeMergeArgs`]).

use std::sync::Arc;

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType};
use cubecl::prelude::{BufferArg, ComptimeOptionArgs, LaunchArg};
use cubecl::tile::launch::{Decline, DestinationLaunch, StoredTileOperand, TileOperand};
use cubecl::tile::{Launcher, Space, TileTensorLaunch};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkOutputShape};
use cubek_std::tensor::PlainTensor;

use crate::blueprint::CompositionBlueprint;
use crate::launch::bind_meta::{
    DualContractBindMeta, DualContractGradBindMeta, OnlineSoftmaxMergeBindMeta, StageBindMeta,
};
use crate::launch::contract_meta::ContractBindMeta;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::launch::sink_launcher::SinkLauncher;
use crate::plan::ExecutionPlan;
use crate::prepare::PreparedStage;
use crate::prepare::cache::StageCacheResolver;
use crate::prepare::contract::cube_staged::CubeStagedContractPreparer;
use crate::prepare::contract::specs::TiledContractSpecs;
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::problem::{Composable, CompositionRecorder};
use crate::routines::HypercubeRoutine;
use crate::settings::{CubeCompositionSettings, CubeTiledContractSettings, ScopeSettings};

const WORKSPACE_TOO_SMALL: &str =
    "caller-supplied workspace buffer holds fewer bytes than PreparedLaunch::workspace_bytes";
const ZERO_OUTPUT_WIDTH: &str = "prepared launch output vector width is at least one element";
const OUTPUT_WIDTH_MISMATCH: &str =
    "prepared launch output vector width matches PreparedLaunch::width";
const EMPTY_COMPOSITION: &str = "prepared launch blueprint contains at least one microkernel node";
const HYPERCUBE_NEEDS_MERGE_ARGS: &str =
    "hypercube prepared launch requires execute_hypercube with bound scratch slots and arrivals";
const HYPERCUBE_MISSING_PARTIAL_INDICES: &str =
    "indexed last-arrival hypercube launch requires aux_out1 partial indices";
const HYPERCUBE_MISSING_SPLIT_SCALARS: &str =
    "last-arrival hypercube launch requires u32_scalar0 (part count) and u32_scalar1 (value count)";
const HYPERCUBE_MISSING_RAW_OUTPUTS: &str =
    "hypercube dual-contraction launch requires bound raw_outputs";
const HYPERCUBE_MISSING_ARRIVALS: &str =
    "last-arrival hypercube dual-contraction launch requires zeroed arrival counters";
const UNSUPPORTED_EXECUTE_SCOPE: &str =
    "prepared launch scope is not served by a composition kernel";

/// Runtime operand payload supplied to [`PreparedLaunch::execute`],
/// [`PreparedLaunch::execute_with_input`], or [`PreparedLaunch::execute_hypercube`].
pub struct LaunchOperands {
    /// Partitioning argument carrying runtime extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot runtime operand bundle.
    pub operands: KernelOperandsLaunch,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters;
    /// `elements[1]` also supplies the fallback float compute element for nullary pointwise maps.
    pub elements: [ElemType; 4],
    /// Output vector width bound at the destination, in elements.
    pub output_width_count: usize,
}

/// Optional scratch exchange and auxiliary output bindings passed to
/// [`PreparedLaunch::execute_hypercube`].
#[derive(Default)]
pub struct HypercubeMergeArgs {
    /// Optional primary auxiliary output tensor (such as reduction indices).
    pub aux_out0: Option<TileTensorLaunch>,
    /// Optional secondary auxiliary output tensor (such as partial reduction indices).
    pub aux_out1: Option<TileTensorLaunch>,
    /// Optional scratch partial-value tensor (present for last-arrival merges, absent for atomics).
    pub slots: Option<TileTensorLaunch>,
    /// Optional zeroed atomic arrival-counter buffer (present for last-arrival merges, absent for
    /// atomics and partial-only stages).
    pub arrivals: Option<BufferArg>,
    /// Optional writable raw tensor and atomic output bundle (for raw-output hypercube scratch or
    /// atomic gradient accumulation).
    pub raw_outputs: Option<RawOutputsLaunch>,
}

impl HypercubeMergeArgs {
    /// Returns an empty merge bundle for hypercube launches that need no scratch partials or
    /// auxiliary outputs (such as atomic reductions).
    pub fn empty() -> Self {
        Self::default()
    }
}

#[derive(Debug)]
struct PreparedLaunchInner {
    blueprint: CompositionBlueprint,
    concrete_space: Space,
    grid: Grid,
    output_shape: SinkOutputShape,
    operand_widths: Option<[usize; 3]>,
    masks_out: bool,
    uses_tma_store: bool,
    supports_sink: bool,
    supports_region_handoff: bool,
    bind_meta: Option<Box<StageBindMeta>>,
    workspace_bytes: usize,
    workspace_layout: Option<WorkspaceLayout>,
    estimate: Option<KernelEstimate>,
}

/// Shared, validated, client-independent composition launch ready to execute on a matching device.
///
/// Cloning a [`PreparedLaunch`] bumps an internal [`Arc`] reference count with zero allocation and
/// preserves the cached tile [`Launcher`] stored inside [`Grid`].
///
/// # Assumptions
///
/// - Operands supplied to [`execute`](Self::execute), [`execute_with_input`](Self::execute_with_input),
///   or [`execute_hypercube`](Self::execute_hypercube) match the [`CompositionBlueprint`] and
///   [`Grid`] this launch was prepared for.
/// - Any supplied `workspace` lives on the same [`Client`] passed to execution.
///
/// # Guarantees
///
/// - Execution methods return [`Decline::Broken`] before launching on the device if the workspace
///   is smaller than [`workspace_bytes`](Self::workspace_bytes), if `output_width_count` is zero,
///   if the blueprint carries no nodes, or if a last-arrival hypercube launch omits its scratch
///   `slots` or `arrivals`.
#[derive(Debug, Clone)]
pub struct PreparedLaunch {
    inner: Arc<PreparedLaunchInner>,
}

impl PreparedLaunch {
    /// Resolves `problem` on `hw` at `settings` through the zero-allocation structural planner
    /// cache with [`WorkspacePolicy::Absent`], no explicit [`SinkContract`], and no analytical
    /// estimate.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when description, planning, or scope-routine preparation declines.
    #[inline]
    pub fn prepare_composable<P: Composable + ?Sized>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
    ) -> Result<Self, Decline> {
        StageCacheResolver::new().resolve(
            hw,
            problem,
            settings,
            WorkspacePolicy::Absent,
            None,
            false,
        )
    }

    /// Resolves `problem` on `hw` at `settings` and explicit `workspace` policy through the
    /// structural planner cache without computing an analytical estimate.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when description, planning, workspace admission, or scope-routine
    /// preparation declines.
    #[inline]
    pub fn prepare_composable_with_workspace<P: Composable + ?Sized>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
        workspace: WorkspacePolicy,
    ) -> Result<Self, Decline> {
        StageCacheResolver::new().resolve(hw, problem, settings, workspace, None, false)
    }

    /// Resolves `problem` on `hw` at `settings`, explicit `workspace` policy, and optional
    /// [`SinkContract`] through the structural planner cache without computing an analytical
    /// estimate.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when description, planning, sink-contract validation, or scope-routine
    /// preparation declines.
    #[inline]
    pub fn prepare_composable_with_contract<P: Composable + ?Sized>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
    ) -> Result<Self, Decline> {
        StageCacheResolver::new().resolve(hw, problem, settings, workspace, contract, false)
    }

    /// Resolves `problem` on `hw` at `settings`, `workspace`, and optional `contract` through the
    /// structural planner cache, including its analytical [`KernelEstimate`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when description, planning, or scope-routine preparation declines.
    #[inline]
    pub fn prepare_composable_estimated<P: Composable + ?Sized>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
    ) -> Result<Self, Decline> {
        StageCacheResolver::new().resolve(hw, problem, settings, workspace, contract, true)
    }

    /// Probes per-unit register requirements for a staged tiled contraction `problem` on `hw`
    /// under `settings`, bypassing TMA fill/store layout checks on synthetic probe problems while
    /// preserving exact `filling_planes_count`, shared-memory, and grid validation.
    ///
    /// Returns `None` if `settings` is not a cube staged tiled contraction or if placement/grid
    /// checks decline.
    pub fn probe_cube_staged_registers<P: Composable + ?Sized>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
    ) -> Option<u32> {
        probe_cube_staged_registers_inner(hw, problem, settings)
    }

    /// Returns whether two handles share the exact same underlying cached preparation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Borrows the compile-time blueprint crossed into the launch.
    pub fn blueprint(&self) -> &CompositionBlueprint {
        &self.inner.blueprint
    }

    /// Borrows the concrete coordinate space used to settle the tile launcher.
    pub fn concrete_space(&self) -> &Space {
        &self.inner.concrete_space
    }

    /// Borrows the validated launch grid.
    pub fn grid(&self) -> &Grid {
        &self.inner.grid
    }

    /// Returns the tile [`Launcher`] cached on this launch's [`Grid`] for `client`, settling its
    /// partitioning once per device service id.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the tile engine refuses to build a launcher for `client`.
    pub fn launcher(&self, client: &Client) -> Result<Launcher, Decline> {
        self.inner.grid.launcher(client, || {
            (
                self.inner.blueprint.partitioning().clone(),
                self.inner.concrete_space.clone(),
            )
        })
    }

    /// Returns the output shape and dispatch grid geometry.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.inner.output_shape.clone()
    }

    /// Returns the settled output vector width in elements.
    pub fn width(&self) -> usize {
        self.inner.output_shape.width_count
    }

    /// Returns settled `[in0, in1, out]` operand vector widths when prepared by a multi-operand
    /// contraction stage.
    pub fn operand_widths(&self) -> Option<[usize; 3]> {
        self.inner.operand_widths
    }

    /// Returns whether the prepared launch requires the output operand to be bound with an
    /// overhang mask regardless of spatial extent.
    pub fn masks_out(&self) -> bool {
        self.inner.masks_out
    }

    /// Returns whether the prepared launch stores its output via TMA bulk tensor copies
    /// (`execute::<TmaStored>`) rather than a general buffer or external sink.
    pub fn uses_tma_store(&self) -> bool {
        self.inner.uses_tma_store
    }

    /// Returns whether the prepared launch can write directly into a caller-supplied external sink.
    pub fn supports_sink(&self) -> bool {
        self.inner.supports_sink
    }

    /// Returns whether the prepared launch drains each cube's whole output box for region handoff.
    pub fn supports_region_handoff(&self) -> bool {
        self.inner.supports_region_handoff
    }

    /// Borrows the pure tiled-contraction binding metadata settled during preparation, when
    /// applicable.
    pub fn contract_meta(&self) -> Option<&ContractBindMeta> {
        match self.inner.bind_meta.as_deref() {
            Some(StageBindMeta::Contract(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Borrows the pure forward dual-contraction binding metadata settled during preparation, when
    /// applicable.
    pub fn dual_contract_meta(&self) -> Option<&DualContractBindMeta> {
        match self.inner.bind_meta.as_deref() {
            Some(StageBindMeta::DualContract(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Borrows the pure adjoint dual-contraction gradient binding metadata settled during
    /// preparation, when applicable.
    pub fn dual_contract_grad_meta(&self) -> Option<&DualContractGradBindMeta> {
        match self.inner.bind_meta.as_deref() {
            Some(StageBindMeta::DualContractGrad(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Borrows the pure online-softmax partial-state merge binding metadata settled during
    /// preparation, when applicable.
    pub fn online_softmax_merge_meta(&self) -> Option<&OnlineSoftmaxMergeBindMeta> {
        match self.inner.bind_meta.as_deref() {
            Some(StageBindMeta::OnlineSoftmaxMerge(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Returns the sum of non-retained scratch buffer bytes required by this launch.
    pub fn workspace_bytes(&self) -> usize {
        self.inner.workspace_bytes
    }

    /// Returns the structured scratch layout required by a multi-cube split launch, if any.
    pub fn workspace_layout(&self) -> Option<WorkspaceLayout> {
        self.inner.workspace_layout
    }

    /// Borrows the analytical [`KernelEstimate`] computed during preparation, if requested.
    pub fn estimate(&self) -> Option<&KernelEstimate> {
        self.inner.estimate.as_ref()
    }

    /// Validates launch preconditions and dispatches a unit, plane, or cube composition kernel
    /// into `out` on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching when preconditions fail or the scope is not
    /// served by direct execution.
    pub fn execute<O: DestinationLaunch>(
        &self,
        client: &Client,
        operands: LaunchOperands,
        out: O::Operand,
        workspace: Option<&PlainTensor>,
    ) -> Result<(), Decline> {
        self.execute_with_input::<O, StoredTileOperand>(
            client, operands, None, out, None, workspace,
        )
    }

    /// Validates launch preconditions and dispatches a unit, plane, or cube composition kernel
    /// with an optional caller-bound [`TileOperand`] input and optional auxiliary writable output
    /// into `out` on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching when preconditions fail or the blueprint's
    /// scope requires [`execute_hypercube`](Self::execute_hypercube).
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards runtime operand bundle, optional unbound input, destination, auxiliary output, and workspace"
    )]
    pub fn execute_with_input<O: DestinationLaunch, I: TileOperand>(
        &self,
        client: &Client,
        operands: LaunchOperands,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        workspace: Option<&PlainTensor>,
    ) -> Result<(), Decline> {
        self.execute_raw::<O, I>(client, operands, unbound_in, out, aux_out, None, workspace)
    }

    /// Validates launch preconditions and dispatches a unit, plane, or cube composition kernel
    /// with optional caller-bound [`TileOperand`] input, auxiliary tile output, and writable
    /// [`RawOutputsLaunch`] bundle into `out` on `client`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching when preconditions fail or the blueprint's
    /// scope requires [`execute_hypercube`](Self::execute_hypercube).
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards runtime operand bundle, optional unbound input, destination, auxiliary output, raw outputs, and workspace"
    )]
    pub fn execute_raw<O: DestinationLaunch, I: TileOperand>(
        &self,
        client: &Client,
        operands: LaunchOperands,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        raw_outputs: Option<RawOutputsLaunch>,
        workspace: Option<&PlainTensor>,
    ) -> Result<(), Decline> {
        execute_raw_inner::<O, I>(
            &self.inner,
            client,
            operands,
            unbound_in,
            out,
            aux_out,
            raw_outputs,
            workspace,
        )
    }

    /// Validates launch preconditions and dispatches a hypercube-scope composition kernel into
    /// `out` on `client`, supporting both last-arrival merges (with bound `slots` and `arrivals`
    /// in `merge`) and atomic hypercube launches (with [`HypercubeMergeArgs::empty`]).
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching when preconditions fail, the blueprint's
    /// scope is not [`Scope::Hypercube`], `output_width_count` disagrees with [`width`](Self::width),
    /// or a last-arrival launch omits `slots`, `arrivals`, required partial indices, or split
    /// scalars.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards runtime operand bundle, optional unbound input, destination, merge args, and workspace"
    )]
    pub fn execute_hypercube<O: DestinationLaunch, I: TileOperand>(
        &self,
        client: &Client,
        operands: LaunchOperands,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        merge: HypercubeMergeArgs,
        workspace: Option<&PlainTensor>,
    ) -> Result<(), Decline> {
        execute_hypercube_inner::<O, I>(
            &self.inner,
            client,
            operands,
            unbound_in,
            out,
            merge,
            workspace,
        )
    }
}

impl PreparedLaunch {
    /// Wraps a purely prepared [`PreparedStage`] in a shared [`PreparedLaunch`] handle.
    pub(crate) fn from_stage(stage: PreparedStage) -> Self {
        Self {
            inner: Arc::new(PreparedLaunchInner {
                blueprint: stage.blueprint,
                concrete_space: stage.concrete_space,
                grid: stage.grid,
                output_shape: stage.output_shape,
                operand_widths: stage.operand_widths,
                masks_out: stage.masks_out,
                uses_tma_store: stage.uses_tma_store,
                supports_sink: stage.supports_sink,
                supports_region_handoff: stage.supports_region_handoff,
                bind_meta: stage.bind_meta,
                workspace_bytes: stage.workspace_bytes,
                workspace_layout: stage.workspace_layout,
                estimate: stage.estimate,
            }),
        }
    }
}

fn probe_cube_staged_registers_inner<P: Composable + ?Sized>(
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
) -> Option<u32> {
    let ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract:
            Some(CubeTiledContractSettings::Staged {
                microkernel,
                fill_engine,
                filling_planes_count,
                store,
                ..
            }),
        ..
    }) = settings
    else {
        return None;
    };
    let mut recorder = CompositionRecorder::new_materializer();
    problem.describe(&mut recorder);
    let (composition, bindings) = recorder.into_materialized().ok()?;
    let plan = ExecutionPlan::plan(hw, composition, &bindings).ok()?;
    let stage = plan.stages().first()?;
    let specs = TiledContractSpecs::extract(stage).ok()?;
    CubeStagedContractPreparer::probe_registers(
        hw,
        &specs,
        microkernel,
        *fill_engine,
        *filling_planes_count,
        *store,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "delegated raw execution precondition check and dispatch"
)]
fn execute_raw_inner<O: DestinationLaunch, I: TileOperand>(
    inner: &PreparedLaunchInner,
    client: &Client,
    operands: LaunchOperands,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: O::Operand,
    aux_out: Option<TileTensorLaunch>,
    raw_outputs: Option<RawOutputsLaunch>,
    workspace: Option<&PlainTensor>,
) -> Result<(), Decline> {
    check_execute_preconditions(
        inner.workspace_bytes,
        workspace,
        operands.output_width_count,
        inner.blueprint.step_count() == 0,
    )?;
    let max_elem_bytes = operands
        .elements
        .iter()
        .map(|e| e.size().max(1))
        .max()
        .unwrap_or(1);
    let address_type =
        AddressType::from_len(inner.concrete_space.cells().saturating_mul(max_elem_bytes))
            .max(operands.operands.required_address_type())
            .max(
                raw_outputs
                    .as_ref()
                    .map_or(AddressType::U32, RawOutputsLaunch::required_address_type),
            );
    // SAFETY: `inner.grid` and `inner.blueprint` were produced by preparation,
    // `check_execute_preconditions` validated width/workspace/steps, and `PreparedLaunch`'s
    // Assumptions guarantee operands match the prepared partitioning and blueprint.
    unsafe {
        SinkLauncher::launch_scope::<O, I>(
            inner.blueprint.scope(),
            client,
            &inner.grid,
            address_type,
            operands.output_width_count,
            operands.operands,
            unbound_in,
            out,
            aux_out,
            raw_outputs,
            operands.partitioning,
            inner.blueprint.clone(),
            operands.elements,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "delegated hypercube precondition check and dispatch"
)]
fn execute_hypercube_inner<O: DestinationLaunch, I: TileOperand>(
    inner: &PreparedLaunchInner,
    client: &Client,
    operands: LaunchOperands,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: O::Operand,
    merge: HypercubeMergeArgs,
    workspace: Option<&PlainTensor>,
) -> Result<(), Decline> {
    let required_plain_bytes = match merge.slots.is_some() || merge.raw_outputs.is_some() {
        true => 0,
        false => inner.workspace_bytes,
    };
    check_execute_preconditions(
        required_plain_bytes,
        workspace,
        operands.output_width_count,
        inner.blueprint.step_count() == 0,
    )?;
    check_hypercube_preconditions(
        inner,
        operands.output_width_count,
        &operands.operands,
        &merge,
    )?;
    // SAFETY: `inner.grid` and `inner.blueprint` were produced by preparation,
    // `check_hypercube_preconditions` validated scope, width, merge buffers, and split scalars,
    // and `PreparedLaunch`'s Assumptions guarantee operands match the prepared partitioning.
    unsafe {
        HypercubeRoutine::launch::<O, I>(
            client,
            &inner.grid,
            operands.output_width_count,
            operands.operands,
            unbound_in,
            out,
            merge.aux_out0,
            merge.aux_out1,
            merge.raw_outputs,
            merge.slots,
            merge.arrivals,
            operands.partitioning,
            inner.blueprint.clone(),
            operands.elements,
        );
    }
    Ok(())
}

fn check_hypercube_preconditions(
    inner: &PreparedLaunchInner,
    output_width_count: usize,
    operands: &KernelOperandsLaunch,
    merge: &HypercubeMergeArgs,
) -> Result<(), Decline> {
    if inner.blueprint.scope() != Scope::Hypercube {
        return Err(Decline::Broken {
            condition: UNSUPPORTED_EXECUTE_SCOPE,
            cause: None,
        });
    }
    if output_width_count != inner.output_shape.width_count {
        return Err(Decline::Broken {
            condition: OUTPUT_WIDTH_MISMATCH,
            cause: None,
        });
    }
    if let Some(crate::planning::MicrokernelNode::Contract(
        crate::planning::ContractMicrokernel::HypercubeDual(node),
    )) = inner.blueprint.node_at(0)
    {
        if merge.raw_outputs.is_none() {
            return Err(Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                cause: None,
            });
        }
        if node.needs_arrivals() && merge.arrivals.is_none() {
            return Err(Decline::Broken {
                condition: HYPERCUBE_MISSING_ARRIVALS,
                cause: None,
            });
        }
        return Ok(());
    }
    if matches!(
        inner.blueprint.node_at(0),
        Some(crate::planning::MicrokernelNode::Contract(
            crate::planning::ContractMicrokernel::HypercubeDualGrad(_)
        ))
    ) {
        if merge.raw_outputs.is_none() {
            return Err(Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                cause: None,
            });
        }
        return Ok(());
    }
    let Some(layout) = inner.workspace_layout else {
        return Ok(());
    };
    if merge.slots.is_none() || merge.arrivals.is_none() {
        return Err(Decline::Broken {
            condition: HYPERCUBE_NEEDS_MERGE_ARGS,
            cause: None,
        });
    }
    if layout.index_count > 0 && merge.aux_out1.is_none() {
        return Err(Decline::Broken {
            condition: HYPERCUBE_MISSING_PARTIAL_INDICES,
            cause: None,
        });
    }
    let is_contract = matches!(
        inner.blueprint.node_at(0),
        Some(crate::planning::MicrokernelNode::Contract(_))
    );
    if is_contract {
        return Ok(());
    }
    let is_radix_top_k = matches!(
        inner.blueprint.node_at(0),
        Some(crate::planning::MicrokernelNode::Reduce(
            crate::planning::ReduceMicrokernel::HypercubeRadixTopK(_)
        ))
    );
    if matches!(operands.u32_scalar0, ComptimeOptionArgs::None)
        || (!is_radix_top_k && matches!(operands.u32_scalar1, ComptimeOptionArgs::None))
    {
        return Err(Decline::Broken {
            condition: HYPERCUBE_MISSING_SPLIT_SCALARS,
            cause: None,
        });
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Semiring, Space};
    use cubek_microkernel::dual_contract::hypercube::HypercubeUnstagedDualContractMicrokernelSettings;
    use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use super::{
        HYPERCUBE_MISSING_ARRIVALS, HYPERCUBE_MISSING_RAW_OUTPUTS, HypercubeMergeArgs,
        PreparedLaunch, check_hypercube_preconditions,
    };
    use crate::launch::bind_meta::StageBindMeta;
    use crate::launch::operands::KernelOperandsLaunch;
    use crate::launch::raw_outputs::RawOutputsLaunch;
    use crate::plan::ExecutionPlan;
    use crate::prepare::stage::PreparedStage;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        HypercubeCompositionSettings, HypercubeDualContractSettings, ScopeSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    #[test]
    fn stage_bind_meta_box_is_pointer_sized_and_hypercube_preconditions_check_raw_outputs_and_arrivals()
     {
        assert_eq!(size_of::<Option<Box<StageBindMeta>>>(), size_of::<usize>());

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 1),
            (KV, 2),
            (G, 2),
            (Q, 1),
            (S, 1024),
            (D, 64),
            (DV, 64),
        ]));
        let q = pc.input(&[B, KV, G, Q, D]);
        let k = pc.input(&[B, KV, S, D]);
        let v = pc.input(&[B, KV, S, DV]);
        let scale = pc.scalar();
        let scores = pc.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = pc.map(MapOp::Mul, &[scores, scale]);
        let probs = pc.reduce_into(
            scaled,
            Algebra::OnlineSoftmax,
            &[S],
            &[B, KV, G, Q, S],
            None,
        );
        let out = pc.contract(probs, v, Semiring::SumProd, &[S]);
        pc.output(out);
        let bindings = [
            OperandBindingSpec::plain(q, F16).with_inner_dim(D),
            OperandBindingSpec::plain(k, F16).with_inner_dim(D),
            OperandBindingSpec::plain(v, F16).with_inner_dim(DV),
            OperandBindingSpec::plain(out, F16).with_inner_dim(DV),
        ];
        let stage = ExecutionPlan::plan(&h100, pc, &bindings)
            .expect("plan compiles")
            .stages()[0]
            .clone();

        let partial_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let partial_launch = PreparedLaunch::from_stage(
            PreparedStage::prepare(
                &h100,
                &stage,
                &partial_settings,
                WorkspacePolicy::Unbounded,
                None,
                false,
            )
            .expect("partial launch prepares"),
        );

        let la_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let la_launch = PreparedLaunch::from_stage(
            PreparedStage::prepare(
                &h100,
                &stage,
                &la_settings,
                WorkspacePolicy::Unbounded,
                None,
                false,
            )
            .expect("last-arrival launch prepares"),
        );

        let empty_ops = KernelOperandsLaunch::empty();

        // Missing raw_outputs fails for both Partial and LastArrival.
        let missing_raw = HypercubeMergeArgs {
            slots: None,
            arrivals: None,
            aux_out0: None,
            aux_out1: None,
            raw_outputs: None,
        };
        let err = check_hypercube_preconditions(
            &partial_launch.inner,
            partial_launch.output_shape().width_count,
            &empty_ops,
            &missing_raw,
        )
        .expect_err("missing raw_outputs must fail");
        assert!(matches!(
            err,
            cubecl::tile::launch::Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                ..
            }
        ));

        // Partial succeeds with raw_outputs and NO arrivals!
        let with_raw_no_arrivals = HypercubeMergeArgs {
            slots: None,
            arrivals: None,
            aux_out0: None,
            aux_out1: None,
            raw_outputs: Some(RawOutputsLaunch::empty()),
        };
        assert!(
            check_hypercube_preconditions(
                &partial_launch.inner,
                partial_launch.output_shape().width_count,
                &empty_ops,
                &with_raw_no_arrivals,
            )
            .is_ok(),
            "Partial hypercube dual contraction must not require arrivals"
        );

        // LastArrival fails when arrivals is None even if raw_outputs is present.
        let err_la = check_hypercube_preconditions(
            &la_launch.inner,
            la_launch.output_shape().width_count,
            &empty_ops,
            &with_raw_no_arrivals,
        )
        .expect_err("LastArrival without arrivals must fail");
        assert!(matches!(
            err_la,
            cubecl::tile::launch::Decline::Broken {
                condition: HYPERCUBE_MISSING_ARRIVALS,
                ..
            }
        ));
    }
}
