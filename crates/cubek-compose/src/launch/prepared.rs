//! Public prepared-launch facade ([`PreparedLaunch`]), runtime payload ([`LaunchOperands`]),
//! and hypercube merge bundle ([`HypercubeMergeArgs`]).

use std::sync::Arc;

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType};
use cubecl::prelude::{BufferArg, LaunchArg};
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
    "hypercube launch requires bound raw_outputs slots matching its microkernel node";
const HYPERCUBE_MISSING_ARRIVALS: &str =
    "last-arrival hypercube dual-contraction launch requires zeroed arrival counters";
const MISSING_RAW_OUTPUT_SLOTS: &str =
    "launch requires bound raw_outputs slots matching its microkernel node";
const MISSING_AUX_OUTPUT: &str =
    "launch requires a bound auxiliary output tensor for its microkernel node";
const UNEXPECTED_AUX_OUTPUT: &str =
    "launch received an unexpected auxiliary output tensor not expected by its microkernel node";
const MISSING_INPUT_TILES: &str =
    "launch requires bound tile-tensor inputs matching its microkernel program";
const MISSING_F32_SCALARS: &str =
    "launch requires bound runtime f32 scalars matching its microkernel program";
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

/// Shared, validated, client-independent composition launch ready to execute on a matching device.
///
/// Cloning a [`PreparedLaunch`] bumps an internal [`Arc`] reference count with zero allocation and
/// preserves the cached tile [`Launcher`] stored inside [`Grid`].
///
/// # Assumptions
///
/// - Operands supplied to [`execute`](Self::execute), [`execute_with_input`](Self::execute_with_input),
///   [`execute_raw`](Self::execute_raw), or [`execute_hypercube`](Self::execute_hypercube) match
///   the [`CompositionBlueprint`] and [`Grid`] this launch was prepared for.
/// - Any supplied `workspace` lives on the same [`Client`] passed to execution.
///
/// # Guarantees
///
/// - Execution methods return [`Decline::Broken`] before launching on the device if the workspace
///   is smaller than [`workspace_bytes`](Self::workspace_bytes), if `output_width_count` is zero,
///   if the blueprint carries no nodes, if a node's required `aux_out` or `raw_outputs` slots or
///   atomics are missing (or if an unexpected `aux_out` is supplied to a row reduction with no
///   side output), or if a last-arrival hypercube launch omits its scratch `slots` or `arrivals`.
#[derive(Debug, Clone)]
pub struct PreparedLaunch {
    inner: Arc<PreparedStage>,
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
            inner: Arc::new(stage),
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
    inner: &PreparedStage,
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
    check_raw_node_preconditions(
        inner,
        &operands.operands,
        aux_out.is_some(),
        raw_outputs.as_ref(),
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
    inner: &PreparedStage,
    client: &Client,
    operands: LaunchOperands,
    unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
    out: O::Operand,
    merge: HypercubeMergeArgs,
    workspace: Option<&PlainTensor>,
) -> Result<(), Decline> {
    let required_plain_bytes = if merge.slots.is_some() || merge.raw_outputs.is_some() {
        0
    } else {
        inner.workspace_bytes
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

fn require(ok: bool, condition: &'static str) -> Result<(), Decline> {
    if !ok {
        return Err(Decline::Broken {
            condition,
            cause: None,
        });
    }
    Ok(())
}

fn check_hypercube_preconditions(
    inner: &PreparedStage,
    output_width_count: usize,
    operands: &KernelOperandsLaunch,
    merge: &HypercubeMergeArgs,
) -> Result<(), Decline> {
    use crate::planning::{ContractMicrokernel, MicrokernelNode};

    require(
        inner.blueprint.scope() == Scope::Hypercube,
        UNSUPPORTED_EXECUTE_SCOPE,
    )?;
    require(
        output_width_count == inner.output_shape.width_count,
        OUTPUT_WIDTH_MISMATCH,
    )?;
    match inner.blueprint.node_at(0) {
        Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(node))) => {
            check_hypercube_dual_preconditions(node, merge)
        }
        Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDualGrad(node))) => {
            check_hypercube_dual_grad_preconditions(node, merge)
        }
        node => check_hypercube_workspace_preconditions(inner, node, operands, merge),
    }
}

fn check_hypercube_dual_preconditions(
    node: &crate::planning::HypercubeDualContractNode,
    merge: &HypercubeMergeArgs,
) -> Result<(), Decline> {
    let needs_raw3 = matches!(
        node.kind,
        crate::planning::HypercubeDualContractKind::LastArrivalUnstaged { .. }
    );
    let raw_ok = merge
        .raw_outputs
        .as_ref()
        .is_some_and(|raw| raw.has_raw_slots_with_raw3(needs_raw3));
    require(raw_ok, HYPERCUBE_MISSING_RAW_OUTPUTS)?;
    require(
        !node.needs_arrivals() || merge.arrivals.is_some(),
        HYPERCUBE_MISSING_ARRIVALS,
    )
}

fn check_hypercube_dual_grad_preconditions(
    node: &crate::planning::HypercubeDualContractGradNode,
    merge: &HypercubeMergeArgs,
) -> Result<(), Decline> {
    let raw_ok = merge
        .raw_outputs
        .as_ref()
        .is_some_and(|raw| raw.has_atomics_with_second(node.atomic_kv));
    require(raw_ok, HYPERCUBE_MISSING_RAW_OUTPUTS)?;
    require(
        node.atomic_kv || merge.aux_out0.is_some(),
        MISSING_AUX_OUTPUT,
    )
}

fn check_hypercube_workspace_preconditions(
    inner: &PreparedStage,
    node: Option<&crate::planning::MicrokernelNode>,
    operands: &KernelOperandsLaunch,
    merge: &HypercubeMergeArgs,
) -> Result<(), Decline> {
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};

    let Some(layout) = inner.workspace_layout else {
        return Ok(());
    };
    require(
        merge.slots.is_some() && merge.arrivals.is_some(),
        HYPERCUBE_NEEDS_MERGE_ARGS,
    )?;
    require(
        layout.index_count == 0 || merge.aux_out1.is_some(),
        HYPERCUBE_MISSING_PARTIAL_INDICES,
    )?;
    if matches!(node, Some(MicrokernelNode::Contract(_))) {
        return Ok(());
    }
    let needs_second = !matches!(
        node,
        Some(MicrokernelNode::Reduce(
            ReduceMicrokernel::HypercubeRadixTopK(_)
        ))
    );
    require(
        operands.has_split_scalars_with_second(needs_second),
        HYPERCUBE_MISSING_SPLIT_SCALARS,
    )
}

fn check_execute_preconditions(
    required_bytes: usize,
    workspace: Option<&PlainTensor>,
    output_width_count: usize,
    nodes_empty: bool,
) -> Result<(), Decline> {
    let provided_bytes = workspace.map_or(0, PlainTensor::bytes);
    require(provided_bytes >= required_bytes, WORKSPACE_TOO_SMALL)?;
    require(output_width_count > 0, ZERO_OUTPUT_WIDTH)?;
    require(!nodes_empty, EMPTY_COMPOSITION)
}

fn check_raw_node_preconditions(
    inner: &PreparedStage,
    operands: &KernelOperandsLaunch,
    has_aux_out: bool,
    raw_outputs: Option<&RawOutputsLaunch>,
) -> Result<(), Decline> {
    use crate::planning::{
        ContractMicrokernel, CubeDualContractGradKind, MapMicrokernel, MicrokernelNode,
        ReduceMicrokernel,
    };

    match inner.blueprint.node_at(0) {
        Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneOnlineSoftmaxMerge(_))) => require(
            raw_outputs.is_some_and(|raw| raw.has_raw_slots_with_raw3(true)),
            MISSING_RAW_OUTPUT_SLOTS,
        ),
        Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(microkernel))) => {
            check_row_reduce_preconditions(
                microkernel.program(),
                operands,
                has_aux_out,
                raw_outputs,
            )
        }
        Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow { microkernel, .. })) => {
            check_row_reduce_preconditions(
                microkernel.program(),
                operands,
                has_aux_out,
                raw_outputs,
            )
        }
        Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, .. })) => {
            check_row_reduce_preconditions(
                microkernel.program(),
                operands,
                has_aux_out,
                raw_outputs,
            )
        }
        Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, .. })) => {
            check_cube_map_preconditions(microkernel.program(), operands)
        }
        Some(MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(node))) => match node.kind
        {
            CubeDualContractGradKind::ColGrad {
                atomic_sum: true, ..
            } => require(
                raw_outputs.is_some_and(|raw| raw.has_atomics_with_second(false)),
                MISSING_RAW_OUTPUT_SLOTS,
            ),
            CubeDualContractGradKind::RowGrad(_)
            | CubeDualContractGradKind::ColGrad {
                atomic_sum: false, ..
            } => require(has_aux_out, MISSING_AUX_OUTPUT),
        },
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::UnitDualGrad(_) | ContractMicrokernel::PlaneDualGrad(_),
        )) => require(has_aux_out, MISSING_AUX_OUTPUT),
        _ => Ok(()),
    }
}

fn check_row_reduce_preconditions(
    program: cubek_microkernel::row_reduce::RowReduceProgram,
    operands: &KernelOperandsLaunch,
    has_aux_out: bool,
    raw_outputs: Option<&RawOutputsLaunch>,
) -> Result<(), Decline> {
    require(
        operands.tile_input_count_from_zero() >= program.tile_input_count(),
        MISSING_INPUT_TILES,
    )?;
    require(
        operands.f32_scalar_count() >= program.scalar_count,
        MISSING_F32_SCALARS,
    )?;
    require(!program.has_side_output || has_aux_out, MISSING_AUX_OUTPUT)?;
    require(
        program.has_side_output || !has_aux_out,
        UNEXPECTED_AUX_OUTPUT,
    )?;
    require(
        !program.has_amax_output || raw_outputs.is_some_and(RawOutputsLaunch::has_atomic_u32),
        MISSING_RAW_OUTPUT_SLOTS,
    )
}

fn check_cube_map_preconditions(
    program: cubek_microkernel::map::MapProgram,
    operands: &KernelOperandsLaunch,
) -> Result<(), Decline> {
    require(
        operands.tile_input_count_from_zero() >= program.distinct_operand_count(),
        MISSING_INPUT_TILES,
    )?;
    require(
        operands.f32_scalar_count() >= program.scalar_count,
        MISSING_F32_SCALARS,
    )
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
        MISSING_AUX_OUTPUT, MISSING_F32_SCALARS, MISSING_INPUT_TILES, MISSING_RAW_OUTPUT_SLOTS,
        PreparedLaunch, UNEXPECTED_AUX_OUTPUT, check_hypercube_preconditions,
        check_raw_node_preconditions,
    };
    use crate::launch::bind_meta::StageBindMeta;
    use crate::launch::operands::KernelOperandsLaunch;
    use crate::launch::raw_outputs::RawOutputsLaunch;
    use crate::launch::raw_tensor::RawTensorLaunch;
    use crate::plan::ExecutionPlan;
    use crate::prepare::stage::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, CubeDualContractGradSettings, HypercubeCompositionSettings,
        HypercubeDualContractGradSettings, HypercubeDualContractSettings, PlaneCompositionSettings,
        ScopeSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn dummy_raw() -> RawTensorLaunch {
        RawTensorLaunch::f32(cubecl::prelude::TensorArg::Alias {
            input_pos: 0,
            strides: cubecl::zspace::Strides::from([1]),
            shape: cubecl::zspace::Shape::from([1]),
        })
    }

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
            StagePreparer::new()
                .prepare(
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
            StagePreparer::new()
                .prepare(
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

        // Empty RawOutputsLaunch fails because raw0..raw2 are absent.
        let empty_raw = HypercubeMergeArgs {
            slots: None,
            arrivals: None,
            aux_out0: None,
            aux_out1: None,
            raw_outputs: Some(RawOutputsLaunch::empty()),
        };
        let err_empty = check_hypercube_preconditions(
            &partial_launch.inner,
            partial_launch.output_shape().width_count,
            &empty_ops,
            &empty_raw,
        )
        .expect_err("empty raw_outputs must fail when raw0..raw2 are required");
        assert!(matches!(
            err_empty,
            cubecl::tile::launch::Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                ..
            }
        ));

        // Partial succeeds with raw0..raw2 bound and NO arrivals.
        let with_slots_no_arrivals = HypercubeMergeArgs {
            slots: None,
            arrivals: None,
            aux_out0: None,
            aux_out1: None,
            raw_outputs: Some(RawOutputsLaunch::partial_slots(
                dummy_raw(),
                dummy_raw(),
                dummy_raw(),
                None,
                None,
            )),
        };
        assert!(
            check_hypercube_preconditions(
                &partial_launch.inner,
                partial_launch.output_shape().width_count,
                &empty_ops,
                &with_slots_no_arrivals,
            )
            .is_ok(),
            "Partial hypercube dual contraction must not require arrivals or raw3"
        );

        // LastArrivalUnstaged without raw3 fails with HYPERCUBE_MISSING_RAW_OUTPUTS.
        let err_la_no_out = check_hypercube_preconditions(
            &la_launch.inner,
            la_launch.output_shape().width_count,
            &empty_ops,
            &with_slots_no_arrivals,
        )
        .expect_err("LastArrivalUnstaged without raw3 must fail");
        assert!(matches!(
            err_la_no_out,
            cubecl::tile::launch::Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                ..
            }
        ));

        // LastArrivalUnstaged with raw0..raw3 bound but arrivals None fails with HYPERCUBE_MISSING_ARRIVALS.
        let with_raw3_no_arrivals = HypercubeMergeArgs {
            slots: None,
            arrivals: None,
            aux_out0: None,
            aux_out1: None,
            raw_outputs: Some(RawOutputsLaunch::partial_slots(
                dummy_raw(),
                dummy_raw(),
                dummy_raw(),
                Some(dummy_raw()),
                None,
            )),
        };
        let err_la = check_hypercube_preconditions(
            &la_launch.inner,
            la_launch.output_shape().width_count,
            &empty_ops,
            &with_raw3_no_arrivals,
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

    #[test]
    fn raw_and_hypercube_preconditions_validate_slots_atomics_and_aux_outputs() {
        use cubecl::features::MmaConfig;
        use cubecl::tile::stage::Pipelining;
        use cubecl::tile::{Dimension, Monoid};
        use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;

        let shape = |(m, n, k)| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let h100 = devices::offering_mma(
            devices::offering_cmma(
                devices::bare_h100(),
                [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
            ),
            [shape((16, 8, 16))],
        );

        // 1. PlaneOnlineSoftmaxMerge requires raw0..raw3.
        const SPLIT: Dimension = Dimension(9);
        let mut merge_pc = ProblemComposition::new(Space::new(&[
            (B, 1),
            (KV, 2),
            (G, 2),
            (Q, 1),
            (SPLIT, 4),
            (DV, 64),
        ]));
        let partials = merge_pc.input(&[B, KV, G, Q, SPLIT, DV]);
        let merged = merge_pc.reduce_into(
            partials,
            Algebra::OnlineSoftmax,
            &[SPLIT],
            &[B, KV, G, Q, DV],
            None,
        );
        merge_pc.output(merged);
        let merge_stage = ExecutionPlan::plan(
            &h100,
            merge_pc,
            &[
                OperandBindingSpec::plain(partials, F32),
                OperandBindingSpec::plain(merged, F16),
            ],
        )
        .expect("merge plan")
        .stages()[0]
            .clone();
        let merge_launch = PreparedLaunch::from_stage(
            StagePreparer::new()
                .prepare(
                    &h100,
                    &merge_stage,
                    &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect("merge prepares"),
        );
        let missing_raw3 =
            RawOutputsLaunch::partial_slots(dummy_raw(), dummy_raw(), dummy_raw(), None, None);
        let with_raw3 = RawOutputsLaunch::partial_slots(
            dummy_raw(),
            dummy_raw(),
            dummy_raw(),
            Some(dummy_raw()),
            None,
        );
        let empty_ops = KernelOperandsLaunch::empty();
        assert!(matches!(
            check_raw_node_preconditions(
                &merge_launch.inner,
                &empty_ops,
                false,
                Some(&missing_raw3)
            ),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: MISSING_RAW_OUTPUT_SLOTS,
                ..
            })
        ));
        assert!(
            check_raw_node_preconditions(&merge_launch.inner, &empty_ops, false, Some(&with_raw3))
                .is_ok()
        );

        // 2. CubeDualGrad ColGrad direct requires aux_out; atomic_sum requires raw_outputs.atomic0.
        let build_grad_stage = |joint: bool| {
            let mut pc = ProblemComposition::new(Space::new(&[
                (B, 1),
                (KV, 2),
                (G, 2),
                (Q, 64),
                (S, 64),
                (D, 64),
                (DV, 64),
            ]));
            let q = pc.input(&[B, KV, G, Q, D]);
            let k = pc.input(&[B, KV, S, D]);
            let v = pc.input(&[B, KV, S, DV]);
            let d_o = pc.input(&[B, KV, G, Q, DV]);
            let lse = pc.input(&[B, KV, G, Q]);
            let delta = pc.input(&[B, KV, G, Q]);
            let scale = pc.scalar();
            let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
            let scaled = pc.map(MapOp::Mul, &[raw_scores, scale]);
            let shifted = pc.map(MapOp::Sub, &[scaled, lse]);
            let p = pc.map(MapOp::Exp2, &[shifted]);
            let d_p = pc.contract(d_o, v, Semiring::SumProd, &[DV]);
            let centered = pc.map(MapOp::Sub, &[d_p, delta]);
            let d_s_raw = pc.map(MapOp::Mul, &[p, centered]);
            let d_s = pc.map(MapOp::Mul, &[d_s_raw, scale]);
            let d_k = pc.contract(d_s, q, Semiring::SumProd, &[G, Q]);
            let d_v = pc.contract(p, d_o, Semiring::SumProd, &[G, Q]);
            let mut bindings = vec![
                OperandBindingSpec::plain(q, F16).with_inner_dim(D),
                OperandBindingSpec::plain(k, F16).with_inner_dim(D),
                OperandBindingSpec::plain(v, F16).with_inner_dim(DV),
                OperandBindingSpec::plain(d_o, F16).with_inner_dim(DV),
                OperandBindingSpec::plain(lse, F32),
                OperandBindingSpec::plain(delta, F32),
                OperandBindingSpec::plain(d_k, F16).with_inner_dim(D),
                OperandBindingSpec::plain(d_v, F16).with_inner_dim(DV),
            ];
            pc.output(d_k).output(d_v);
            if joint {
                let d_q = pc.contract(d_s, k, Semiring::SumProd, &[S]);
                pc.output(d_q);
                bindings.push(OperandBindingSpec::plain(d_q, F16).with_inner_dim(D));
            }
            let _ = Monoid::Sum;
            ExecutionPlan::plan(&h100, pc, &bindings)
                .expect("grad plan")
                .stages()[0]
                .clone()
        };

        let col_stage = build_grad_stage(false);
        let cube_direct = PreparedLaunch::from_stage(
            StagePreparer::new()
                .prepare(
                    &h100,
                    &col_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings {
                        dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                            microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                            heads_apart: false,
                        }),
                        ..CubeCompositionSettings::DEFAULT
                    }),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect("cube direct col grad prepares"),
        );
        assert!(matches!(
            check_raw_node_preconditions(&cube_direct.inner, &empty_ops, false, None),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: MISSING_AUX_OUTPUT,
                ..
            })
        ));
        assert!(check_raw_node_preconditions(&cube_direct.inner, &empty_ops, true, None).is_ok());

        let cube_atomic = PreparedLaunch::from_stage(
            StagePreparer::new()
                .prepare(
                    &h100,
                    &col_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings {
                        dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                            microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                            heads_apart: true,
                        }),
                        ..CubeCompositionSettings::DEFAULT
                    }),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect("cube atomic col grad prepares"),
        );
        assert!(matches!(
            check_raw_node_preconditions(
                &cube_atomic.inner,
                &empty_ops,
                false,
                Some(&RawOutputsLaunch::empty())
            ),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: MISSING_RAW_OUTPUT_SLOTS,
                ..
            })
        ));

        // 3. HypercubeDualGrad requires atomic0 (+ atomic1 when atomic_kv, or aux_out0 when !atomic_kv).
        let joint_stage = build_grad_stage(true);
        let hc_joint = PreparedLaunch::from_stage(
            HypercubeDualContractGradSettings::listed_microkernels(&h100)
                .into_iter()
                .find_map(|microkernel| {
                    StagePreparer::new()
                        .prepare(
                            &h100,
                            &joint_stage,
                            &ScopeSettings::Hypercube(HypercubeCompositionSettings {
                                dual_contract_grad: Some(HypercubeDualContractGradSettings {
                                    microkernel,
                                    pipelining: Pipelining::SINGLE,
                                    heads_apart: true,
                                }),
                                ..HypercubeCompositionSettings::DEFAULT
                            }),
                            WorkspacePolicy::Absent,
                            None,
                            false,
                        )
                        .ok()
                })
                .expect("at least one listed hypercube joint grad setting prepares"),
        );
        let empty_ops = KernelOperandsLaunch::empty();
        assert!(matches!(
            check_hypercube_preconditions(
                &hc_joint.inner,
                hc_joint.output_shape().width_count,
                &empty_ops,
                &HypercubeMergeArgs {
                    raw_outputs: Some(RawOutputsLaunch::empty()),
                    ..HypercubeMergeArgs::empty()
                },
            ),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: HYPERCUBE_MISSING_RAW_OUTPUTS,
                ..
            })
        ));
    }

    fn prepare_row_reduce_stages(
        with_side_out: bool,
        with_amax: bool,
    ) -> Vec<crate::prepare::PreparedStage> {
        use cubecl::ir::UIntKind;
        use cubecl::tile::Monoid;
        use cubek_std::matmul_dimensions::{K, M};

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (K, 128)]));
        let x = pc.input(&[M, K]);
        let r = pc.input(&[M, K]);
        let eps = pc.scalar();
        let added = pc.map(MapOp::Add, &[x, r]);
        let sq = pc.map(MapOp::Mul, &[added, added]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let out = pc.map(MapOp::Mul, &[added, rsqrt]);
        let amax = with_amax.then(|| pc.reduce(out, Algebra::MaxAbs, &[M, K]));
        for id in with_side_out
            .then_some(added)
            .into_iter()
            .chain(core::iter::once(out))
            .chain(amax)
        {
            pc.output(id);
        }
        let bindings: Vec<_> = [
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(r, F16),
            OperandBindingSpec::plain(out, F16),
        ]
        .into_iter()
        .chain(with_side_out.then(|| OperandBindingSpec::plain(added, F16)))
        .chain(amax.map(|id| OperandBindingSpec::plain(id, ElemType::UInt(UIntKind::U32))))
        .collect();
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("plans");
        let stage = &plan.stages()[0];
        let preparer = StagePreparer::new();
        [
            ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings {
                row_reduce: crate::settings::CubeRowReduceMode::Groups,
                ..CubeCompositionSettings::DEFAULT
            }),
        ]
        .into_iter()
        .map(|settings| {
            preparer
                .prepare(
                    &h100,
                    stage,
                    &settings,
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect("prepares")
        })
        .collect()
    }

    fn dummy_atomic_u32_raw() -> RawOutputsLaunch {
        RawOutputsLaunch::atomic_u32(cubecl::prelude::BufferArg::Alias {
            input_pos: 0,
            length: [1],
        })
    }

    fn dummy_tile_tensor_launch() -> cubecl::tile::TileTensorLaunch {
        use cubecl::tile::{Dimension, TileSpec, TileTensorLaunch};
        let tensor = cubecl::prelude::TensorArg::Alias {
            input_pos: 0,
            strides: cubecl::zspace::Strides::from([1]),
            shape: cubecl::zspace::Shape::from([1]),
        };
        TileTensorLaunch::new(tensor, F16, 1, TileSpec::direct(&[Dimension(0)]))
    }

    fn dummy_row_reduce_operands(tile_count: usize, scalar_count: usize) -> KernelOperandsLaunch {
        let mut inputs = [const { None }; 6];
        for slot in inputs.iter_mut().take(tile_count) {
            *slot = Some(dummy_tile_tensor_launch());
        }
        let scalars = vec![1e-5f32; scalar_count];
        KernelOperandsLaunch::with_inputs_and_f32_scalars(inputs, &scalars)
    }

    #[test]
    fn row_reduce_preconditions_decline_broken_when_side_out_is_missing() {
        let atomic_out = dummy_atomic_u32_raw();
        let operands = dummy_row_reduce_operands(2, 1);
        for prepared in prepare_row_reduce_stages(true, true) {
            assert!(matches!(
                check_raw_node_preconditions(&prepared, &operands, false, Some(&atomic_out)),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: MISSING_AUX_OUTPUT,
                    ..
                })
            ));
        }
    }

    #[test]
    fn row_reduce_preconditions_decline_broken_when_side_out_is_unexpected() {
        let operands = dummy_row_reduce_operands(2, 1);
        for prepared in prepare_row_reduce_stages(false, false) {
            assert!(matches!(
                check_raw_node_preconditions(&prepared, &operands, true, None),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: UNEXPECTED_AUX_OUTPUT,
                    ..
                })
            ));
        }
    }

    #[test]
    fn row_reduce_preconditions_decline_broken_when_amax_raw_outputs_is_missing() {
        let operands = dummy_row_reduce_operands(2, 1);
        for prepared in prepare_row_reduce_stages(true, true) {
            assert!(matches!(
                check_raw_node_preconditions(&prepared, &operands, true, None),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: MISSING_RAW_OUTPUT_SLOTS,
                    ..
                })
            ));
            assert!(matches!(
                check_raw_node_preconditions(
                    &prepared,
                    &operands,
                    true,
                    Some(&RawOutputsLaunch::empty())
                ),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: MISSING_RAW_OUTPUT_SLOTS,
                    ..
                })
            ));
        }
    }

    #[test]
    fn row_reduce_preconditions_decline_broken_when_tiles_or_scalars_are_missing() {
        let atomic_out = dummy_atomic_u32_raw();
        let few_tiles = dummy_row_reduce_operands(1, 1);
        let no_scalars = dummy_row_reduce_operands(2, 0);
        for prepared in prepare_row_reduce_stages(true, true) {
            assert!(matches!(
                check_raw_node_preconditions(&prepared, &few_tiles, true, Some(&atomic_out)),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: MISSING_INPUT_TILES,
                    ..
                })
            ));
            assert!(matches!(
                check_raw_node_preconditions(&prepared, &no_scalars, true, Some(&atomic_out)),
                Err(cubecl::tile::launch::Decline::Broken {
                    condition: MISSING_F32_SCALARS,
                    ..
                })
            ));
        }
    }

    #[test]
    fn row_reduce_preconditions_accept_bound_side_out_and_amax() {
        let atomic_out = dummy_atomic_u32_raw();
        let operands = dummy_row_reduce_operands(2, 1);
        for prepared in prepare_row_reduce_stages(true, true) {
            assert!(
                check_raw_node_preconditions(&prepared, &operands, true, Some(&atomic_out)).is_ok()
            );
        }
    }

    #[test]
    fn cube_map_preconditions_decline_broken_when_tiles_or_scalars_are_missing() {
        use cubek_std::matmul_dimensions::{K, M};

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let a = pc.input(&[M, K]);
        let b = pc.input(&[M, K]);
        let s0 = pc.scalar();
        let s1 = pc.scalar();
        let sum = pc.map(MapOp::Add, &[a, b]);
        let scaled = pc.map(MapOp::Mul, &[sum, s0]);
        let out = pc.map(MapOp::Add, &[scaled, s1]);
        pc.output(out);
        let bindings = [
            OperandBindingSpec::plain(a, F16),
            OperandBindingSpec::plain(b, F16),
            OperandBindingSpec::plain(out, F16),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("plans");
        let prepared = StagePreparer::new()
            .prepare(
                &h100,
                &plan.stages()[0],
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("prepares");

        let ok = dummy_row_reduce_operands(2, 2);
        let missing_tile = dummy_row_reduce_operands(1, 2);
        let missing_scalar = dummy_row_reduce_operands(2, 1);

        assert!(check_raw_node_preconditions(&prepared, &ok, false, None).is_ok());
        assert!(matches!(
            check_raw_node_preconditions(&prepared, &missing_tile, false, None),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: MISSING_INPUT_TILES,
                ..
            })
        ));
        assert!(matches!(
            check_raw_node_preconditions(&prepared, &missing_scalar, false, None),
            Err(cubecl::tile::launch::Decline::Broken {
                condition: MISSING_F32_SCALARS,
                ..
            })
        ));
    }
}
