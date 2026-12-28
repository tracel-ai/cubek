//! Crate-private behavior struct ([`AttentionBackwardBinder`]) preparing, estimating, binding,
//! and launching every attention-backward stage through `cubek-compose`.

use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
use crate::kernels::{
    AttentionBackwardCopyCastProblem, AttentionBackwardProblem, AttentionBackwardTensors,
    KeyGradientSums, KeyHeads, KeyHeadsBlueprint, QueryGradientSum,
};
use cubecl::tile::Launcher;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, Buffered, Decline, StoredTileOperand};
use cubek_compose::settings::{DualContractGradOperand, G, ScopeSettings};
use cubek_compose::{
    AtomicDestination, Composable, DualContractGradBindMeta, HypercubeMergeArgs,
    KernelOperandsLaunch, LaunchOperands, PreparedLaunch, RawOutputsLaunch, WorkspacePolicy,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};
use cubek_std::tensor::PlainTensor;

const PREPARED_REQUIRES_GRAD_META: &str =
    "a prepared adjoint dual-contraction launch carries dual-contraction-grad binding metadata";
const PREPARED_REQUIRES_WIDTHS: &str =
    "a prepared plane helper launch carries settled operand vector widths";
const PREPARED_REQUIRES_KEY_SUMS: &str =
    "an atomic key-gradient launch requires zeroed key and value gradient sum buffers";

/// Crate-private behavior struct preparing, estimating, binding, and dispatching attention
/// backward stages through `cubek-compose`'s [`PreparedLaunch`].
pub(crate) struct AttentionBackwardBinder;

impl AttentionBackwardBinder {
    /// Prepares a single-stage `Composable` backward view on `hw` at `settings` through the
    /// structural planner cache, including its analytical [`KernelEstimate`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when planning or scope-routine preparation declines on `hw`.
    pub(crate) fn prepare_stage<P: Composable>(
        hw: &Hardware,
        problem: &P,
        settings: &ScopeSettings,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable_estimated(
            hw,
            problem,
            settings,
            WorkspacePolicy::Absent,
            None,
        )
    }

    /// Reads the analytical [`KernelEstimate`] carried on `launch`.
    pub(crate) fn estimate_stage(launch: &PreparedLaunch) -> KernelEstimate {
        launch
            .estimate()
            .cloned()
            .unwrap_or_else(|| KernelEstimate::from(launch.grid()))
    }

    /// Wraps `walk` into a [`KeyHeadsBlueprint`], preparing the follow-up key/value copy-cast when
    /// `key_heads` is [`KeyHeads::Apart`].
    pub(crate) fn prepare_key_heads(
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        key_heads: KeyHeads,
        walk: PreparedLaunch,
    ) -> Result<KeyHeadsBlueprint, Decline> {
        if !key_heads.is_apart() {
            return Ok(KeyHeadsBlueprint::Together(walk));
        }
        let cast = Self::prepare_stage(
            hw,
            &AttentionBackwardCopyCastProblem::key_gradients(problem),
            &AttentionBackwardScheduleMapper::map_copy_cast(),
        )?;
        Ok(KeyHeadsBlueprint::Apart { sums: walk, cast })
    }

    /// Dispatches the key walk via `launch_walk`, allocating zeroed [`KeyGradientSums`] and
    /// running the follow-up copy-cast when heads are apart.
    pub(crate) fn dispatch_key_heads(
        keys: &KeyHeadsBlueprint,
        tensors: &AttentionBackwardTensors,
        launch_walk: impl FnOnce(&PreparedLaunch, Option<&KeyGradientSums>) -> Result<(), Decline>,
    ) -> Result<(), Decline> {
        match keys {
            KeyHeadsBlueprint::Together(walk) => launch_walk(walk, None),
            KeyHeadsBlueprint::Apart { sums: walk, cast } => {
                let sums = KeyGradientSums::zeros(tensors);
                launch_walk(walk, Some(&sums))?;
                Self::bind_and_launch_cast_keys(tensors, cast, &sums)
            }
        }
    }

    /// Returns the analytical [`KernelEstimate`]s of `keys`' stages in launch order.
    pub(crate) fn key_heads_estimates(keys: &KeyHeadsBlueprint) -> [Option<KernelEstimate>; 2] {
        match keys {
            KeyHeadsBlueprint::Together(walk) => [Some(Self::estimate_stage(walk)), None],
            KeyHeadsBlueprint::Apart { sums: walk, cast } => [
                Some(Self::estimate_stage(walk)),
                Some(Self::estimate_stage(cast)),
            ],
        }
    }

    /// Binds and launches a unit, plane, or cube `RowGrad` (`dQ`, `delta`) stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks adjoint metadata or binding/launch
    /// preconditions fail.
    pub(crate) fn bind_and_launch_row_grad(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        let meta = grad_meta(prepared)?;
        let client = tensors.client();
        let problem = tensors.problem();
        let launcher = prepared.launcher(client)?;
        let views = tensors.views();

        let operands = bind_six_inputs(
            &launcher,
            [
                (&views.lhs, DualContractGradOperand::Lhs),
                (&views.rhs0, DualContractGradOperand::Rhs0),
                (&views.rhs1, DualContractGradOperand::Rhs1),
                (&views.out, DualContractGradOperand::Out),
                (&views.out_grad, DualContractGradOperand::OutGrad),
                (&views.logsumexp, DualContractGradOperand::Logsumexp),
            ],
            &problem,
            tensors.scale(),
            meta,
        )?;
        let d_q = bind_operand(
            &launcher,
            &views.lhs_grad,
            DualContractGradOperand::LhsGrad,
            meta,
        )?;
        let delta = bind_operand(
            &launcher,
            &views.row_dot,
            DualContractGradOperand::RowDot,
            meta,
        )?;
        execute_buffered(
            client,
            prepared,
            &launcher,
            operands,
            meta.kernel_elements,
            d_q,
            Some(delta.arg()),
        )
    }

    /// Binds and launches a unit, plane, or cube `ColGrad` (`dK`, `dV`) stage, writing directly
    /// into gradients when `!meta.atomic_kv` or accumulating atomically into `key_sums` when
    /// `meta.atomic_kv`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks adjoint metadata, `key_sums` is missing for
    /// an atomic launch, or binding/launch preconditions fail.
    pub(crate) fn bind_and_launch_col_grad(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
        key_sums: Option<&KeyGradientSums>,
    ) -> Result<(), Decline> {
        let meta = grad_meta(prepared)?;
        let client = tensors.client();
        let problem = tensors.problem();
        let launcher = prepared.launcher(client)?;
        let operands = bind_col_inputs(tensors, &launcher, &problem, meta)?;

        if meta.atomic_kv {
            let (key_summed, value_summed) =
                bind_key_sums(&launcher, key_sums, problem.group, meta)?;
            let raw_out = RawOutputsLaunch::one_atomic(value_summed.atomic::<f32>());
            return prepared.execute_raw::<AtomicDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: meta.kernel_elements,
                    output_width_count: prepared.width(),
                },
                None,
                key_summed,
                None,
                Some(raw_out),
                None,
            );
        }

        let (d_k, d_v) = bind_kv_outputs(&launcher, tensors, meta)?;
        execute_buffered(
            client,
            prepared,
            &launcher,
            operands,
            meta.kernel_elements,
            d_k,
            Some(d_v.arg()),
        )
    }

    /// Binds and launches a hypercube `JointGrad` (`dK`, `dV`, atomic `dQ`) stage, writing `dK`
    /// and `dV` directly when `!meta.atomic_kv` or accumulating atomically into `key_sums` when
    /// `meta.atomic_kv`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks adjoint metadata, `key_sums` is missing for
    /// a heads-apart launch, or binding/launch preconditions fail.
    pub(crate) fn bind_and_launch_joint_grad(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
        key_sums: Option<&KeyGradientSums>,
        query_sum: &QueryGradientSum,
    ) -> Result<(), Decline> {
        let meta = grad_meta(prepared)?;
        let client = tensors.client();
        let problem = tensors.problem();
        let launcher = prepared.launcher(client)?;
        let operands = bind_col_inputs(tensors, &launcher, &problem, meta)?;
        let query_summed = bind_beside(
            &launcher,
            &query_sum.0,
            DualContractGradOperand::LhsGrad,
            problem.group,
            meta,
        )?;
        let launch_operands = LaunchOperands {
            partitioning: launcher.partitioning_arg(),
            operands,
            elements: meta.kernel_elements,
            output_width_count: prepared.width(),
        };

        if meta.atomic_kv {
            let (key_summed, value_summed) =
                bind_key_sums(&launcher, key_sums, problem.group, meta)?;
            let raw_out = RawOutputsLaunch::two_atomics(
                value_summed.atomic::<f32>(),
                query_summed.atomic::<f32>(),
            );
            return prepared.execute_hypercube::<AtomicDestination, StoredTileOperand>(
                client,
                launch_operands,
                None,
                key_summed,
                HypercubeMergeArgs {
                    raw_outputs: Some(raw_out),
                    ..HypercubeMergeArgs::empty()
                },
                None,
            );
        }

        let (d_k, d_v) = bind_kv_outputs(&launcher, tensors, meta)?;
        let raw_out = RawOutputsLaunch::one_atomic(query_summed.atomic::<f32>());
        prepared.execute_hypercube::<Buffered, StoredTileOperand>(
            client,
            launch_operands,
            None,
            (d_k, Write::Replace),
            HypercubeMergeArgs {
                aux_out0: Some(d_v.arg()),
                raw_outputs: Some(raw_out),
                ..HypercubeMergeArgs::empty()
            },
            None,
        )
    }

    /// Binds and launches the standalone plane row-dot (`delta`) stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks settled operand widths or binding/launch
    /// preconditions fail.
    pub(crate) fn bind_and_launch_delta(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        let [out_w, out_grad_w, delta_w] = operand_widths(prepared)?;
        let client = tensors.client();
        let launcher = prepared.launcher(client)?;
        let views = tensors.views();
        let out = bind_with_width(&launcher, &views.out, DualContractGradOperand::Out, out_w)?;
        let out_grad = bind_with_width(
            &launcher,
            &views.out_grad,
            DualContractGradOperand::OutGrad,
            out_grad_w,
        )?;
        let delta = bind_with_width(
            &launcher,
            &views.row_dot,
            DualContractGradOperand::RowDot,
            delta_w,
        )?;
        let sum = AttentionBackwardProblem::SUM;
        execute_buffered(
            client,
            prepared,
            &launcher,
            KernelOperandsLaunch::two_inputs(out.arg(), out_grad.arg()),
            [sum, sum, sum, sum],
            delta,
            None,
        )
    }

    /// Binds and launches the plane copy-cast draining `query_sum` into `tensors`' query gradient.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks settled operand widths or binding/launch
    /// preconditions fail.
    pub(crate) fn bind_and_launch_cast_query(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
        query_sum: &QueryGradientSum,
    ) -> Result<(), Decline> {
        let [width, _, _] = operand_widths(prepared)?;
        let client = tensors.client();
        let problem = tensors.problem();
        let launcher = prepared.launcher(client)?;
        let sum_view = AttentionBackwardTensors::grouped(&query_sum.0, problem.group);
        let src = bind_with_width(
            &launcher,
            &sum_view,
            DualContractGradOperand::LhsGrad,
            width,
        )?;
        let dst = bind_with_width(
            &launcher,
            &tensors.views().lhs_grad,
            DualContractGradOperand::LhsGrad,
            width,
        )?;
        let sum = AttentionBackwardProblem::SUM;
        execute_buffered(
            client,
            prepared,
            &launcher,
            KernelOperandsLaunch::one_input(src.arg()),
            [sum, sum, sum, problem.element],
            dst,
            None,
        )
    }

    /// Binds and launches the paired plane copy-cast draining `key_sums` into `tensors`' key and
    /// value gradients.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks settled operand widths or binding/launch
    /// preconditions fail.
    pub(crate) fn bind_and_launch_cast_keys(
        tensors: &AttentionBackwardTensors,
        prepared: &PreparedLaunch,
        key_sums: &KeyGradientSums,
    ) -> Result<(), Decline> {
        let [w_key, w_val, _] = operand_widths(prepared)?;
        let client = tensors.client();
        let problem = tensors.problem();
        let launcher = prepared.launcher(client)?;
        let views = tensors.views();
        let key_src = bind_with_width(
            &launcher,
            &key_sums.key,
            DualContractGradOperand::Rhs0Grad,
            w_key,
        )?;
        let val_src = bind_with_width(
            &launcher,
            &key_sums.value,
            DualContractGradOperand::Rhs1Grad,
            w_val,
        )?;
        let key_dst = bind_with_width(
            &launcher,
            &views.rhs0_grad,
            DualContractGradOperand::Rhs0Grad,
            w_key,
        )?;
        let val_dst = bind_with_width(
            &launcher,
            &views.rhs1_grad,
            DualContractGradOperand::Rhs1Grad,
            w_val,
        )?;
        let sum = AttentionBackwardProblem::SUM;
        execute_buffered(
            client,
            prepared,
            &launcher,
            KernelOperandsLaunch::two_inputs(key_src.arg(), val_src.arg()),
            [sum, sum, sum, problem.element],
            key_dst,
            Some(val_dst.arg()),
        )
    }
}

fn operand_widths(prepared: &PreparedLaunch) -> Result<[usize; 3], Decline> {
    prepared.operand_widths().ok_or_else(|| Decline::Broken {
        condition: PREPARED_REQUIRES_WIDTHS,
        cause: None,
    })
}

fn execute_buffered(
    client: &cubecl::client::Client,
    prepared: &PreparedLaunch,
    launcher: &Launcher,
    operands: KernelOperandsLaunch,
    elements: [cubecl::ir::ElemType; 4],
    out: Bound,
    aux0: Option<cubecl::tile::TileTensorLaunch>,
) -> Result<(), Decline> {
    prepared.execute_raw::<Buffered, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: launcher.partitioning_arg(),
            operands,
            elements,
            output_width_count: prepared.width(),
        },
        None,
        (out, Write::Replace),
        aux0,
        None,
        None,
    )
}

fn bind_key_sums(
    launcher: &Launcher,
    key_sums: Option<&KeyGradientSums>,
    group: usize,
    meta: &DualContractGradBindMeta,
) -> Result<(Bound, Bound), Decline> {
    let Some(sums) = key_sums else {
        return Breakable::broken(PREPARED_REQUIRES_KEY_SUMS);
    };
    let key_summed = bind_beside(
        launcher,
        &sums.key,
        DualContractGradOperand::Rhs0Grad,
        group,
        meta,
    )?;
    let value_summed = bind_beside(
        launcher,
        &sums.value,
        DualContractGradOperand::Rhs1Grad,
        group,
        meta,
    )?;
    Ok((key_summed, value_summed))
}

fn bind_kv_outputs(
    launcher: &Launcher,
    tensors: &AttentionBackwardTensors,
    meta: &DualContractGradBindMeta,
) -> Result<(Bound, Bound), Decline> {
    let views = tensors.views();
    let d_k = bind_operand(
        launcher,
        &views.rhs0_grad,
        DualContractGradOperand::Rhs0Grad,
        meta,
    )?;
    let d_v = bind_operand(
        launcher,
        &views.rhs1_grad,
        DualContractGradOperand::Rhs1Grad,
        meta,
    )?;
    Ok((d_k, d_v))
}

fn grad_meta(prepared: &PreparedLaunch) -> Result<&DualContractGradBindMeta, Decline> {
    prepared
        .dual_contract_grad_meta()
        .ok_or_else(|| Decline::Broken {
            condition: PREPARED_REQUIRES_GRAD_META,
            cause: None,
        })
}

fn bind_operand(
    launcher: &Launcher,
    view: &PlainTensor,
    operand: DualContractGradOperand,
    meta: &DualContractGradBindMeta,
) -> Result<Bound, Decline> {
    bind_with_width(launcher, view, operand, meta.widths.get(operand))
}

fn bind_beside(
    launcher: &Launcher,
    tensor: &PlainTensor,
    operand: DualContractGradOperand,
    group: usize,
    meta: &DualContractGradBindMeta,
) -> Result<Bound, Decline> {
    let view = match operand.dimensions().contains(&G) {
        true => AttentionBackwardTensors::grouped(tensor, group),
        false => tensor.clone(),
    };
    bind_with_width(launcher, &view, operand, meta.widths.get(operand))
}

fn bind_with_width(
    launcher: &Launcher,
    view: &PlainTensor,
    operand: DualContractGradOperand,
    width: usize,
) -> Result<Bound, Decline> {
    launcher
        .arg(view.binding().clone(), view.elem())
        .dimensions(operand.dimensions())
        .vectorize(width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)
}

fn bind_six_inputs(
    launcher: &Launcher,
    inputs: [(&PlainTensor, DualContractGradOperand); 6],
    problem: &AttentionBackwardProblem,
    scale: f32,
    meta: &DualContractGradBindMeta,
) -> Result<KernelOperandsLaunch, Decline> {
    let [a, b, c, d, e, f] = inputs;
    let bound = [
        bind_operand(launcher, a.0, a.1, meta)?.arg(),
        bind_operand(launcher, b.0, b.1, meta)?.arg(),
        bind_operand(launcher, c.0, c.1, meta)?.arg(),
        bind_operand(launcher, d.0, d.1, meta)?.arg(),
        bind_operand(launcher, e.0, e.1, meta)?.arg(),
        bind_operand(launcher, f.0, f.1, meta)?.arg(),
    ];
    Ok(KernelOperandsLaunch::six_inputs_with_scalars(
        bound,
        problem.seq_q as u32,
        problem.seq_kv as u32,
        scale,
    ))
}

fn bind_col_inputs(
    tensors: &AttentionBackwardTensors,
    launcher: &Launcher,
    problem: &AttentionBackwardProblem,
    meta: &DualContractGradBindMeta,
) -> Result<KernelOperandsLaunch, Decline> {
    let views = tensors.views();
    bind_six_inputs(
        launcher,
        [
            (&views.lhs, DualContractGradOperand::Lhs),
            (&views.rhs0, DualContractGradOperand::Rhs0),
            (&views.rhs1, DualContractGradOperand::Rhs1),
            (&views.out_grad, DualContractGradOperand::OutGrad),
            (&views.logsumexp, DualContractGradOperand::Logsumexp),
            (&views.row_dot, DualContractGradOperand::RowDot),
        ],
        problem,
        tensors.scale(),
        meta,
    )
}
