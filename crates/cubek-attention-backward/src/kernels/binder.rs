//! Crate-private behavior struct ([`AttentionBackwardBinder`]) preparing, estimating, binding,
//! and launching every attention-backward stage through `cubek-compose`.

use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, KeyGradientSums, QueryGradientSum,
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

        let q = bind_operand(&launcher, &views.lhs, DualContractGradOperand::Lhs, meta)?;
        let k = bind_operand(&launcher, &views.rhs0, DualContractGradOperand::Rhs0, meta)?;
        let v = bind_operand(&launcher, &views.rhs1, DualContractGradOperand::Rhs1, meta)?;
        let o = bind_operand(&launcher, &views.out, DualContractGradOperand::Out, meta)?;
        let d_o = bind_operand(
            &launcher,
            &views.out_grad,
            DualContractGradOperand::OutGrad,
            meta,
        )?;
        let lse = bind_operand(
            &launcher,
            &views.logsumexp,
            DualContractGradOperand::Logsumexp,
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

        let operands = KernelOperandsLaunch::six_inputs_with_scalars(
            [q.arg(), k.arg(), v.arg(), o.arg(), d_o.arg(), lse.arg()],
            problem.seq_q as u32,
            problem.seq_kv as u32,
            tensors.scale(),
        );
        prepared.execute_raw::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: meta.kernel_elements,
                output_width_count: prepared.width(),
            },
            None,
            (d_q, Write::Replace),
            Some(delta.arg()),
            None,
            None,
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
            let Some(sums) = key_sums else {
                return Breakable::broken(PREPARED_REQUIRES_KEY_SUMS);
            };
            let key_summed = bind_beside(
                &launcher,
                &sums.key,
                DualContractGradOperand::Rhs0Grad,
                problem.group,
                meta,
            )?;
            let value_summed = bind_beside(
                &launcher,
                &sums.value,
                DualContractGradOperand::Rhs1Grad,
                problem.group,
                meta,
            )?;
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

        let views = tensors.views();
        let d_k = bind_operand(
            &launcher,
            &views.rhs0_grad,
            DualContractGradOperand::Rhs0Grad,
            meta,
        )?;
        let d_v = bind_operand(
            &launcher,
            &views.rhs1_grad,
            DualContractGradOperand::Rhs1Grad,
            meta,
        )?;
        prepared.execute_raw::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: meta.kernel_elements,
                output_width_count: prepared.width(),
            },
            None,
            (d_k, Write::Replace),
            Some(d_v.arg()),
            None,
            None,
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

        if meta.atomic_kv {
            let Some(sums) = key_sums else {
                return Breakable::broken(PREPARED_REQUIRES_KEY_SUMS);
            };
            let key_summed = bind_beside(
                &launcher,
                &sums.key,
                DualContractGradOperand::Rhs0Grad,
                problem.group,
                meta,
            )?;
            let value_summed = bind_beside(
                &launcher,
                &sums.value,
                DualContractGradOperand::Rhs1Grad,
                problem.group,
                meta,
            )?;
            let raw_out = RawOutputsLaunch::two_atomics(
                value_summed.atomic::<f32>(),
                query_summed.atomic::<f32>(),
            );
            return prepared.execute_hypercube::<AtomicDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: meta.kernel_elements,
                    output_width_count: prepared.width(),
                },
                None,
                key_summed,
                HypercubeMergeArgs {
                    raw_outputs: Some(raw_out),
                    ..HypercubeMergeArgs::empty()
                },
                None,
            );
        }

        let views = tensors.views();
        let d_k = bind_operand(
            &launcher,
            &views.rhs0_grad,
            DualContractGradOperand::Rhs0Grad,
            meta,
        )?;
        let d_v = bind_operand(
            &launcher,
            &views.rhs1_grad,
            DualContractGradOperand::Rhs1Grad,
            meta,
        )?;
        let raw_out = RawOutputsLaunch::one_atomic(query_summed.atomic::<f32>());
        prepared.execute_hypercube::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: meta.kernel_elements,
                output_width_count: prepared.width(),
            },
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
        let Some([out_w, out_grad_w, delta_w]) = prepared.operand_widths() else {
            return Breakable::broken(PREPARED_REQUIRES_WIDTHS);
        };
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
        prepared.execute_raw::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::two_inputs(out.arg(), out_grad.arg()),
                elements: [sum, sum, sum, sum],
                output_width_count: prepared.width(),
            },
            None,
            (delta, Write::Replace),
            None,
            None,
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
        let Some([width, _, _]) = prepared.operand_widths() else {
            return Breakable::broken(PREPARED_REQUIRES_WIDTHS);
        };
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
        prepared.execute_raw::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::one_input(src.arg()),
                elements: [sum, sum, sum, problem.element],
                output_width_count: prepared.width(),
            },
            None,
            (dst, Write::Replace),
            None,
            None,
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
        let Some([w_key, w_val, _]) = prepared.operand_widths() else {
            return Breakable::broken(PREPARED_REQUIRES_WIDTHS);
        };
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
        prepared.execute_raw::<Buffered, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::two_inputs(key_src.arg(), val_src.arg()),
                elements: [sum, sum, sum, problem.element],
                output_width_count: prepared.width(),
            },
            None,
            (key_dst, Write::Replace),
            Some(val_dst.arg()),
            None,
            None,
        )
    }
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

fn bind_col_inputs(
    tensors: &AttentionBackwardTensors,
    launcher: &Launcher,
    problem: &AttentionBackwardProblem,
    meta: &DualContractGradBindMeta,
) -> Result<KernelOperandsLaunch, Decline> {
    let views = tensors.views();
    let q = bind_operand(launcher, &views.lhs, DualContractGradOperand::Lhs, meta)?;
    let k = bind_operand(launcher, &views.rhs0, DualContractGradOperand::Rhs0, meta)?;
    let v = bind_operand(launcher, &views.rhs1, DualContractGradOperand::Rhs1, meta)?;
    let d_o = bind_operand(
        launcher,
        &views.out_grad,
        DualContractGradOperand::OutGrad,
        meta,
    )?;
    let lse = bind_operand(
        launcher,
        &views.logsumexp,
        DualContractGradOperand::Logsumexp,
        meta,
    )?;
    let delta = bind_operand(
        launcher,
        &views.row_dot,
        DualContractGradOperand::RowDot,
        meta,
    )?;
    Ok(KernelOperandsLaunch::six_inputs_with_scalars(
        [q.arg(), k.arg(), v.arg(), d_o.arg(), lse.arg(), delta.arg()],
        problem.seq_q as u32,
        problem.seq_kv as u32,
        tensors.scale(),
    ))
}
