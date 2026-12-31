//! Internal behavior struct ([`AttentionSettingLauncher`]) preparing, estimating, and launching
//! forward attention and helper stages through `cubek-compose`.

use crate::kernels::schedule_mapper::AttentionScheduleMapper;
use crate::kernels::{
    AttentionBinder, AttentionBinding, AttentionCacheBinding, AttentionEstimate, AttentionKernel,
    AttentionMergeArgs, AttentionPageComposeProblem, AttentionPartialSlots, AttentionPrepared,
    AttentionQueryArg, AttentionQueryCastProblem, AttentionRoutineProblem,
    AttentionRoutineSettings, AttentionSlotsShape, AttentionSplitMergeProblem, AttentionTensors,
    AttentionWorkspaceBytes, PackedCacheBinding,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::server::Handle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, StoredTileOperand};
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{
    Composable, DualContractBindMeta, HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands,
    PreparedLaunch, RawOutputsLaunch, RawTensorLaunch, VoidDestination, WorkspacePolicy,
};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Breakable;
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;

const PREPARED_REQUIRES_DUAL_CONTRACT_META: &str =
    "a prepared attention launch carries dual-contraction binding metadata";
const PREPARED_REQUIRES_MERGE_META: &str =
    "a prepared split-merge launch carries online-softmax merge binding metadata";
const PREPARED_REQUIRES_SLOTS: &str =
    "a split hypercube attention launch requires carved partial slots";
const PREPARED_REQUIRES_ARRIVALS: &str =
    "a last-arrival hypercube attention launch requires carved arrival counters";
const COMPACT_REQUIRES_QUERY_ENDS: &str = "a compact packed-query launch requires query_ends";

/// Crate-private behavior struct preparing, estimating, and launching forward attention and its
/// auxiliary cast/index-compose/merge stages through `cubek-compose`.
pub struct AttentionSettingLauncher;

impl AttentionSettingLauncher {
    /// Prepares `settings` for `problem` on `hw`, including any required query conversion and
    /// follow-up split-keys merge.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the forward stage, query conversion, workspace check, or follow-up
    /// merge declines on `hw`.
    pub fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: AttentionRoutineSettings,
    ) -> Result<AttentionPrepared, Decline> {
        prepare_inner(hw, problem, settings, false)
    }

    /// As [`prepare`](Self::prepare), populating analytical [`KernelEstimate`]s on every stage.
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub fn prepare_estimated(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: AttentionRoutineSettings,
    ) -> Result<AttentionPrepared, Decline> {
        prepare_inner(hw, problem, settings, true)
    }

    /// Returns the analytical [`AttentionEstimate`] for `prepared` on `problem`, preparing with
    /// estimates if absent.
    pub fn estimate(
        prepared: &AttentionPrepared,
        problem: &AttentionRoutineProblem,
    ) -> AttentionEstimate {
        if let Some(attention) = prepared.prepared_launch().estimate().cloned() {
            return AttentionEstimate {
                query: prepared
                    .query_cast()
                    .and_then(|(_, launch)| launch.estimate().cloned()),
                attention,
                merge: prepared
                    .merge()
                    .and_then(|(_, launch)| launch.estimate().cloned()),
            };
        }
        Self::prepare_estimated(prepared.hardware(), problem, prepared.settings())
            .map(|estimated| Self::estimate(&estimated, problem))
            .unwrap_or_else(|_| AttentionEstimate {
                query: None,
                attention: KernelEstimate::from(prepared.prepared_launch().grid()),
                merge: None,
            })
    }

    /// Binds every stage of `prepared` onto `tensors` and dispatches them in order (optional
    /// query cast -> main attention -> optional split-keys merge).
    ///
    /// # Guarantees
    ///
    /// Every stage is validated and bound before the first kernel executes: any [`Decline::Broken`]
    /// during binding runs nothing on the device.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] when workspace carving, tile binding, or launch preconditions
    /// fail.
    pub fn launch_prepared(
        prepared: &AttentionPrepared,
        tensors: &AttentionTensors,
    ) -> Result<(), Decline> {
        let main = prepared.prepared_launch();
        let Some(meta) = main.dual_contract_meta() else {
            return Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META);
        };
        let binder = AttentionBinder::new(tensors);
        let client = tensors.client();
        let problem = tensors.problem();

        let (query_arg, bound_cast) = bind_query_cast(&binder, prepared.query_cast())?;
        let slots = carve_slots_if_needed(&binder, meta)?;
        let arrivals = carve_arrivals_if_needed(&binder, problem, meta)?;
        let bound_merge = bind_merge_if_needed(&binder, prepared.merge(), slots.as_ref())?;
        let binding = binder.bind_prepared(main, meta, &query_arg)?;

        if let Some(cast) = bound_cast {
            launch_raw_stage(client, cast)?;
        }
        launch_main(
            client,
            main,
            meta,
            prepared.settings().kernel(),
            problem,
            &binder,
            binding,
            slots.as_ref(),
            arrivals,
        )?;
        if let Some(merge) = bound_merge {
            launch_raw_stage(client, merge)?;
        }
        Ok(())
    }

    /// Prepares the unit-scope page-index composition helper for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents are empty, overflow `u32`, or the grid declines on `hw`.
    pub fn prepare_page_compose(
        hw: &Hardware,
        problem: &AttentionPageComposeProblem,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(
            hw,
            problem,
            &AttentionScheduleMapper::map_page_compose_settings(),
        )
    }

    /// Launches a prepared page-index composition kernel writing `block_pages`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if the device refuses the prepared grid.
    #[allow(
        clippy::too_many_arguments,
        reason = "page-index composition requires client, prepared launch, problem, three table buffers, and two u32 bounds"
    )]
    pub fn launch_page_compose(
        client: &Client,
        prepared: &PreparedLaunch,
        problem: &AttentionPageComposeProblem,
        blocks: &PlainTensor,
        pages: &PlainTensor,
        block_pages: &PlainTensor,
        page_step_block_count: usize,
        last_page: usize,
    ) -> Result<(), Decline> {
        let launcher = prepared.launcher(client)?;
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let operands = KernelOperandsLaunch::index_compose(
            RawTensorLaunch::u32(blocks.binding().clone().into_tensor_arg()),
            RawTensorLaunch::u32(pages.binding().clone().into_tensor_arg()),
            problem.listed_count as u32,
            problem.blocks_per_page_count as u32,
            page_step_block_count as u32,
            last_page as u32,
        );
        let raw_out = RawOutputsLaunch::one_raw(RawTensorLaunch::u32(
            block_pages.binding().clone().into_tensor_arg(),
        ));
        prepared.execute_raw::<VoidDestination, StoredTileOperand>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands,
                elements: [u32_elem; 4],
                output_width_count: 1,
            },
            None,
            (),
            None,
            Some(raw_out),
            None,
        )
    }

    /// Prepares the unit-scope strided query-cast helper for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the element count is empty, overflows `u32`, or the grid declines
    /// on `hw`.
    #[cfg(test)]
    pub fn prepare_query_cast(
        hw: &Hardware,
        problem: &AttentionQueryCastProblem,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(
            hw,
            problem,
            &AttentionScheduleMapper::map_query_cast_settings(),
        )
    }

    /// Launches a prepared query-cast kernel converting `query` into `converted`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if the device refuses the prepared grid.
    #[cfg(test)]
    pub fn launch_query_cast(
        client: &Client,
        prepared: &PreparedLaunch,
        problem: &AttentionQueryCastProblem,
        query: &PlainTensor,
        converted: &PlainTensor,
    ) -> Result<(), Decline> {
        let bound = prepare_bound_query_cast(client, prepared, problem, query, converted)?;
        launch_raw_stage(client, bound)
    }

    /// Prepares the plane-scope split-keys online-softmax merge helper for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents are empty or `hw` lacks committed planes.
    #[cfg(test)]
    pub fn prepare_split_merge(
        hw: &Hardware,
        problem: &AttentionSplitMergeProblem,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(
            hw,
            problem,
            &AttentionScheduleMapper::map_split_merge_settings(problem.slot_width_scalars),
        )
    }

    /// Counts distinct elements stored in `tensor`, collapsing stride-0 broadcast dimensions to
    /// length `1`.
    pub fn distinct_element_count(tensor: &PlainTensor) -> usize {
        let binding = tensor.binding();
        Self::distinct_shape(&binding.shape, &binding.strides)
            .iter()
            .product()
    }

    /// Returns the shape of what a view at `shape` and `strides` holds once, collapsing any
    /// stride-0 dimension to `extent.min(1)`.
    pub fn distinct_shape(shape: &[usize], strides: &[usize]) -> Vec<usize> {
        shape
            .iter()
            .zip(strides)
            .map(|(&extent, &stride)| match stride {
                0 => extent.min(1),
                _ => extent,
            })
            .collect()
    }

    /// Carves a contiguous workspace view for the converted `query`, preserving any stride-0
    /// broadcast dimensions of `query`.
    pub fn converted_view(
        handle: &Handle,
        query: &PlainTensor,
        problem: &AttentionQueryCastProblem,
    ) -> PlainTensor {
        let (shape, strides) = (&query.binding().shape, &query.binding().strides);
        let distinct = Self::distinct_shape(shape, strides);
        let bytes = problem.workspace_bytes().query_bytes;
        let region = handle.clone().offset_end(handle.size_in_used() - bytes);
        let contiguous = row_major_contiguous_strides(&distinct);
        let repeated = strides
            .iter()
            .zip(contiguous.iter())
            .map(|(&stride, &distinct_stride)| match stride {
                0 => 0,
                _ => distinct_stride,
            })
            .collect::<Vec<_>>();
        let binding = TensorBinding {
            handle: region.binding(),
            strides: repeated.into(),
            shape: shape.clone(),
            tiling: Tiling::UNTILED,
        };
        PlainTensor::new(binding, problem.dst_elem)
    }
}

fn prepare_stage<P: Composable>(
    hw: &Hardware,
    problem: &P,
    settings: &cubek_compose::settings::ScopeSettings,
    workspace: WorkspacePolicy,
    include_estimate: bool,
) -> Result<PreparedLaunch, Decline> {
    match include_estimate {
        true => {
            PreparedLaunch::prepare_composable_estimated(hw, problem, settings, workspace, None)
        }
        false => {
            PreparedLaunch::prepare_composable_with_workspace(hw, problem, settings, workspace)
        }
    }
}

fn prepare_inner(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
    settings: AttentionRoutineSettings,
    include_estimate: bool,
) -> Result<AttentionPrepared, Decline> {
    let scope_settings = AttentionScheduleMapper::map_settings(settings);
    let workspace = AttentionScheduleMapper::map_workspace_policy(problem.workspace);
    let main = prepare_stage(hw, problem, &scope_settings, workspace, include_estimate)?;
    let Some(meta) = main.dual_contract_meta() else {
        return Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META);
    };

    let merge = match meta.needs_second_launch_merge {
        true => {
            let merge_problem = AttentionSplitMergeProblem::of_partials(
                problem,
                meta.split_count,
                meta.slot_width_scalars,
            );
            let merge_settings =
                AttentionScheduleMapper::map_split_merge_settings(meta.slot_width_scalars);
            let merge_launch = prepare_stage(
                hw,
                &merge_problem,
                &merge_settings,
                WorkspacePolicy::Absent,
                include_estimate,
            )?;
            Some((merge_problem, merge_launch))
        }
        false => None,
    };

    let query_cast = match meta.converted_lhs_elem {
        Some(dst_elem) => {
            let cast_problem = AttentionQueryCastProblem::for_query(problem, dst_elem);
            let cast_bytes = cast_problem.workspace_bytes();
            cast_bytes.held_by(problem.workspace)?;
            cast_bytes.fits_allocation_limit(hw.properties.memory.max_page_size)?;
            let cast_settings = AttentionScheduleMapper::map_query_cast_settings();
            let cast_launch = prepare_stage(
                hw,
                &cast_problem,
                &cast_settings,
                WorkspacePolicy::Absent,
                include_estimate,
            )?;
            Some((cast_problem, cast_launch))
        }
        None => None,
    };

    let required = AttentionWorkspaceBytes {
        partials_bytes: meta.partial_starts_bytes[3],
        arrivals_bytes: meta.arrivals_bytes,
        query_bytes: query_cast.as_ref().map_or(0, |(cast_problem, _)| {
            cast_problem.workspace_bytes().query_bytes
        }),
    };
    Ok(AttentionPrepared::new(
        hw.clone(),
        settings,
        main,
        query_cast,
        merge,
        required,
    ))
}

struct BoundRawStage {
    pub launch: PreparedLaunch,
    pub launch_operands: LaunchOperands,
    pub raw_out: RawOutputsLaunch,
}

fn launch_raw_stage(client: &Client, stage: BoundRawStage) -> Result<(), Decline> {
    stage
        .launch
        .execute_raw::<VoidDestination, StoredTileOperand>(
            client,
            stage.launch_operands,
            None,
            (),
            None,
            Some(stage.raw_out),
            None,
        )
}

fn prepare_bound_query_cast(
    client: &Client,
    prepared: &PreparedLaunch,
    problem: &AttentionQueryCastProblem,
    query: &PlainTensor,
    converted: &PlainTensor,
) -> Result<BoundRawStage, Decline> {
    let launcher = prepared.launcher(client)?;
    let strides = &query.binding().strides;
    let distinct = AttentionSettingLauncher::distinct_shape(&query.binding().shape, strides);
    let read = query.viewed(Metadata::new(distinct.clone(), strides.clone()));
    let written = converted.viewed(Metadata::new(distinct, converted.binding().strides.clone()));
    let (src_elem, dst_elem) = (query.elem(), converted.elem());
    let operands = KernelOperandsLaunch::raw_inputs(
        RawTensorLaunch::scalar(read.binding().clone().into_tensor_arg(), src_elem),
        None,
        &[problem.element_count as u32],
    );
    let raw_out = RawOutputsLaunch::one_raw(RawTensorLaunch::scalar(
        written.binding().clone().into_tensor_arg(),
        dst_elem,
    ));
    Ok(BoundRawStage {
        launch: prepared.clone(),
        launch_operands: LaunchOperands {
            partitioning: launcher.partitioning_arg(),
            operands,
            elements: [src_elem, src_elem, dst_elem, dst_elem],
            output_width_count: 1,
        },
        raw_out,
    })
}

fn bind_query_cast(
    binder: &AttentionBinder,
    query_cast: Option<&(AttentionQueryCastProblem, PreparedLaunch)>,
) -> Result<(AttentionQueryArg, Option<BoundRawStage>), Decline> {
    let Some((problem, launch)) = query_cast else {
        return Ok((AttentionQueryArg::AsStored, None));
    };
    let converted = binder.carve_converted_query(problem)?;
    let bound = prepare_bound_query_cast(
        binder.tensors().client(),
        launch,
        problem,
        binder.query(),
        &converted,
    )?;
    Ok((AttentionQueryArg::Converted(converted), Some(bound)))
}

fn carve_slots_if_needed(
    binder: &AttentionBinder,
    meta: &DualContractBindMeta,
) -> Result<Option<AttentionPartialSlots>, Decline> {
    if meta.partial_starts_bytes[3] == 0 {
        return Ok(None);
    }
    let shape = AttentionSlotsShape {
        split_count: meta.split_count,
        box_query_count: meta.box_row_count,
    };
    let required = AttentionWorkspaceBytes {
        partials_bytes: meta.partial_starts_bytes[3],
        ..AttentionWorkspaceBytes::ZERO
    };
    binder.carve_partial_slots(required, shape).map(Some)
}

fn carve_arrivals_if_needed(
    binder: &AttentionBinder,
    problem: &AttentionRoutineProblem,
    meta: &DualContractBindMeta,
) -> Result<Option<PlainTensor>, Decline> {
    if !meta.needs_arrivals {
        return Ok(None);
    }
    let shape = AttentionSlotsShape {
        split_count: meta.split_count,
        box_query_count: meta.box_row_count,
    };
    let required = AttentionWorkspaceBytes {
        arrivals_bytes: meta.arrivals_bytes,
        ..AttentionWorkspaceBytes::ZERO
    };
    binder
        .carve_arrivals(required, shape.arrival_count(problem))
        .map(Some)
}

fn partial_slots_raw(
    slots: [cubecl::prelude::TensorArg; 3],
    sum_elem: ElemType,
    slot_width_scalars: usize,
    out: Option<RawTensorLaunch>,
    logsumexp: Option<RawTensorLaunch>,
) -> RawOutputsLaunch {
    let [slot_out, slot_max, slot_sum] = slots;
    RawOutputsLaunch::partial_slots(
        RawTensorLaunch::vectorized(slot_out, sum_elem, slot_width_scalars),
        RawTensorLaunch::scalar(slot_max, sum_elem),
        RawTensorLaunch::scalar(slot_sum, sum_elem),
        out,
        logsumexp,
    )
}

fn bind_merge_if_needed(
    binder: &AttentionBinder,
    merge: Option<&(AttentionSplitMergeProblem, PreparedLaunch)>,
    slots: Option<&AttentionPartialSlots>,
) -> Result<Option<BoundRawStage>, Decline> {
    let Some((problem, launch)) = merge else {
        return Ok(None);
    };
    let Some(meta) = launch.online_softmax_merge_meta().copied() else {
        return Breakable::broken(PREPARED_REQUIRES_MERGE_META);
    };
    let Some(slots) = slots else {
        return Breakable::broken(PREPARED_REQUIRES_SLOTS);
    };
    let launcher = launch.launcher(binder.tensors().client())?;
    let AttentionMergeArgs {
        out,
        logsumexp,
        slots,
    } = binder.merge_args(slots);
    let raw_out = partial_slots_raw(
        slots,
        problem.sum_elem,
        meta.slot_width_scalars,
        Some(RawTensorLaunch::vectorized(
            out,
            problem.out_elem,
            meta.out_width_scalars,
        )),
        logsumexp.map(|t| RawTensorLaunch::scalar(t, problem.sum_elem)),
    );
    Ok(Some(BoundRawStage {
        launch: launch.clone(),
        launch_operands: LaunchOperands {
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::empty(),
            elements: meta.kernel_elements,
            output_width_count: meta.slot_width_scalars,
        },
        raw_out,
    }))
}

#[allow(
    clippy::too_many_arguments,
    reason = "dispatches bound forward attention operands across unit, cube, and hypercube scopes"
)]
fn launch_main(
    client: &Client,
    main: &PreparedLaunch,
    meta: &DualContractBindMeta,
    kernel: AttentionKernel,
    problem: &AttentionRoutineProblem,
    binder: &AttentionBinder,
    binding: AttentionBinding,
    slots: Option<&AttentionPartialSlots>,
    arrivals: Option<PlainTensor>,
) -> Result<(), Decline> {
    match main.blueprint().scope() {
        Scope::Unit => launch_buffered_main(client, main, meta, problem, binding, false),
        Scope::Cube => launch_buffered_main(client, main, meta, problem, binding, true),
        Scope::Hypercube => launch_hypercube_main(
            client, main, meta, kernel, problem, binder, binding, slots, arrivals,
        ),
        _ => Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META),
    }
}

fn launch_buffered_main(
    client: &Client,
    main: &PreparedLaunch,
    meta: &DualContractBindMeta,
    problem: &AttentionRoutineProblem,
    binding: AttentionBinding,
    is_cube: bool,
) -> Result<(), Decline> {
    if is_cube && meta.compact_packed_queries && binding.query_ends.is_none() {
        return Breakable::broken(COMPACT_REQUIRES_QUERY_ENDS);
    }
    let (key, value) = binding.cache.into_tiles()?;
    let max_q_blocks = cubek_compose::PackedQueryGrid::max_q_blocks(
        problem.query_count,
        binding.query_count as usize,
        meta.box_row_count,
    );
    let query_ends = optional_raw_u32(is_cube, binding.query_ends);
    let cube_scalars = [binding.query_count, max_q_blocks, problem.key_count as u32];
    let unit_scalars = [binding.query_count, problem.key_count as u32];
    let scalars: &[u32] = match is_cube {
        true => &cube_scalars,
        false => &unit_scalars,
    };
    let operands = KernelOperandsLaunch::dual_contract(
        binding.query,
        key,
        value,
        None,
        binding.mask,
        binding.distance_bias,
        RawTensorLaunch::u32(binding.lengths),
        query_ends,
        binding.lookahead.map(RawTensorLaunch::u32),
        scalars,
        binding.scale,
    );
    main.execute_raw::<Buffered, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: binding.launcher.partitioning_arg(),
            operands,
            elements: meta.kernel_elements,
            output_width_count: match is_cube {
                true => main.width(),
                false => 1,
            },
        },
        None,
        (binding.out, Write::Replace),
        binding.logsumexp,
        None,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "dispatches hypercube forward attention across shuffle and fragment modes"
)]
fn launch_hypercube_main(
    client: &Client,
    main: &PreparedLaunch,
    meta: &DualContractBindMeta,
    kernel: AttentionKernel,
    problem: &AttentionRoutineProblem,
    binder: &AttentionBinder,
    binding: AttentionBinding,
    slots: Option<&AttentionPartialSlots>,
    arrivals: Option<PlainTensor>,
) -> Result<(), Decline> {
    let Some(slots) = slots else {
        return Breakable::broken(PREPARED_REQUIRES_SLOTS);
    };
    let arrivals_arg = arrivals.map(|t| t.binding().clone().into_tensor_arg().into_buffer_arg());
    let arrivals = match (meta.needs_arrivals, arrivals_arg) {
        (true, None) => return Breakable::broken(PREPARED_REQUIRES_ARRIVALS),
        (true, Some(arg)) => Some(arg),
        (false, _) => None,
    };
    let sum_elem = AttentionRoutineProblem::SUM;
    let scalars = [binding.query_count, problem.key_count as u32];

    match kernel {
        AttentionKernel::HypercubeLastArrivalShuffle | AttentionKernel::HypercubeShufflePartial => {
            let last_arrival = meta.needs_arrivals;
            let (key, value, fixup, packed) = unpack_cache(binding.cache);
            let raw_out = match last_arrival {
                true => {
                    let AttentionMergeArgs {
                        out,
                        logsumexp,
                        slots,
                    } = binder.merge_args(slots);
                    let lse_raw = (!packed)
                        .then_some(logsumexp)
                        .flatten()
                        .map(|t| RawTensorLaunch::scalar(t, sum_elem));
                    partial_slots_raw(
                        slots,
                        sum_elem,
                        meta.slot_width_scalars,
                        Some(RawTensorLaunch::scalar(out, problem.elements.out)),
                        lse_raw,
                    )
                }
                false => partial_slots_raw(
                    slots.to_args(),
                    sum_elem,
                    meta.slot_width_scalars,
                    None,
                    None,
                ),
            };
            let query_ends = optional_raw_u32(last_arrival, binding.query_ends);
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                fixup,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                query_ends,
                binding.lookahead.map(RawTensorLaunch::u32),
                &scalars,
                binding.scale,
            );
            main.execute_hypercube::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: binding.launcher.partitioning_arg(),
                    operands,
                    elements: meta.kernel_elements,
                    output_width_count: main.width(),
                },
                None,
                (),
                HypercubeMergeArgs {
                    arrivals,
                    raw_outputs: Some(raw_out),
                    ..HypercubeMergeArgs::empty()
                },
                None,
            )
        }
        AttentionKernel::HypercubeFragmentPartial
        | AttentionKernel::HypercubeLastArrivalFragment
        | AttentionKernel::HypercubeStreamFragment => {
            let (key, value) = binding.cache.into_tiles()?;
            let raw_out = partial_slots_raw(
                slots.to_args(),
                sum_elem,
                meta.slot_width_scalars,
                None,
                None,
            );
            let query_ends = optional_raw_u32(
                kernel == AttentionKernel::HypercubeLastArrivalFragment,
                binding.query_ends,
            );
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                None,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                query_ends,
                binding.lookahead.map(RawTensorLaunch::u32),
                &scalars,
                binding.scale,
            );
            main.execute_hypercube::<Buffered, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: binding.launcher.partitioning_arg(),
                    operands,
                    elements: meta.kernel_elements,
                    output_width_count: 1,
                },
                None,
                (binding.out, Write::Replace),
                HypercubeMergeArgs {
                    aux_out0: meta.needs_arrivals.then_some(binding.logsumexp).flatten(),
                    arrivals,
                    raw_outputs: Some(raw_out),
                    ..HypercubeMergeArgs::empty()
                },
                None,
            )
        }
        _ => Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META),
    }
}

fn optional_raw_u32(
    enabled: bool,
    tensor: Option<cubecl::prelude::TensorArg>,
) -> Option<RawTensorLaunch> {
    enabled
        .then_some(tensor)
        .flatten()
        .map(RawTensorLaunch::u32)
}

fn unpack_cache(
    cache: AttentionCacheBinding,
) -> (
    cubecl::tile::TileTensorLaunch,
    cubecl::tile::TileTensorLaunch,
    Option<cubecl::tile::TileTensorLaunch>,
    bool,
) {
    match cache {
        AttentionCacheBinding::Tiles { key, value } => (key, value, None, false),
        AttentionCacheBinding::Packed(PackedCacheBinding { key, value, fixup }) => {
            (key, value, fixup, true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{featureless, offering, problems};
    use crate::kernels::{ATTENTION_EXTENT_EMPTY, AttentionExecutor};
    use cubecl::ir::FloatKind;
    use cubecl::prelude::*;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::layout::ElemAlignment;
    use cubecl::zspace::{Shape, Strides, shape};
    use cubecl::{self as cubecl, cube};
    use cubek_compose::PackedTileRoute;
    use cubek_std::devices;
    use cubek_test_utils::{HostData, HostDataType, TestInput};

    #[test]
    fn unit_floor_prepares_everywhere() {
        for hw in [
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::cpu_12(),
            offering(devices::m2_pro(), 8),
            featureless(devices::h100()),
        ] {
            for (position, settings) in AttentionExecutor::settings(&hw, AttentionKernel::Unit)
                .iter()
                .enumerate()
            {
                for problem in problems() {
                    let prepared = AttentionSettingLauncher::prepare(&hw, &problem, *settings);
                    let outgrown = matches!(prepared, Err(Decline::CubePastDevice { .. }));
                    assert!(
                        prepared.is_ok() || (position > 0 && outgrown),
                        "{settings} on {hw:?}: {prepared:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_queries_convert_once_and_unrepeated_views_keep_shape() {
        let (sequences, queries, heads, kv_heads, head) = (64, 64 * 512, 32, 8, 128);
        let group = heads / kv_heads;
        let shape = [sequences, kv_heads, group, queries, head];
        let strides = [0, group * head, head, heads * head, 1];
        assert_eq!(shape.iter().product::<usize>(), 1 << 33);
        let distinct = AttentionSettingLauncher::distinct_shape(&shape, &strides);
        assert_eq!(distinct, [1, kv_heads, group, queries, head]);
        let elements: usize = distinct.iter().product();
        assert_eq!(elements, queries * heads * head);
        assert!(u32::try_from(elements).is_ok());

        assert_eq!(
            AttentionSettingLauncher::distinct_shape(&[2, 3, 4], &[12, 4, 1]),
            [2, 3, 4]
        );
        assert_eq!(
            AttentionSettingLauncher::distinct_shape(&[0, 3], &[0, 1]),
            [0, 3]
        );
    }

    #[test]
    fn helper_stages_prepare_on_featureless_and_small_cube_devices() {
        let featureless = devices::lacking_every_feature(devices::m2_pro());
        let cpu = devices::cpu_12();
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);

        let cast = AttentionQueryCastProblem {
            element_count: 3 * 5 * 7,
            src_elem: f32,
            dst_elem: f16,
        };
        assert!(AttentionSettingLauncher::prepare_query_cast(&featureless, &cast).is_ok());
        let cpu_cast = AttentionSettingLauncher::prepare_query_cast(&cpu, &cast)
            .expect("query cast caps cube to device");
        assert_eq!(cpu_cast.grid().launch.cube_dim.num_elems(), 12);

        let compose = AttentionPageComposeProblem {
            sequences_count: 3,
            listed_count: 5,
            blocks_per_page_count: 4,
        };
        assert!(AttentionSettingLauncher::prepare_page_compose(&featureless, &compose).is_ok());
        let cpu_compose = AttentionSettingLauncher::prepare_page_compose(&cpu, &compose)
            .expect("page compose caps cube to device");
        assert_eq!(cpu_compose.grid().launch.cube_dim.num_elems(), 12);

        let empty = AttentionPageComposeProblem {
            listed_count: 0,
            ..compose
        };
        assert!(
            AttentionSettingLauncher::prepare_page_compose(&devices::m2_pro(), &empty).is_err()
        );
    }

    #[test]
    fn split_merge_prepares_and_resolves_vector_widths() {
        let hw = devices::h100();
        let base = AttentionSplitMergeProblem {
            batch_count: 2,
            kv_head_count: 3,
            group_count: 2,
            query_count: 5,
            split_count: 8,
            value_dim_count: 96,
            sum_elem: ElemType::Float(FloatKind::F32),
            out_elem: ElemType::Float(FloatKind::F16),
            slot_width_scalars: 4,
            out_alignment: ElemAlignment::ONE,
            out_start_bytes: 0,
        };
        let launch = AttentionSettingLauncher::prepare_split_merge(&hw, &base)
            .expect("split merge prepares on h100");
        assert!(matches!(
            launch.grid().launch.cube_count,
            CubeCount::Static(5, 2, 6)
        ));
        assert_eq!(launch.grid().launch.cube_dim, CubeDim::new_1d(32));
        let meta = launch.online_softmax_merge_meta().expect("merge meta");
        assert_eq!((meta.slot_width_scalars, meta.out_width_scalars), (4, 1));

        let aligned = AttentionSplitMergeProblem {
            out_alignment: ElemAlignment::dense_rows(96),
            ..base
        };
        let aligned_launch = AttentionSettingLauncher::prepare_split_merge(&hw, &aligned)
            .expect("aligned dense output prepares");
        let meta = aligned_launch
            .online_softmax_merge_meta()
            .expect("merge meta");
        assert_eq!((meta.slot_width_scalars, meta.out_width_scalars), (4, 4));

        let half_start = AttentionSplitMergeProblem {
            out_start_bytes: 4,
            ..aligned
        };
        let half_launch = AttentionSettingLauncher::prepare_split_merge(&hw, &half_start)
            .expect("4-byte start prepares");
        let meta = half_launch.online_softmax_merge_meta().expect("merge meta");
        assert_eq!((meta.slot_width_scalars, meta.out_width_scalars), (4, 2));

        let featureless = devices::lacking_every_feature(devices::h100());
        assert_eq!(
            AttentionSettingLauncher::prepare_split_merge(&featureless, &base).err(),
            Some(Decline::PlanesUnavailable)
        );
        let empty = AttentionSplitMergeProblem {
            split_count: 0,
            ..base
        };
        assert_eq!(
            AttentionSettingLauncher::prepare_split_merge(&hw, &empty).err(),
            Some(ATTENTION_EXTENT_EMPTY)
        );
    }

    #[test]
    fn block_pages_match_the_host_table() {
        const SEQUENCES: usize = 3;
        const LISTED: usize = 5;
        const BLOCKS_PER_PAGE: u32 = 3;
        const PAGE_BLOCKS: u32 = 4;
        const LAST_PAGE: u32 = 3;
        const BLOCKS: [[u32; LISTED]; SEQUENCES] =
            [[0, 1, 2, 3, 5], [4, 0, 7, 2, 1], [6, 5, 4, 3, 2]];
        const PAGES: [[u32; 2]; SEQUENCES] = [[2, 0], [1, 9], [3, 2]];

        let mut expected = Vec::new();
        for (blocks, pages) in BLOCKS.iter().zip(PAGES.iter()) {
            for &block in blocks {
                let column = ((block / BLOCKS_PER_PAGE) as usize).min(pages.len() - 1);
                let page = pages[column].min(LAST_PAGE);
                expected.push(page * PAGE_BLOCKS + block % BLOCKS_PER_PAGE);
            }
        }

        let client: Client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let problem = AttentionPageComposeProblem {
            sequences_count: SEQUENCES,
            listed_count: LISTED,
            blocks_per_page_count: BLOCKS_PER_PAGE as usize,
        };
        let prepared = AttentionSettingLauncher::prepare_page_compose(&hw, &problem)
            .expect("page compose prepares on any device");
        let (handle, table) = PlainTensor::empty_contiguous(
            &client,
            [SEQUENCES, LISTED].into(),
            u32::elem_type_native(),
        );
        let blocks = PlainTensor::from_u32s(&client, &[SEQUENCES, LISTED], BLOCKS.as_flattened());
        let pages = PlainTensor::from_u32s(&client, &[SEQUENCES, 2], PAGES.as_flattened());
        AttentionSettingLauncher::launch_page_compose(
            &client,
            &prepared,
            &problem,
            &blocks,
            &pages,
            &table,
            PAGE_BLOCKS as usize,
            LAST_PAGE as usize,
        )
        .expect("page compose launches");

        let bytes = client.read_one(handle.handle).expect("read table");
        assert_eq!(u32::from_bytes(&bytes), expected.as_slice());
    }

    #[test]
    fn a_converted_query_is_its_host_cast() {
        const SEQUENCES: usize = 3;
        const QUERIES: usize = 5;
        const HEADS: usize = 4;
        const HEAD: usize = 7;

        let client: Client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let data: Vec<f32> = (0..QUERIES * HEADS * HEAD)
            .map(|i| (i % 61) as f32 - 30.)
            .collect();
        let packed = PlainTensor::from_handle(
            TestInput::builder(client.clone(), Shape::from(vec![QUERIES, HEADS, HEAD]))
                .dtype(half::f16::elem_type_native())
                .custom(data.clone())
                .generate_without_host_data(),
        );
        let query = packed.viewed(Metadata::new(
            [SEQUENCES, HEADS, QUERIES, HEAD],
            [0, HEAD, HEADS * HEAD, 1],
        ));
        let problem = AttentionQueryCastProblem {
            element_count: AttentionSettingLauncher::distinct_element_count(&query),
            src_elem: query.elem(),
            dst_elem: f32::elem_type_native(),
        };
        let bytes = problem.workspace_bytes().query_bytes;
        let converted = AttentionSettingLauncher::converted_view(
            &client.empty(bytes as usize),
            &query,
            &problem,
        );
        let prepared = AttentionSettingLauncher::prepare_query_cast(&hw, &problem)
            .expect("query cast prepares on any device");
        AttentionSettingLauncher::launch_query_cast(
            &client, &prepared, &problem, &query, &converted,
        )
        .expect("query cast launches");

        assert_eq!(converted.binding().handle.size_in_used(), bytes);
        assert_eq!(converted.binding().strides[0], 0);
        let read: TensorHandle = cubecl::std::tensor::into_contiguous(
            &client,
            converted.binding().clone(),
            converted.elem(),
        );
        let host = HostData::from_tensor_handle(&client, read, HostDataType::F32);
        for sequence in 0..SEQUENCES {
            for h in 0..HEADS {
                for q in 0..QUERIES {
                    for c in 0..HEAD {
                        assert_eq!(
                            host.get_f32(&[sequence, h, q, c]),
                            data[(q * HEADS + h) * HEAD + c],
                            "sequence {sequence} head {h} query {q} [{c}]"
                        );
                    }
                }
            }
        }
    }

    #[cube(launch)]
    fn route_packed_tile_harness(
        ends: &Tensor<u32>,
        out_seq: &mut Tensor<u32>,
        out_q_block: &mut Tensor<u32>,
        out_valid: &mut Tensor<u32>,
        queries: u32,
        max_q_blocks: u32,
        #[comptime] q_block_size: usize,
        #[comptime] last_first: bool,
    ) {
        let route = PackedTileRoute::route(ends, queries, max_q_blocks, q_block_size, last_first);
        let idx = CUBE_POS_X as usize;
        out_seq[idx] = route.sequence as u32;
        out_q_block[idx] = route.q_block as u32;
        out_valid[idx] = u32::cast_from(route.valid);
    }

    struct RouteCase<'a> {
        strided_data: &'a [u32],
        num_sequences: usize,
        stride: usize,
        queries: u32,
        max_q_blocks: u32,
        q_block_size: usize,
        tiles: usize,
        last_first: bool,
    }

    fn run_route_harness(case: RouteCase<'_>) -> Vec<(u32, u32, u32)> {
        let client = cubecl::test_device().client();
        let u32_dtype = ElemType::UInt(UIntKind::U32);
        let ends_buf = client.create_from_slice(u32::as_bytes(case.strided_data));
        let out_seq = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        let out_q_block = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        let out_valid = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        // SAFETY: caller provides `strided_data` covering `num_sequences` entries at `stride`.
        let ends_arg = unsafe {
            TensorArg::from_raw_parts(
                ends_buf,
                Strides::from([case.stride]),
                Shape::from([case.num_sequences]),
            )
        };
        route_packed_tile_harness::launch(
            &client,
            CubeCount::Static(case.tiles as u32, 1, 1),
            CubeDim::new_single(),
            ends_arg,
            out_seq.clone().binding().into_tensor_arg(),
            out_q_block.clone().binding().into_tensor_arg(),
            out_valid.clone().binding().into_tensor_arg(),
            case.queries,
            case.max_q_blocks,
            case.q_block_size,
            case.last_first,
        );
        let got_seq = u32::from_bytes(&client.read_one(out_seq.handle).expect("read seq")).to_vec();
        let got_qb =
            u32::from_bytes(&client.read_one(out_q_block.handle).expect("read q_block")).to_vec();
        let got_valid =
            u32::from_bytes(&client.read_one(out_valid.handle).expect("read valid")).to_vec();
        (0..case.tiles)
            .map(|i| (got_seq[i], got_qb[i], got_valid[i]))
            .collect()
    }

    #[test]
    fn route_maps_strided_ends_in_order_and_last_first() {
        let strided: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
        let in_order = run_route_harness(RouteCase {
            strided_data: &strided,
            num_sequences: 6,
            stride: 2,
            queries: 13,
            max_q_blocks: 2,
            q_block_size: 4,
            tiles: 7,
            last_first: false,
        });
        assert_eq!(
            in_order,
            vec![
                (1, 0, 1),
                (1, 1, 1),
                (3, 0, 1),
                (4, 0, 1),
                (4, 1, 1),
                (0, 0, 0),
                (0, 0, 0),
            ]
        );
        let last_first = run_route_harness(RouteCase {
            strided_data: &strided,
            num_sequences: 6,
            stride: 2,
            queries: 13,
            max_q_blocks: 2,
            q_block_size: 4,
            tiles: 7,
            last_first: true,
        });
        assert_eq!(
            last_first,
            vec![
                (1, 1, 1),
                (1, 0, 1),
                (3, 0, 1),
                (4, 1, 1),
                (4, 0, 1),
                (0, 0, 0),
                (0, 0, 0),
            ]
        );
    }

    #[test]
    fn route_handles_zero_queries_and_u32_max() {
        let ends = [0u32, 4, 8];
        let zero = run_route_harness(RouteCase {
            strided_data: &ends,
            num_sequences: 3,
            stride: 1,
            queries: 0,
            max_q_blocks: 1,
            q_block_size: 4,
            tiles: 2,
            last_first: false,
        });
        assert_eq!(zero, vec![(0, 0, 0), (0, 0, 0)]);

        let max_ends = [u32::MAX];
        let near_max = run_route_harness(RouteCase {
            strided_data: &max_ends,
            num_sequences: 1,
            stride: 1,
            queries: u32::MAX,
            max_q_blocks: 2,
            q_block_size: 32,
            tiles: 3,
            last_first: false,
        });
        assert_eq!(near_max, vec![(0, 0, 1), (0, 1, 1), (0, 0, 0)]);
    }

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const TF32: ElemType = ElemType::Float(FloatKind::TF32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn offering_nvidia(hw: Hardware) -> Hardware {
        use cubecl::features::MmaConfig;
        let shape = |element, (m, n, k)| MmaConfig {
            a_type: element,
            b_type: element,
            cd_type: F32,
            m,
            n,
            k,
        };
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
            [
                shape(F16, (16, 16, 16)),
                shape(F16, (32, 8, 16)),
                shape(F16, (8, 32, 16)),
                shape(TF32, (16, 16, 8)),
            ],
        )
    }

    fn decode_last_arrival_setting(
        planes_along_values: usize,
        pipelining: cubecl::tile::stage::Pipelining,
        cubes_along_keys: usize,
    ) -> crate::kernels::HypercubeLastArrivalFragmentAttentionRoutineSettings {
        use core::num::NonZeroUsize;
        use cubek_compose::settings::{
            CubeStagedDualContractMicrokernelSettings,
            HypercubeStagedDualContractMicrokernelSettings,
        };
        use cubek_microkernel::dual_contract::plane::{
            LhsHolder, PlaneFragmentDualContractMicrokernelSettings,
        };
        use cubek_std::microkernel::StageLayout;

        crate::kernels::HypercubeLastArrivalFragmentAttentionRoutineSettings {
            microkernel: HypercubeStagedDualContractMicrokernelSettings {
                cube: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings {
                        query: LhsHolder::Registers,
                        ..PlaneFragmentDualContractMicrokernelSettings::fragments(1, 8)
                    },
                    heads: NonZeroUsize::new(1).unwrap(),
                    planes_along_values: NonZeroUsize::new(planes_along_values).unwrap(),
                    pipelining,
                    layout: StageLayout::SwizzledBlocks,
                    ..CubeStagedDualContractMicrokernelSettings::DEFAULT
                },
            },
            cubes_along_keys: NonZeroUsize::new(cubes_along_keys).unwrap(),
        }
    }

    #[test]
    fn f32_runs_on_tf32_where_the_device_offers_nothing_exact() {
        use crate::kernels::{AttentionCacheLayout, CubeStagedAttentionRoutineSettings};

        let hw = offering_nvidia(devices::h100());
        let [_, _, _, f32] = problems();
        let settings =
            AttentionRoutineSettings::CubeStaged(CubeStagedAttentionRoutineSettings::DEFAULT);
        let dense = AttentionSettingLauncher::prepare(&hw, &f32, settings)
            .expect("dense f32 prepares on tf32");
        let meta = dense.prepared_launch().dual_contract_meta().unwrap();
        assert_eq!(meta.kernel_elements[1], TF32);
        assert_eq!(meta.kernel_elements[2], TF32);

        let paged = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 64 },
            ..f32
        };
        let paged_prep = AttentionSettingLauncher::prepare(&hw, &paged, settings)
            .expect("paged f32 prepares on tf32");
        let paged_meta = paged_prep.prepared_launch().dual_contract_meta().unwrap();
        assert_eq!(paged_meta.kernel_elements[1], TF32);
        assert_eq!(paged_meta.kernel_elements[2], TF32);
    }

    #[test]
    fn staged_e4m3_value_width_is_16_on_rtx_pro_6000_and_narrows_safely() {
        use crate::kernels::test_support::{cached, offering_fp8};
        use crate::kernels::{
            CubeStagedAttentionRoutineSettings, HypercubeFragmentPartialAttentionRoutineSettings,
        };
        use cubecl::cmma::LdMatrixForm;
        use cubecl::tile::stage::Pipelining;

        let hw = offering_fp8();
        let decode = cached(1, 4096, E4M3, E4M3).unbounded();
        let setting = decode_last_arrival_setting(2, Pipelining::SINGLE, 4);

        let la = AttentionSettingLauncher::prepare(
            &hw,
            &decode,
            AttentionRoutineSettings::HypercubeLastArrivalFragment(setting),
        )
        .expect("last-arrival prepares on rtx_pro_6000");
        let la_meta = la.prepared_launch().dual_contract_meta().unwrap();
        assert_eq!(la_meta.widths.rhs1, 16);
        assert_eq!(la_meta.slot_width_scalars, 4);

        let partial = AttentionSettingLauncher::prepare(
            &hw,
            &decode,
            AttentionRoutineSettings::HypercubeFragmentPartial(
                HypercubeFragmentPartialAttentionRoutineSettings {
                    microkernel: setting.microkernel,
                    cubes_along_keys: setting.cubes_along_keys,
                },
            ),
        )
        .expect("fragment partial prepares on rtx_pro_6000");
        assert_eq!(
            partial
                .prepared_launch()
                .dual_contract_meta()
                .unwrap()
                .widths
                .rhs1,
            16
        );

        let cube = AttentionSettingLauncher::prepare(
            &hw,
            &decode,
            AttentionRoutineSettings::CubeStaged(CubeStagedAttentionRoutineSettings {
                microkernel: setting.microkernel.cube,
                ..CubeStagedAttentionRoutineSettings::DEFAULT
            }),
        )
        .expect("cube staged prepares on rtx_pro_6000");
        assert_eq!(
            cube.prepared_launch()
                .dual_contract_meta()
                .unwrap()
                .widths
                .rhs1,
            16
        );

        let mut no_pair = hw.clone();
        devices::features(&mut no_pair)
            .matmul
            .ldmatrix_forms
            .remove(&LdMatrixForm::M16N16B8);
        let narrow_hw = AttentionSettingLauncher::prepare(
            &no_pair,
            &decode,
            AttentionRoutineSettings::HypercubeLastArrivalFragment(setting),
        )
        .expect("last-arrival prepares without M16N16B8");
        assert_eq!(
            narrow_hw
                .prepared_launch()
                .dual_contract_meta()
                .unwrap()
                .widths
                .rhs1,
            8
        );

        let mut dv72 = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 72), F16);
        dv72.elements.rhs0 = E4M3;
        dv72.elements.rhs1 = E4M3;
        let dv72 = dv72.unbounded();
        let single_warp = decode_last_arrival_setting(1, Pipelining::SINGLE, 4);
        let dv72_prep = AttentionSettingLauncher::prepare(
            &hw,
            &dv72,
            AttentionRoutineSettings::HypercubeLastArrivalFragment(single_warp),
        )
        .expect("dv=72 prepares");
        assert_eq!(
            dv72_prep
                .prepared_launch()
                .dual_contract_meta()
                .unwrap()
                .widths
                .rhs1,
            8
        );
    }

    #[test]
    fn six_head_and_four_head_candidates_fit_in_64k_shared_memory() {
        use crate::kernels::test_support::{
            fp8_verify_head_dim_256, manual_mma_64k_lds, storing_fp8,
        };
        use cubecl::tile::space::ComputeScope;
        use cubek_compose::settings::G;

        let manual = manual_mma_64k_lds();
        let problem = fp8_verify_head_dim_256().unbounded();

        let partial_fits =
            AttentionExecutor::settings(&manual, AttentionKernel::HypercubeFragmentPartial)
                .into_iter()
                .any(|settings| {
                    matches!(
                        settings,
                        AttentionRoutineSettings::HypercubeFragmentPartial(s)
                            if s.cubes_along_keys.get() == 64
                    ) && AttentionSettingLauncher::prepare(&manual, &problem, settings).is_ok_and(
                        |p| {
                            p.prepared_launch()
                                .blueprint()
                                .partitioning()
                                .box_of(ComputeScope::Cube)
                                .extent(G)
                                == 6
                        },
                    )
                });
        assert!(partial_fits);

        let stream_fits =
            AttentionExecutor::settings(&manual, AttentionKernel::HypercubeStreamFragment)
                .into_iter()
                .any(|settings| {
                    AttentionSettingLauncher::prepare(&manual, &problem, settings).is_ok_and(|p| {
                        p.prepared_launch()
                            .blueprint()
                            .partitioning()
                            .box_of(ComputeScope::Cube)
                            .extent(G)
                            == 6
                    })
                });
        assert!(stream_fits);

        let cmma = storing_fp8(offering(devices::strix_halo(), 16));
        let four_head_fits =
            AttentionExecutor::settings(&cmma, AttentionKernel::HypercubeFragmentPartial)
                .into_iter()
                .any(|settings| {
                    AttentionSettingLauncher::prepare(&cmma, &problem, settings).is_ok_and(|p| {
                        p.prepared_launch()
                            .blueprint()
                            .partitioning()
                            .box_of(ComputeScope::Cube)
                            .extent(G)
                            == 4
                    })
                });
        assert!(four_head_fits);
    }

    #[test]
    fn a_paged_fp8_cache_widens_without_fp8_mma_and_declines_unaligned_words() {
        use crate::kernels::test_support::{FP8_CACHES, cached, offering_fp8, storing_fp8};
        use crate::kernels::{
            ATTENTION_WORD_ALIGNMENT_UNMET, AttentionCacheLayout,
            CubeStagedAttentionRoutineSettings, HypercubeFragmentPartialAttentionRoutineSettings,
            HypercubeStreamFragmentAttentionRoutineSettings,
        };
        use cubecl::features::MmaConfig;
        use cubek_compose::settings::CubeStagedDualContractMicrokernelSettings;
        use cubek_microkernel::dual_contract::plane::PlaneFragmentDualContractMicrokernelSettings;

        let no_fp8_mma = storing_fp8(devices::offering_cmma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [F16, BF16].map(|element| MmaConfig {
                a_type: element,
                b_type: element,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }),
        ));
        let with_fp8_mma = offering_fp8();
        let cube_default =
            AttentionRoutineSettings::CubeStaged(CubeStagedAttentionRoutineSettings::DEFAULT);

        for query in [F16, BF16] {
            for (key, value) in FP8_CACHES {
                let mut paged =
                    AttentionRoutineProblem::dense((1, 32, 8), (512, 4096), (64, 64), query)
                        .unbounded();
                paged.elements.rhs0 = key;
                paged.elements.rhs1 = value;
                paged.cache = AttentionCacheLayout::Pages { page_size: 64 };

                let widened = AttentionSettingLauncher::prepare(&no_fp8_mma, &paged, cube_default)
                    .expect("paged e4m3 widens to query element without FP8 MMA");
                let meta = widened.prepared_launch().dual_contract_meta().unwrap();
                let expected_key = match key == E4M3 {
                    true => query,
                    false => key,
                };
                let expected_value = match value == E4M3 {
                    true => query,
                    false => value,
                };
                assert_eq!(
                    (meta.kernel_elements[1], meta.kernel_elements[2]),
                    (expected_key, expected_value)
                );
                assert!(meta.widths.rhs0 >= 4 && meta.widths.rhs1 >= 4);

                let mut unaligned = paged.clone();
                unaligned.start_bytes.rhs0 = 2;
                let declined =
                    AttentionSettingLauncher::prepare(&no_fp8_mma, &unaligned, cube_default);
                match key == E4M3 {
                    true => assert_eq!(declined.err(), Some(ATTENTION_WORD_ALIGNMENT_UNMET)),
                    false => assert!(declined.is_ok()),
                }
            }
        }

        let mut paged_native =
            AttentionRoutineProblem::dense((1, 32, 8), (512, 4096), (128, 128), F16).unbounded();
        paged_native.elements.rhs0 = E4M3;
        paged_native.elements.rhs1 = E4M3;
        paged_native.cache = AttentionCacheLayout::Pages { page_size: 64 };
        let native_settings =
            AttentionRoutineSettings::CubeStaged(CubeStagedAttentionRoutineSettings {
                microkernel: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 4),
                    ..CubeStagedDualContractMicrokernelSettings::DEFAULT
                },
                ..CubeStagedAttentionRoutineSettings::DEFAULT
            });
        let native =
            AttentionSettingLauncher::prepare(&with_fp8_mma, &paged_native, native_settings)
                .expect("paged e4m3 prepares on native FP8 MMA");
        let native_meta = native.prepared_launch().dual_contract_meta().unwrap();
        assert_eq!(
            (
                native_meta.kernel_elements[1],
                native_meta.kernel_elements[2]
            ),
            (E4M3, E4M3)
        );

        // HypercubeFragmentPartial and HypercubeStreamFragment paged FP8 widening & unaligned decline.
        let mut paged_decode = cached(1, 4096, E4M3, E4M3).unbounded();
        paged_decode.cache = AttentionCacheLayout::Pages { page_size: 64 };
        let partial_default = AttentionRoutineSettings::HypercubeFragmentPartial(
            HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
        );
        let partial_widened =
            AttentionSettingLauncher::prepare(&no_fp8_mma, &paged_decode, partial_default)
                .expect("paged e4m3 widens in fragment partial");
        let p_meta = partial_widened
            .prepared_launch()
            .dual_contract_meta()
            .unwrap();
        assert_eq!(
            (p_meta.kernel_elements[1], p_meta.kernel_elements[2]),
            (F16, F16)
        );

        let mut unaligned_partial = paged_decode.clone();
        unaligned_partial.start_bytes.rhs0 = 2;
        assert_eq!(
            AttentionSettingLauncher::prepare(&no_fp8_mma, &unaligned_partial, partial_default)
                .err(),
            Some(ATTENTION_WORD_ALIGNMENT_UNMET)
        );

        let mut paged_prefill = cached(512, 4096, E4M3, E4M3).unbounded();
        paged_prefill.cache = AttentionCacheLayout::Pages { page_size: 64 };
        let stream_default = AttentionRoutineSettings::HypercubeStreamFragment(
            HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT,
        );
        let stream_widened =
            AttentionSettingLauncher::prepare(&no_fp8_mma, &paged_prefill, stream_default)
                .expect("paged e4m3 widens in stream fragment");
        let s_meta = stream_widened
            .prepared_launch()
            .dual_contract_meta()
            .unwrap();
        assert_eq!(
            (s_meta.kernel_elements[1], s_meta.kernel_elements[2]),
            (F16, F16)
        );

        let mut unaligned_stream = paged_prefill;
        unaligned_stream.start_bytes.rhs1 = 2;
        assert_eq!(
            AttentionSettingLauncher::prepare(&no_fp8_mma, &unaligned_stream, stream_default).err(),
            Some(ATTENTION_WORD_ALIGNMENT_UNMET)
        );
    }

    #[test]
    fn packed_multi_box_multi_sequence_declines_while_single_sequence_and_single_box_prepare() {
        use crate::kernels::{
            HypercubeShuffleAttentionRoutineSettings, PACKED_QUERIES_UNREAD, QueryLayout,
        };

        let hw = devices::h100();
        let settings = AttentionRoutineSettings::HypercubeLastArrivalShuffle(
            HypercubeShuffleAttentionRoutineSettings::DEFAULT,
        );
        let single_seq_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 16 },
            ..AttentionRoutineProblem::dense((1, 32, 8), (16, 4096), (128, 128), F16).unbounded()
        };
        let single_box_batch_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 4 },
            ..AttentionRoutineProblem::dense((4, 32, 8), (1, 4096), (128, 128), F16).unbounded()
        };
        let multi_box_batch_packed = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            ..AttentionRoutineProblem::dense((65, 32, 8), (1024, 4096), (128, 128), F16).unbounded()
        };

        assert!(AttentionSettingLauncher::prepare(&hw, &single_seq_packed, settings).is_ok());
        assert!(AttentionSettingLauncher::prepare(&hw, &single_box_batch_packed, settings).is_ok());
        assert_eq!(
            AttentionSettingLauncher::prepare(&hw, &multi_box_batch_packed, settings).err(),
            Some(PACKED_QUERIES_UNREAD)
        );

        let rtx = devices::rtx_pro_6000();
        let multi_seq_runs = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 8 },
            ..AttentionRoutineProblem::dense((3, 2, 2), (4, 300), (32, 32), F16).unbounded()
        };
        for s in AttentionExecutor::settings(&rtx, AttentionKernel::HypercubeLastArrivalShuffle) {
            assert_eq!(
                AttentionSettingLauncher::prepare(&rtx, &multi_seq_runs, s).err(),
                Some(PACKED_QUERIES_UNREAD),
                "multi-sequence EndToEnd runs must decline under {s}"
            );
        }
    }

    #[test]
    fn end_to_end_last_arrival_fragment_prepares_while_partial_and_stream_decline() {
        use crate::kernels::{
            AttentionCacheLayout, HypercubeFragmentPartialAttentionRoutineSettings,
            HypercubeLastArrivalFragmentAttentionRoutineSettings,
            HypercubeStreamFragmentAttentionRoutineSettings, PACKED_QUERIES_UNREAD, QueryLayout,
        };

        let hw = devices::h100();
        let last_arrival = AttentionRoutineSettings::HypercubeLastArrivalFragment(
            HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT,
        );
        let partial = AttentionRoutineSettings::HypercubeFragmentPartial(
            HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
        );
        let stream = AttentionRoutineSettings::HypercubeStreamFragment(
            HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT,
        );

        for (batch, seq_q, total_count) in [(1usize, 64usize, 64usize), (3, 73, 90)] {
            let problem = AttentionRoutineProblem {
                queries: QueryLayout::EndToEnd { total_count },
                cache: AttentionCacheLayout::Pages { page_size: 64 },
                ..AttentionRoutineProblem::dense((batch, 32, 8), (seq_q, 1024), (64, 64), F16)
                    .unbounded()
            };
            assert!(
                AttentionSettingLauncher::prepare(&hw, &problem, last_arrival).is_ok(),
                "HypercubeLastArrivalFragment must prepare on EndToEnd (batch={batch}, seq_q={seq_q})"
            );
            assert_eq!(
                AttentionSettingLauncher::prepare(&hw, &problem, partial).err(),
                Some(PACKED_QUERIES_UNREAD),
                "HypercubeFragmentPartial must decline EndToEnd"
            );
            assert_eq!(
                AttentionSettingLauncher::prepare(&hw, &problem, stream).err(),
                Some(PACKED_QUERIES_UNREAD),
                "HypercubeStreamFragment must decline EndToEnd"
            );
        }
    }

    #[test]
    fn end_to_end_last_arrival_fragment_expands_ir() {
        use crate::kernels::test_support::offering_fp8;
        use crate::kernels::{
            AttentionCache, AttentionQueries, AttentionScoring, AttentionVisibility,
            AttentionWorkspace, HypercubeLastArrivalFragmentAttentionRoutineSettings, KvSource,
            QueryPlacement,
        };
        use cubecl::frontend::{DynamicScalar, GenericSlot};
        use cubecl::ir::{AddressType, settings};
        use cubecl::prelude::{
            Atomic, ComptimeOption, ComptimeOptionArgs, ComptimeOptionExpand, Const, KernelBuilder,
            KernelLauncher, KernelSettings, LaunchArg,
        };
        use cubecl::tile::Partitioning;
        use cubecl::tile::launch::{Destination, OutputArgs};
        use cubek_compose::{KernelOperands, RawOutputs, hypercube_composition_kernel};

        let client = cubecl::test_device().client();
        let hw = offering_fp8();
        let zeros = |s: &[usize], elem: ElemType| {
            let mut strides = vec![1usize; s.len()];
            for i in (0..s.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * s[i + 1];
            }
            PlainTensor::zeros(&client, s, strides, elem)
        };
        let kv = KvSource::new(AttentionCache::Float {
            key: zeros(&[16, 2, 64, 64], E4M3),
            value: zeros(&[16, 2, 64, 64], E4M3),
            scales: Default::default(),
            blocks: None,
        })
        .paged(zeros(&[1, 16], U32));
        let tensors = AttentionTensors::attention(
            &client,
            AttentionQueries::Packed {
                query: zeros(&[64, 8, 64], F16),
                ends: PlainTensor::from_u32s(&client, &[1], &[64]),
                longest: 64,
                lengths: PlainTensor::from_u32s(&client, &[1], &[1024]),
            },
            kv,
            AttentionScoring::standard(AttentionVisibility::Causal {
                anchor: QueryPlacement::Last,
            }),
            zeros(&[64, 8, 64], F16),
        )
        .expect("packed tensors");
        let tensors = tensors.with_logsumexp(zeros(&[64, 8], F32)).expect("lse");
        let setting = AttentionRoutineSettings::HypercubeLastArrivalFragment(
            HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT,
        );
        let ws = AttentionWorkspace::allocate(
            &client,
            crate::kernels::AttentionWorkspaceBytes {
                partials_bytes: 1 << 25,
                arrivals_bytes: 1 << 14,
                query_bytes: 0,
            },
        );
        let tensors = tensors.with_workspace(ws);
        let unbounded = tensors.problem().unbounded();
        let prep = AttentionSettingLauncher::prepare(&hw, &unbounded, setting)
            .expect("last-arrival fragment prepares on EndToEnd");
        let main = prep.prepared_launch();
        let meta = main.dual_contract_meta().unwrap();
        let mut bind_grid = main.grid().clone();
        bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
        bind_grid.shared_memory = 0;
        let binder = AttentionBinder::new(&tensors);
        let slots = carve_slots_if_needed(&binder, meta)
            .expect("slots")
            .expect("slots required");
        let arrivals =
            carve_arrivals_if_needed(&binder, tensors.problem(), meta).expect("arrivals");
        let binding = binder
            .bind_for_grid(main, &bind_grid, meta, &AttentionQueryArg::AsStored)
            .expect("binds");
        let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");
        let operands_arg = KernelOperandsLaunch::dual_contract(
            binding.query,
            key_a,
            val_a,
            None,
            binding.mask,
            binding.distance_bias,
            RawTensorLaunch::u32(binding.lengths),
            binding.query_ends.map(RawTensorLaunch::u32),
            binding.lookahead.map(RawTensorLaunch::u32),
            &[binding.query_count, tensors.problem().key_count as u32],
            binding.scale,
        );
        let raw_out_arg = partial_slots_raw(
            slots.to_args(),
            AttentionRoutineProblem::SUM,
            meta.slot_width_scalars,
            None,
            None,
        );
        let arrivals_arg =
            arrivals.map(|t| t.binding().clone().into_tensor_arg().into_buffer_arg());
        let ks = KernelSettings::new(
            settings::Dim3::new_3d(
                main.grid().launch.cube_dim.x,
                main.grid().launch.cube_dim.y,
                main.grid().launch.cube_dim.z,
            ),
            settings::ExecutionMode::Checked,
            AddressType::U32,
        );
        let mut launcher = KernelLauncher::new(ks.clone());
        let mut builder = KernelBuilder::new(ks);
        builder.scope.device_properties(hw.properties.clone());
        builder.scope.state_mut().target_properties = (*hw.target).clone();
        let [sum, staged, prob, out_elem] = meta.kernel_elements;
        type Es = DynamicScalar<GenericSlot<1>>;
        type Ev = DynamicScalar<GenericSlot<2>>;
        type Eo = DynamicScalar<GenericSlot<3>>;
        builder.scope.register_type::<Es>(staged);
        builder.scope.register_type::<Ev>(prob);
        builder.scope.register_type::<Eo>(out_elem);

        let operands_c = KernelOperands::register(operands_arg, &mut launcher);
        let unbound_c = ComptimeOption::<
            <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
        >::register(ComptimeOptionArgs::None, &mut launcher);
        let o_c = <Buffered as Destination>::Arg::<Eo>::register(
            OutputArgs::Tensor(binding.out.arg()),
            &mut launcher,
        );
        let aux0_c = ComptimeOption::<&mut cubek_compose::BoxedTileTensor>::register(
            ComptimeOptionArgs::from(binding.logsumexp.map(Box::new)),
            &mut launcher,
        );
        let raw_out_c = ComptimeOption::<RawOutputs>::register(
            ComptimeOptionArgs::Some(raw_out_arg),
            &mut launcher,
        );
        let arrivals_c = <ComptimeOption<&[Atomic<u32>]> as LaunchArg>::register(
            ComptimeOptionArgs::from(arrivals_arg),
            &mut launcher,
        );
        let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

        let operands_e = KernelOperands::expand(&operands_c, &mut builder);
        let unbound_e = ComptimeOption::<
            <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
        >::expand(&unbound_c, &mut builder);
        let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
        let aux0_e =
            ComptimeOption::<&mut cubek_compose::BoxedTileTensor>::expand(&aux0_c, &mut builder);
        let mut raw_out_e = ComptimeOption::<RawOutputs>::expand(&raw_out_c, &mut builder);
        let mut slots_e = ComptimeOptionExpand::None;
        let arrivals_e =
            <ComptimeOption<&[Atomic<u32>]> as LaunchArg>::expand(&arrivals_c, &mut builder);
        let part_e = Partitioning::expand(&part_c, &mut builder);

        hypercube_composition_kernel::expand::<
            f32,
            Es,
            Ev,
            Eo,
            Const<1>,
            Buffered,
            StoredTileOperand,
        >(
            &builder.scope,
            1,
            &operands_e,
            &unbound_e,
            &mut o_e,
            aux0_e,
            ComptimeOptionExpand::None,
            &mut raw_out_e,
            &mut slots_e,
            arrivals_e,
            part_e,
            main.blueprint().clone(),
            [sum, staged, prob, out_elem],
        );
    }

    #[test]
    fn workspace_past_device_allocation_limit_and_short_of_query_decline() {
        use crate::kernels::test_support::cached;
        use crate::kernels::{
            ATTENTION_WORKSPACE_PAST_DEVICE, ATTENTION_WORKSPACE_SHORT,
            HypercubeFragmentPartialAttentionRoutineSettings,
            HypercubeShuffleAttentionRoutineSettings,
        };

        let mut hw = devices::h100();
        std::sync::Arc::make_mut(&mut hw.properties)
            .memory
            .max_page_size = 1024;
        let decode =
            AttentionRoutineProblem::dense((1, 32, 8), (1, 2048), (128, 128), F16).unbounded();
        let shuffle = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
        assert_eq!(
            AttentionSettingLauncher::prepare(
                &hw,
                &decode,
                AttentionRoutineSettings::HypercubeLastArrivalShuffle(shuffle),
            )
            .err(),
            Some(ATTENTION_WORKSPACE_PAST_DEVICE)
        );
        assert_eq!(
            AttentionSettingLauncher::prepare(
                &hw,
                &decode,
                AttentionRoutineSettings::HypercubeShufflePartial(shuffle),
            )
            .err(),
            Some(ATTENTION_WORKSPACE_PAST_DEVICE)
        );

        // Converting launch workspace 1 byte short of the converted query declines.
        let fp8_hw = crate::kernels::test_support::offering_fp8();
        let fp8_problem = cached(1, 4096, E4M3, E4M3).unbounded();
        let part_default = AttentionRoutineSettings::HypercubeFragmentPartial(
            HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT,
        );
        let prepared = AttentionSettingLauncher::prepare(&fp8_hw, &fp8_problem, part_default)
            .expect("converting partial prepares with unbounded workspace");
        let needed = prepared.workspace_bytes();
        assert!(needed.query_bytes > 0);
        let short_query = AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes {
                query_bytes: needed.query_bytes - 1,
                ..needed
            }),
            ..fp8_problem
        };
        assert_eq!(
            AttentionSettingLauncher::prepare(&fp8_hw, &short_query, part_default).err(),
            Some(ATTENTION_WORKSPACE_SHORT)
        );
    }

    #[test]
    fn unit_fp8_cache_declines() {
        use crate::kernels::test_support::{FP8_CACHES, cached, offering_fp8};

        let hw = offering_fp8();
        for settings in AttentionExecutor::settings(&hw, AttentionKernel::Unit) {
            for (key, value) in FP8_CACHES {
                for queries in [512, 1] {
                    let problem = cached(queries, 4096, key, value).unbounded();
                    assert!(
                        matches!(
                            AttentionSettingLauncher::prepare(&hw, &problem, settings),
                            Err(Decline::Unserved { .. })
                        ),
                        "{settings}: {key:?} keys, {value:?} values at {queries} queries"
                    );
                }
            }
        }
    }

    #[test]
    fn blackwell_ir_expands_fragment_partial_and_last_arrival_across_multiwarp_and_wide_values() {
        use crate::kernels::test_support::offering_fp8;
        use crate::kernels::{
            AttentionCache, AttentionQueries, AttentionScoring, AttentionVisibility,
            AttentionWorkspace, CubeStagedAttentionRoutineSettings,
            HypercubeFragmentPartialAttentionRoutineSettings, KvSource, QueryPlacement,
        };
        use cubecl::frontend::{DynamicScalar, GenericSlot};
        use cubecl::ir::attributes::streaming_buffer_positions;
        use cubecl::ir::{AddressType, settings};
        use cubecl::prelude::{
            Atomic, ComptimeOption, ComptimeOptionArgs, ComptimeOptionExpand, Const, KernelBuilder,
            KernelLauncher, KernelSettings, LaunchArg,
        };
        use cubecl::tile::launch::{Destination, OutputArgs};
        use cubecl::tile::stage::Pipelining;
        use cubecl::tile::{Partitioning, TileTensor};
        use cubek_compose::{KernelOperands, RawOutputs, hypercube_composition_kernel};

        let client = cubecl::test_device().client();
        let hw = offering_fp8();
        let make_scope = |cube_dim: cubecl::CubeDim| {
            let ks = KernelSettings::new(
                settings::Dim3::new_3d(cube_dim.x, cube_dim.y, cube_dim.z),
                settings::ExecutionMode::Checked,
                AddressType::U32,
            );
            let launcher = KernelLauncher::new(ks.clone());
            let builder = KernelBuilder::new(ks);
            builder.scope.device_properties(hw.properties.clone());
            builder.scope.state_mut().target_properties = (*hw.target).clone();
            (launcher, builder)
        };
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&client, shape.to_vec(), elem))
        };

        let (batch, heads, kv_heads, head_dim, val_dim, page_size, pages_per_seq) = (
            2usize, 32usize, 8usize, 128usize, 128usize, 64usize, 16usize,
        );
        let pool_pages = batch * pages_per_seq;
        let kv = KvSource::new(AttentionCache::float(
            zeros(&[pool_pages, kv_heads, page_size, head_dim], E4M3),
            zeros(&[pool_pages, kv_heads, page_size, val_dim], E4M3),
        ))
        .paged(zeros(&[batch, pages_per_seq], U32));
        let lengths = zeros(&[batch], U32);

        let decode_probe = AttentionTensors::attention(
            &client,
            AttentionQueries::Dense {
                query: zeros(&[batch, heads, 1, head_dim], F16),
                lengths: lengths.clone(),
            },
            kv.clone(),
            AttentionScoring::standard(AttentionVisibility::new(false, None, QueryPlacement::Last)),
            zeros(&[batch, 1, heads, val_dim], F16),
        )
        .expect("paged FP8 decode tensors");

        let mut ws_bytes = AttentionWorkspaceBytes::ZERO;
        for pv in [1, 2, 4] {
            let setting = decode_last_arrival_setting(pv, Pipelining::SINGLE, 4);
            let prepared = AttentionSettingLauncher::prepare(
                &hw,
                &decode_probe.problem().unbounded(),
                AttentionRoutineSettings::HypercubeLastArrivalFragment(setting),
            )
            .expect("last-arrival prepares");
            ws_bytes = ws_bytes.covering(prepared.workspace_bytes());
        }
        let decode_tensors =
            decode_probe.with_workspace(AttentionWorkspace::allocate(&client, ws_bytes));
        let decode_binder = AttentionBinder::new(&decode_tensors);
        let decode_problem = decode_tensors.problem();

        for (pv, pipelining) in [
            (1, Pipelining::SINGLE),
            (2, Pipelining::DOUBLE),
            (4, Pipelining::SINGLE),
            (4, Pipelining::TRIPLE),
        ] {
            let la_setting = decode_last_arrival_setting(pv, pipelining, 4);
            let part_setting = HypercubeFragmentPartialAttentionRoutineSettings {
                microkernel: la_setting.microkernel,
                cubes_along_keys: la_setting.cubes_along_keys,
            };

            for (label, routine_settings) in [
                (
                    "partial",
                    AttentionRoutineSettings::HypercubeFragmentPartial(part_setting),
                ),
                (
                    "last-arrival",
                    AttentionRoutineSettings::HypercubeLastArrivalFragment(la_setting),
                ),
            ] {
                let prepared =
                    AttentionSettingLauncher::prepare(&hw, decode_problem, routine_settings)
                        .unwrap_or_else(|e| panic!("{label} prepare pv={pv}: {e:?}"));
                let main = prepared.prepared_launch();
                let meta = main.dual_contract_meta().unwrap();
                assert_eq!(meta.widths.rhs1, 16);
                assert_eq!(meta.slot_width_scalars, 4);

                let mut bind_grid = main.grid().clone();
                bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
                bind_grid.shared_memory = 0;

                let slots = carve_slots_if_needed(&decode_binder, meta)
                    .expect("slots carve")
                    .expect("slots required");
                let arrivals = carve_arrivals_if_needed(&decode_binder, decode_problem, meta)
                    .expect("arrivals carve");
                let binding = decode_binder
                    .bind_for_grid(main, &bind_grid, meta, &AttentionQueryArg::AsStored)
                    .expect("hypercube binds");
                let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");

                let operands_arg = KernelOperandsLaunch::dual_contract(
                    binding.query,
                    key_a,
                    val_a,
                    None,
                    binding.mask,
                    binding.distance_bias,
                    RawTensorLaunch::u32(binding.lengths),
                    None,
                    None,
                    &[binding.query_count, decode_problem.key_count as u32],
                    binding.scale,
                );
                let raw_out_arg = partial_slots_raw(
                    slots.to_args(),
                    AttentionRoutineProblem::SUM,
                    meta.slot_width_scalars,
                    None,
                    None,
                );
                let arrivals_arg =
                    arrivals.map(|t| t.binding().clone().into_tensor_arg().into_buffer_arg());

                let (mut launcher, mut builder) = make_scope(main.grid().launch.cube_dim);
                let [sum, staged, prob, out_elem] = meta.kernel_elements;
                type Es = DynamicScalar<GenericSlot<1>>;
                type Ev = DynamicScalar<GenericSlot<2>>;
                type Eo = DynamicScalar<GenericSlot<3>>;
                builder.scope.register_type::<Es>(staged);
                builder.scope.register_type::<Ev>(prob);
                builder.scope.register_type::<Eo>(out_elem);

                let operands_c = KernelOperands::register(operands_arg, &mut launcher);
                let unbound_c = ComptimeOption::<
                    <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
                >::register(ComptimeOptionArgs::None, &mut launcher);
                let o_c = <Buffered as Destination>::Arg::<Eo>::register(
                    OutputArgs::Tensor(binding.out.arg()),
                    &mut launcher,
                );
                let raw_out_c = ComptimeOption::<RawOutputs>::register(
                    ComptimeOptionArgs::Some(raw_out_arg),
                    &mut launcher,
                );
                let arrivals_c = <ComptimeOption<&[Atomic<u32>]> as LaunchArg>::register(
                    ComptimeOptionArgs::from(arrivals_arg),
                    &mut launcher,
                );
                let part_c =
                    Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

                let operands_e = KernelOperands::expand(&operands_c, &mut builder);
                let unbound_e = ComptimeOption::<
                    <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
                >::expand(&unbound_c, &mut builder);
                let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
                let mut raw_out_e = ComptimeOption::<RawOutputs>::expand(&raw_out_c, &mut builder);
                let mut slots_e = ComptimeOptionExpand::None;
                let arrivals_e = <ComptimeOption<&[Atomic<u32>]> as LaunchArg>::expand(
                    &arrivals_c,
                    &mut builder,
                );
                let part_e = Partitioning::expand(&part_c, &mut builder);

                let streaming = streaming_buffer_positions(
                    builder.scope.ctx(),
                    builder.scope.state().entry_func,
                );
                assert_eq!(
                    streaming,
                    vec![1, 3],
                    "{label} pv={pv}: decode K/V must stream, not Q or page tables"
                );

                hypercube_composition_kernel::expand::<
                    f32,
                    Es,
                    Ev,
                    Eo,
                    Const<1>,
                    Buffered,
                    StoredTileOperand,
                >(
                    &builder.scope,
                    1,
                    &operands_e,
                    &unbound_e,
                    &mut o_e,
                    ComptimeOptionExpand::None,
                    ComptimeOptionExpand::None,
                    &mut raw_out_e,
                    &mut slots_e,
                    arrivals_e,
                    part_e,
                    main.blueprint().clone(),
                    [sum, staged, prob, out_elem],
                );
                if label == "last-arrival" {
                    use cubecl::ir::pliron::printable::Printable;
                    let ir = builder
                        .scope
                        .state()
                        .entry_func
                        .disp(builder.scope.ctx())
                        .to_string();
                    let after_plane_sync = ir
                        .split_once("sync_scope Plane")
                        .expect("fragment partial drain issues sync_plane")
                        .1;
                    assert_eq!(
                        after_plane_sync.matches("sync_scope Cube").count(),
                        1,
                        "single-row-group parallel drain must emit only count_shared_arrival's sync_cube (pv={pv})"
                    );
                }
            }
        }

        // Prefill (seq_q = 8): ManyQueries -> K and V buffers must NOT be streaming.
        let prefill_tensors = AttentionTensors::attention(
            &client,
            AttentionQueries::Dense {
                query: zeros(&[batch, heads, 8, head_dim], F16),
                lengths,
            },
            kv,
            AttentionScoring::standard(AttentionVisibility::new(true, None, QueryPlacement::Last)),
            zeros(&[batch, 8, heads, val_dim], F16),
        )
        .expect("paged FP8 prefill tensors");
        let prefill_binder = AttentionBinder::new(&prefill_tensors);
        let cube_setting =
            AttentionRoutineSettings::CubeStaged(CubeStagedAttentionRoutineSettings {
                microkernel: decode_last_arrival_setting(1, Pipelining::SINGLE, 2)
                    .microkernel
                    .cube,
                ..CubeStagedAttentionRoutineSettings::DEFAULT
            });
        let cube_prep =
            AttentionSettingLauncher::prepare(&hw, prefill_tensors.problem(), cube_setting)
                .expect("cube staged prepares on prefill");
        let cube_main = cube_prep.prepared_launch();
        let cube_meta = cube_main.dual_contract_meta().unwrap();
        let mut bind_grid = cube_main.grid().clone();
        bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
        bind_grid.shared_memory = 0;
        let binding = prefill_binder
            .bind_for_grid(
                cube_main,
                &bind_grid,
                cube_meta,
                &AttentionQueryArg::AsStored,
            )
            .expect("prefill binds");
        let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");
        let (mut launcher, mut builder) = make_scope(cube_main.grid().launch.cube_dim);
        let q_c = TileTensor::register(binding.query, &mut launcher);
        let k_c = TileTensor::register(key_a, &mut launcher);
        let v_c = TileTensor::register(val_a, &mut launcher);
        let _ = TileTensor::expand(&q_c, &mut builder);
        let _ = TileTensor::expand(&k_c, &mut builder);
        let _ = TileTensor::expand(&v_c, &mut builder);
        assert!(
            streaming_buffer_positions(builder.scope.ctx(), builder.scope.state().entry_func)
                .is_empty(),
            "multi-query prefill must keep KV tiles cached in L2"
        );
    }

    #[test]
    fn blackwell_ir_expands_decode_held_query_split_keys_and_triple_buffered() {
        use crate::kernels::test_support::offering_fp8;
        use crate::kernels::{
            AttentionCache, AttentionQueries, AttentionScoring, AttentionVisibility,
            CubeStagedAttentionRoutineSettings, KvSource, QueryOrder, QueryPlacement,
        };
        use core::num::NonZeroUsize;
        use cubecl::frontend::{DynamicScalar, GenericSlot};
        use cubecl::ir::attributes::streaming_buffer_positions;
        use cubecl::ir::pliron::printable::Printable;
        use cubecl::ir::{AddressType, settings};
        use cubecl::prelude::{
            ComptimeOption, ComptimeOptionArgs, Const, KernelBuilder, KernelLauncher,
            KernelSettings, LaunchArg,
        };
        use cubecl::tile::Partitioning;
        use cubecl::tile::launch::{Destination, OutputArgs};
        use cubecl::tile::stage::Pipelining;
        use cubek_compose::settings::{CacheLines, CubeStagedDualContractMicrokernelSettings};
        use cubek_compose::{BoxedTileTensor, KernelOperands, RawOutputs, cube_composition_kernel};
        use cubek_microkernel::dual_contract::plane::{
            LhsHolder, PlaneFragmentDualContractMicrokernelSettings,
        };
        use cubek_std::microkernel::StageLayout;

        const BF16: ElemType = ElemType::Float(FloatKind::BF16);

        let client = cubecl::test_device().client();
        let hw = offering_fp8();
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&client, shape.to_vec(), elem))
        };

        let (batch, heads, kv_heads, head_dim, val_dim, page_size, pages_per_seq) = (
            32usize, 32usize, 8usize, 128usize, 128usize, 64usize, 8usize,
        );
        let pool_pages = batch * pages_per_seq;
        let kv = KvSource::new(AttentionCache::float(
            zeros(&[pool_pages, kv_heads, page_size, head_dim], E4M3),
            zeros(&[pool_pages, kv_heads, page_size, val_dim], E4M3),
        ))
        .paged(zeros(&[batch, pages_per_seq], U32));
        let lengths = zeros(&[batch], U32);
        let decode_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 1, head_dim], BF16),
            lengths: lengths.clone(),
        };
        let decode_out = zeros(&[batch, 1, heads, val_dim], BF16);
        let tensors_no_lse = AttentionTensors::attention(
            &client,
            decode_queries.clone(),
            kv.clone(),
            AttentionScoring::standard(AttentionVisibility::new(false, None, QueryPlacement::Last)),
            decode_out.clone(),
        )
        .expect("paged FP8 decode tensors");
        let tensors_with_lse = AttentionTensors::attention(
            &client,
            decode_queries,
            kv.clone(),
            AttentionScoring::standard(AttentionVisibility::new(false, None, QueryPlacement::Last)),
            decode_out,
        )
        .expect("paged FP8 decode tensors")
        .with_logsumexp(zeros(&[batch, heads, 1], F32))
        .expect("decode logsumexp");
        let tensors_multi_group_lse = AttentionTensors::attention(
            &client,
            AttentionQueries::Dense {
                query: zeros(&[batch, heads, 16, head_dim], BF16),
                lengths,
            },
            kv,
            AttentionScoring::standard(AttentionVisibility::new(false, None, QueryPlacement::Last)),
            zeros(&[batch, 16, heads, val_dim], BF16),
        )
        .expect("paged FP8 multi-query tensors")
        .with_logsumexp(zeros(&[batch, heads, 16], F32))
        .expect("multi-query logsumexp");

        let expand_case = |tensors: &AttentionTensors,
                           setting: CubeStagedAttentionRoutineSettings,
                           expected_streaming: Vec<usize>|
         -> (usize, usize, usize, cubecl::CubeCount, String) {
            let binder = AttentionBinder::new(tensors);
            let problem = tensors.problem();
            let prepared = AttentionSettingLauncher::prepare(
                &hw,
                &problem.unbounded(),
                AttentionRoutineSettings::CubeStaged(setting),
            )
            .unwrap_or_else(|e| panic!("prepare {setting}: {e:?}"));
            let main = prepared.prepared_launch();
            let meta = main.dual_contract_meta().unwrap();
            let grid = main.grid();
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;

            let binding = binder
                .bind_for_grid(main, &bind_grid, meta, &AttentionQueryArg::AsStored)
                .expect("cube staged binds");
            let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");

            let max_q_blocks = cubek_compose::PackedQueryGrid::max_q_blocks(
                problem.query_count,
                binding.query_count as usize,
                meta.box_row_count,
            );
            let operands_arg = KernelOperandsLaunch::dual_contract(
                binding.query,
                key_a,
                val_a,
                None,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                binding.query_ends.map(RawTensorLaunch::u32),
                binding.lookahead.map(RawTensorLaunch::u32),
                &[binding.query_count, max_q_blocks, problem.key_count as u32],
                binding.scale,
            );
            let ks = KernelSettings::new(
                settings::Dim3::new_3d(
                    grid.launch.cube_dim.x,
                    grid.launch.cube_dim.y,
                    grid.launch.cube_dim.z,
                ),
                settings::ExecutionMode::Checked,
                AddressType::U32,
            );
            let mut launcher = KernelLauncher::new(ks.clone());
            let mut builder = KernelBuilder::new(ks);
            builder.scope.device_properties(hw.properties.clone());
            builder.scope.state_mut().target_properties = (*hw.target).clone();

            let [sum, staged, prob, out_elem] = meta.kernel_elements;
            type Es = DynamicScalar<GenericSlot<1>>;
            type Ev = DynamicScalar<GenericSlot<2>>;
            type Eo = DynamicScalar<GenericSlot<3>>;
            builder.scope.register_type::<Es>(staged);
            builder.scope.register_type::<Ev>(prob);
            builder.scope.register_type::<Eo>(out_elem);

            let operands_c = KernelOperands::register(operands_arg, &mut launcher);
            let unbound_c = ComptimeOption::<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            >::register(ComptimeOptionArgs::None, &mut launcher);
            let o_c = <Buffered as Destination>::Arg::<Eo>::register(
                OutputArgs::Tensor(binding.out.arg()),
                &mut launcher,
            );
            let aux_c = <ComptimeOption<&mut BoxedTileTensor> as LaunchArg>::register(
                ComptimeOptionArgs::from(binding.logsumexp.map(Box::new)),
                &mut launcher,
            );
            let raw_out_c =
                ComptimeOption::<RawOutputs>::register(ComptimeOptionArgs::None, &mut launcher);
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);

            let operands_e = KernelOperands::expand(&operands_c, &mut builder);
            let unbound_e = ComptimeOption::<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            >::expand(&unbound_c, &mut builder);
            let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
            let aux_e =
                <ComptimeOption<&mut BoxedTileTensor> as LaunchArg>::expand(&aux_c, &mut builder);
            let mut raw_out_e = ComptimeOption::<RawOutputs>::expand(&raw_out_c, &mut builder);
            let part_e = Partitioning::expand(&part_c, &mut builder);

            assert_eq!(
                streaming_buffer_positions(builder.scope.ctx(), builder.scope.state().entry_func),
                expected_streaming,
                "unexpected streaming buffers for {setting}"
            );

            cube_composition_kernel::expand::<f32, Es, Ev, Eo, Const<1>, Buffered, StoredTileOperand>(
                &builder.scope,
                1,
                &operands_e,
                &unbound_e,
                &mut o_e,
                aux_e,
                &mut raw_out_e,
                part_e,
                main.blueprint().clone(),
                [sum, staged, prob, out_elem],
            );

            let ir = builder
                .scope
                .state()
                .entry_func
                .disp(builder.scope.ctx())
                .to_string();
            (
                meta.widths.rhs1,
                meta.widths.out,
                grid.planes().count,
                grid.launch.cube_count.clone(),
                ir,
            )
        };

        for (seq_kv, pk, pv, pipelining, with_lse) in [
            (4usize, 1usize, 4usize, Pipelining::TRIPLE, false),
            (4, 2, 2, Pipelining::DOUBLE, false),
            (4, 2, 2, Pipelining::DOUBLE, true),
        ] {
            let tensors = if with_lse {
                &tensors_with_lse
            } else {
                &tensors_no_lse
            };
            let setting = CubeStagedAttentionRoutineSettings {
                microkernel: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, seq_kv)
                        .querying(LhsHolder::Registers)
                        .along(CacheLines::AsStored),
                    heads: NonZeroUsize::MIN,
                    planes_along_queries: NonZeroUsize::MIN,
                    planes_along_keys: NonZeroUsize::new(pk).unwrap(),
                    planes_along_values: NonZeroUsize::new(pv).unwrap(),
                    pipelining,
                    layout: StageLayout::SwizzledBlocks,
                },
                queries: QueryOrder::LastFirst,
            };
            assert!(setting.microkernel.is_decode_held_query());
            let (v_width, out_width, planes, cube_count, ir) =
                expand_case(tensors, setting, vec![1, 3]);
            assert_eq!(v_width, 16);
            assert_eq!(out_width, 1);
            assert_eq!(planes, pk * pv);
            let cubecl::CubeCount::Static(cx, cy, cz) = cube_count else {
                panic!("expected static cube count, got {cube_count:?}");
            };
            assert_eq!((cx * cy * cz) as usize, batch * kv_heads);
            assert!(!ir.contains("sync_scope Device"));
            assert_eq!(ir.matches("sync_scope Plane").count(), usize::from(pk > 1));

            if pk == 2 && !with_lse {
                let staged_q = CubeStagedAttentionRoutineSettings {
                    microkernel: CubeStagedDualContractMicrokernelSettings {
                        plane: setting.microkernel.plane.querying(LhsHolder::Stage),
                        ..setting.microkernel
                    },
                    ..setting
                };
                let (_, _, _, _, staged_ir) = expand_case(tensors, staged_q, vec![1, 3]);
                assert_eq!(
                    staged_ir.matches("sync_scope Cube").count(),
                    ir.matches("sync_scope Cube").count() + 1,
                    "register-held query must omit the query-staging sync_cube"
                );
            }
        }

        let multi_group = CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 4)
                    .querying(LhsHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: NonZeroUsize::new(2).unwrap(),
                planes_along_queries: NonZeroUsize::MIN,
                planes_along_keys: NonZeroUsize::new(2).unwrap(),
                planes_along_values: NonZeroUsize::new(2).unwrap(),
                pipelining: Pipelining::DOUBLE,
                layout: StageLayout::SwizzledBlocks,
            },
            queries: QueryOrder::LastFirst,
        };
        let (_, _, mg_planes, _, mg_ir) =
            expand_case(&tensors_multi_group_lse, multi_group, Vec::new());
        assert_eq!(mg_planes, 8);
        assert!(!mg_ir.contains("sync_scope Device"));
        assert_eq!(mg_ir.matches("sync_scope Plane").count(), 1);
    }
}
