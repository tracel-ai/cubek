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
    DualContractBindMeta, HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands,
    OnlineSoftmaxMergeBindMeta, PreparedLaunch, RawOutputsLaunch, RawTensorLaunch, VoidDestination,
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

/// Crate-private behavior struct preparing, estimating, and launching forward attention and its
/// auxiliary cast/index-compose/merge stages through `cubek-compose`.
pub(crate) struct AttentionSettingLauncher;

impl AttentionSettingLauncher {
    /// Prepares `settings` for `problem` on `hw`, including any required query conversion and
    /// follow-up split-keys merge.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the forward stage, query conversion, workspace check, or follow-up
    /// merge declines on `hw`.
    pub(crate) fn prepare(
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
    pub(crate) fn prepare_estimated(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: AttentionRoutineSettings,
    ) -> Result<AttentionPrepared, Decline> {
        prepare_inner(hw, problem, settings, true)
    }

    /// Returns the analytical [`AttentionEstimate`] for `prepared` on `problem`, preparing with
    /// estimates if absent.
    pub(crate) fn estimate(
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
    pub(crate) fn launch_prepared(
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
            cast.launch(client)?;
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
            merge.launch(client)?;
        }
        Ok(())
    }

    /// Prepares the unit-scope page-index composition helper for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents are empty, overflow `u32`, or the grid declines on `hw`.
    pub(crate) fn prepare_page_compose(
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
    pub(crate) fn launch_page_compose(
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
    pub(crate) fn prepare_query_cast(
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
    pub(crate) fn launch_query_cast(
        client: &Client,
        prepared: &PreparedLaunch,
        problem: &AttentionQueryCastProblem,
        query: &PlainTensor,
        converted: &PlainTensor,
    ) -> Result<(), Decline> {
        let bound = prepare_bound_query_cast(client, prepared, problem, query, converted)?;
        bound.launch(client)
    }

    /// Prepares the plane-scope split-keys online-softmax merge helper for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents are empty or `hw` lacks committed planes.
    #[cfg(test)]
    pub(crate) fn prepare_split_merge(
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
    pub(crate) fn distinct_element_count(tensor: &PlainTensor) -> usize {
        let binding = tensor.binding();
        Self::distinct_shape(&binding.shape, &binding.strides)
            .iter()
            .product()
    }

    /// Returns the shape of what a view at `shape` and `strides` holds once, collapsing any
    /// stride-0 dimension to `extent.min(1)`.
    pub(crate) fn distinct_shape(shape: &[usize], strides: &[usize]) -> Vec<usize> {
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
    pub(crate) fn converted_view(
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

fn prepare_inner(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
    settings: AttentionRoutineSettings,
    include_estimate: bool,
) -> Result<AttentionPrepared, Decline> {
    let scope_settings = AttentionScheduleMapper::map_settings(settings);
    let workspace = AttentionScheduleMapper::map_workspace_policy(problem.workspace);
    let main = match include_estimate {
        true => PreparedLaunch::prepare_composable_estimated(
            hw,
            problem,
            &scope_settings,
            workspace,
            None,
        )?,
        false => PreparedLaunch::prepare_composable_with_workspace(
            hw,
            problem,
            &scope_settings,
            workspace,
        )?,
    };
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
            let merge_launch = match include_estimate {
                true => PreparedLaunch::prepare_composable_estimated(
                    hw,
                    &merge_problem,
                    &merge_settings,
                    cubek_compose::WorkspacePolicy::Absent,
                    None,
                )?,
                false => PreparedLaunch::prepare_composable(hw, &merge_problem, &merge_settings)?,
            };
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
            let cast_launch = match include_estimate {
                true => PreparedLaunch::prepare_composable_estimated(
                    hw,
                    &cast_problem,
                    &cast_settings,
                    cubek_compose::WorkspacePolicy::Absent,
                    None,
                )?,
                false => PreparedLaunch::prepare_composable(hw, &cast_problem, &cast_settings)?,
            };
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

struct BoundQueryCast {
    launch: PreparedLaunch,
    partitioning: cubek_compose::PartitioningArg,
    operands: KernelOperandsLaunch,
    raw_out: RawOutputsLaunch,
    elements: [ElemType; 4],
}

impl BoundQueryCast {
    fn launch(self, client: &Client) -> Result<(), Decline> {
        self.launch
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: self.partitioning,
                    operands: self.operands,
                    elements: self.elements,
                    output_width_count: 1,
                },
                None,
                (),
                None,
                Some(self.raw_out),
                None,
            )
    }
}

struct BoundMerge {
    launch: PreparedLaunch,
    partitioning: cubek_compose::PartitioningArg,
    raw_out: RawOutputsLaunch,
    meta: OnlineSoftmaxMergeBindMeta,
}

impl BoundMerge {
    fn launch(self, client: &Client) -> Result<(), Decline> {
        self.launch
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: self.partitioning,
                    operands: KernelOperandsLaunch::empty(),
                    elements: self.meta.kernel_elements,
                    output_width_count: self.meta.slot_width_scalars,
                },
                None,
                (),
                None,
                Some(self.raw_out),
                None,
            )
    }
}

fn prepare_bound_query_cast(
    client: &Client,
    prepared: &PreparedLaunch,
    problem: &AttentionQueryCastProblem,
    query: &PlainTensor,
    converted: &PlainTensor,
) -> Result<BoundQueryCast, Decline> {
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
    Ok(BoundQueryCast {
        launch: prepared.clone(),
        partitioning: launcher.partitioning_arg(),
        operands,
        raw_out,
        elements: [src_elem, src_elem, dst_elem, dst_elem],
    })
}

fn bind_query_cast(
    binder: &AttentionBinder,
    query_cast: Option<&(AttentionQueryCastProblem, PreparedLaunch)>,
) -> Result<(AttentionQueryArg, Option<BoundQueryCast>), Decline> {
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

fn bind_merge_if_needed(
    binder: &AttentionBinder,
    merge: Option<&(AttentionSplitMergeProblem, PreparedLaunch)>,
    slots: Option<&AttentionPartialSlots>,
) -> Result<Option<BoundMerge>, Decline> {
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
        slots: [slot_out, slot_max, slot_sum],
    } = binder.merge_args(slots);
    let raw_out = RawOutputsLaunch::partial_slots(
        RawTensorLaunch::vectorized(slot_out, problem.sum_elem, meta.slot_width_scalars),
        RawTensorLaunch::scalar(slot_max, problem.sum_elem),
        RawTensorLaunch::scalar(slot_sum, problem.sum_elem),
        Some(RawTensorLaunch::vectorized(
            out,
            problem.out_elem,
            meta.out_width_scalars,
        )),
        logsumexp.map(|t| RawTensorLaunch::scalar(t, problem.sum_elem)),
    );
    Ok(Some(BoundMerge {
        launch: launch.clone(),
        partitioning: launcher.partitioning_arg(),
        raw_out,
        meta,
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
        Scope::Unit => launch_unit_main(client, main, meta, problem, binding),
        Scope::Cube => launch_cube_main(client, main, meta, problem, binding),
        Scope::Hypercube => launch_hypercube_main(
            client, main, meta, kernel, problem, binder, binding, slots, arrivals,
        ),
        _ => Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META),
    }
}

fn launch_unit_main(
    client: &Client,
    main: &PreparedLaunch,
    meta: &DualContractBindMeta,
    problem: &AttentionRoutineProblem,
    binding: AttentionBinding,
) -> Result<(), Decline> {
    let (key, value) = binding.cache.into_tiles()?;
    let operands = KernelOperandsLaunch::dual_contract(
        binding.query,
        key,
        value,
        None,
        binding.mask,
        binding.distance_bias,
        RawTensorLaunch::u32(binding.lengths),
        None,
        &[binding.query_count, problem.key_count as u32],
        binding.scale,
    );
    main.execute_raw::<Buffered, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: binding.launcher.partitioning_arg(),
            operands,
            elements: meta.kernel_elements,
            output_width_count: 1,
        },
        None,
        (binding.out, Write::Replace),
        binding.logsumexp,
        None,
        None,
    )
}

fn launch_cube_main(
    client: &Client,
    main: &PreparedLaunch,
    meta: &DualContractBindMeta,
    problem: &AttentionRoutineProblem,
    binding: AttentionBinding,
) -> Result<(), Decline> {
    let (key, value) = binding.cache.into_tiles()?;
    let max_q_blocks = problem.query_count.div_ceil(meta.box_row_count) as u32;
    let operands = KernelOperandsLaunch::dual_contract(
        binding.query,
        key,
        value,
        None,
        binding.mask,
        binding.distance_bias,
        RawTensorLaunch::u32(binding.lengths),
        binding.query_ends.map(RawTensorLaunch::u32),
        &[binding.query_count, max_q_blocks, problem.key_count as u32],
        binding.scale,
    );
    main.execute_raw::<Buffered, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: binding.launcher.partitioning_arg(),
            operands,
            elements: meta.kernel_elements,
            output_width_count: main.width(),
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
    let sum_elem = AttentionRoutineProblem::SUM;

    match kernel {
        AttentionKernel::HypercubeLastArrivalShuffle => {
            let Some(arrivals_arg) = arrivals_arg else {
                return Breakable::broken(PREPARED_REQUIRES_ARRIVALS);
            };
            let AttentionMergeArgs {
                out,
                logsumexp,
                slots: [slot_out, slot_max, slot_sum],
            } = binder.merge_args(slots);
            let (key, value, fixup, packed) = unpack_cache(binding.cache);
            let lse_raw = (!packed)
                .then_some(logsumexp)
                .flatten()
                .map(|t| RawTensorLaunch::scalar(t, sum_elem));
            let raw_out = RawOutputsLaunch::partial_slots(
                RawTensorLaunch::vectorized(slot_out, sum_elem, meta.slot_width_scalars),
                RawTensorLaunch::scalar(slot_max, sum_elem),
                RawTensorLaunch::scalar(slot_sum, sum_elem),
                Some(RawTensorLaunch::scalar(out, problem.elements.out)),
                lse_raw,
            );
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                fixup,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                binding.query_ends.map(RawTensorLaunch::u32),
                &[binding.query_count, problem.key_count as u32],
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
                    aux_out0: None,
                    aux_out1: None,
                    slots: None,
                    arrivals: Some(arrivals_arg),
                    raw_outputs: Some(raw_out),
                },
                None,
            )
        }
        AttentionKernel::HypercubeShufflePartial => {
            let [slot_out, slot_max, slot_sum] = slots.to_args();
            let (key, value, fixup, _) = unpack_cache(binding.cache);
            let raw_out = RawOutputsLaunch::partial_slots(
                RawTensorLaunch::vectorized(slot_out, sum_elem, meta.slot_width_scalars),
                RawTensorLaunch::scalar(slot_max, sum_elem),
                RawTensorLaunch::scalar(slot_sum, sum_elem),
                None,
                None,
            );
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                fixup,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                None,
                &[binding.query_count, problem.key_count as u32],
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
                    aux_out0: None,
                    aux_out1: None,
                    slots: None,
                    arrivals: None,
                    raw_outputs: Some(raw_out),
                },
                None,
            )
        }
        AttentionKernel::HypercubeFragmentPartial => {
            let [slot_out, slot_max, slot_sum] = slots.to_args();
            let (key, value) = binding.cache.into_tiles()?;
            let raw_out = RawOutputsLaunch::partial_slots(
                RawTensorLaunch::vectorized(slot_out, sum_elem, meta.slot_width_scalars),
                RawTensorLaunch::scalar(slot_max, sum_elem),
                RawTensorLaunch::scalar(slot_sum, sum_elem),
                None,
                None,
            );
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                None,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                None,
                &[binding.query_count, problem.key_count as u32],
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
                    aux_out0: None,
                    aux_out1: None,
                    slots: None,
                    arrivals: None,
                    raw_outputs: Some(raw_out),
                },
                None,
            )
        }
        AttentionKernel::HypercubeLastArrivalFragment
        | AttentionKernel::HypercubeStreamFragment => {
            let Some(arrivals_arg) = arrivals_arg else {
                return Breakable::broken(PREPARED_REQUIRES_ARRIVALS);
            };
            let [slot_out, slot_max, slot_sum] = slots.to_args();
            let (key, value) = binding.cache.into_tiles()?;
            let raw_out = RawOutputsLaunch::partial_slots(
                RawTensorLaunch::vectorized(slot_out, sum_elem, meta.slot_width_scalars),
                RawTensorLaunch::scalar(slot_max, sum_elem),
                RawTensorLaunch::scalar(slot_sum, sum_elem),
                None,
                None,
            );
            let operands = KernelOperandsLaunch::dual_contract(
                binding.query,
                key,
                value,
                None,
                binding.mask,
                binding.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                None,
                &[binding.query_count, problem.key_count as u32],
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
                    aux_out0: binding.logsumexp,
                    aux_out1: None,
                    slots: None,
                    arrivals: Some(arrivals_arg),
                    raw_outputs: Some(raw_out),
                },
                None,
            )
        }
        _ => Breakable::broken(PREPARED_REQUIRES_DUAL_CONTRACT_META),
    }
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
    use crate::kernels::test_support::{offering, problems};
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
}
