//! Tile-DSL operand and output binding for [`MatmulTensors`] driven by [`PreparedLaunch`].

use super::base::{
    MATMUL_TENSORS_READ_FOR_OTHER_ROWS, MatmulLastArrivalBinding, MatmulTensors, batch_dimensions,
    blocks, read, table_batches,
};
use super::tma;
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{
    MatmulBinding, MatmulLanding, MatmulOutput, MatmulRegionBinding, MatmulRegionOutput,
    MatmulSinkOutput, TablePlacement,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{Arg, Bound, CopyEngine, Decline, Labelled, Unbound};
use cubecl::tile::{
    Dimension, Geometry, Indexing, Launcher, Partitioning, TileSpec, TileTensorLaunch,
};
use cubecl::zspace::Tiling;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{ContractBindMeta, PreparedLaunch};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulLines, MatmulOperand, MatmulOperands, MatmulRowsKind,
};
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};
use cubek_std::tensor::ArrivalCounters;

const CONTRACT_META_REQUIRED: &str =
    "a prepared contraction launch carries tiled-contraction binding metadata";
const STAGE_META_REQUIRED: &str =
    "a TMA contraction launch carries settled stage dimensions in its binding metadata";
const REGION_NOT_STORED_IN_BOX: &str =
    "a launch of whole Regions drains its box into shared memory";
const REGION_PREPARED_FOR_OTHER_ROLES: &str =
    "a launch of whole Regions was prepared for the tensors' roles";
const MASKED_ONLY_WHERE_OVERHANGING: &str =
    "a tiled matmul masks its output only where its tiles overhang it";

/// What should hold of a packed product a routine prepared
/// ([`MatmulRoutineProblem::check_outer_scales`]).
const OUTER_SCALES_CHECKED: &str =
    "the element packed inputs are decoded in holds the outer scales kept in their values";

/// Binds validated [`MatmulTensors`] operands and outputs for prepared composition launches.
///
/// # Assumptions
///
/// - `prepared` was prepared for `tensors.problem()` on `tensors.client()`'s hardware.
pub struct MatmulBinder;

impl MatmulBinder {
    /// Binds `lhs`, `rhs`, and the output buffer for `prepared`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`] if `tensors`' rows kind disagrees with
    /// `prepared`, or [`Decline::Broken`] on missing metadata or binding refusal.
    pub fn bind_buffer_prepared(
        tensors: &MatmulTensors,
        prepared: &PreparedLaunch,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let (meta, widths) = extract_contract_meta(prepared)?;
        if !tensors.is_read_for(meta.rows_kind) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let launcher = prepared.launcher(tensors.client())?;
        let (lhs, rhs) = bind_inputs_prepared(tensors, &launcher, prepared, meta, widths)?;
        let out = match is_float_pair(tensors) {
            true => {
                bind_out_buffer_float(tensors, &launcher, widths.out, prepared.masks_out(), meta)?
            }
            false => bind_out_buffer_packed(tensors, &launcher, widths.out)?,
        };
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        }
        .with_streaming_rhs(meta.streaming_rhs))
    }

    /// Binds `lhs`, `rhs`, and a TMA output tensor map for `prepared`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`] if `tensors`' rows kind disagrees with
    /// `prepared`, or [`Decline::Broken`] on missing TMA stage metadata or binding refusal.
    pub fn bind_tma_output_prepared(
        tensors: &MatmulTensors,
        prepared: &PreparedLaunch,
    ) -> Result<MatmulBinding<TileTensorLaunch, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let (meta, widths) = extract_contract_meta(prepared)?;
        if !tensors.is_read_for(meta.rows_kind) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let Some(stage) = &meta.stage else {
            return Breakable::broken(STAGE_META_REQUIRED);
        };
        let launcher = prepared.launcher(tensors.client())?;
        let (lhs, rhs) = bind_inputs_prepared(tensors, &launcher, prepared, meta, widths)?;
        let out = tma::tma_output(tensors, stage)?;
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        }
        .with_streaming_rhs(meta.streaming_rhs))
    }

    /// Binds `lhs`, `rhs`, and an [`Unbound`] sink output specification for `prepared`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`] if `tensors`' rows kind disagrees with
    /// `prepared`, or [`Decline::Broken`] on missing metadata or binding refusal.
    pub fn bind_sink_prepared(
        tensors: &MatmulTensors<MatmulSinkOutput>,
        prepared: &PreparedLaunch,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let (meta, widths) = extract_contract_meta(prepared)?;
        if !tensors.is_read_for(meta.rows_kind) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let launcher = prepared.launcher(tensors.client())?;
        let (lhs, rhs) = bind_inputs_prepared(tensors, &launcher, prepared, meta, widths)?;
        let out = match is_float_pair(tensors) {
            true => {
                let out = launcher
                    .unbound(&tensors.out.geometry)
                    .dimensions(&[M, N])
                    .batches(&batch_dimensions(tensors))
                    .vectorize(widths.out)
                    .build_spec()
                    .or_broken(ADMITTED_PLAN_RUNS)?;
                check_masked_where_overhanging(meta, &out.spec)?;
                out
            }
            false => {
                let dims = blocks(tensors).restated_dims(M, N, tensors.rhs.extent([K, N], N));
                build_restated_unbound(&launcher, &dims, widths.out)?
            }
        };
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        }
        .with_streaming_rhs(meta.streaming_rhs))
    }

    /// Binds `lhs`, `rhs`, and any `half` float output under `prepared`'s cached tile launcher.
    pub fn bind_region_prepared(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, TileTensorLaunch, TileTensorLaunch, Option<Bound>), Decline> {
        let (launcher, lhs, rhs, out_width) = bind_region_inputs_prepared(tensors, prepared)?;
        let blks = blocks(tensors);
        let half = tensors
            .out
            .half
            .as_ref()
            .map(|half| bind_region_half_bound(&launcher, half, &blks, out_width))
            .transpose()?;
        Ok((launcher, lhs, rhs, half))
    }

    /// Binds `lhs`, `rhs`, and an [`Unbound`] half-output specification under `prepared`'s cached
    /// tile launcher.
    pub fn bind_region_sink_prepared(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, TileTensorLaunch, TileTensorLaunch, Unbound), Decline> {
        let (launcher, lhs, rhs, out_width) = bind_region_inputs_prepared(tensors, prepared)?;
        let blks = blocks(tensors);
        let dims = blks.restated_dims(M, N, blks.n);
        let unbound = build_restated_unbound(&launcher, &dims, out_width)?;
        Ok((launcher, lhs, rhs, unbound))
    }

    /// Binds `lhs`, `rhs`, and a [`MatmulRegionBinding`] (the full product spec over all column
    /// roles plus optional `half` tile tensor) for region handoff.
    pub fn bind_region_handoff_prepared(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        prepared: &PreparedLaunch,
    ) -> Result<MatmulBinding<MatmulRegionBinding, TileTensorLaunch, TileTensorLaunch>, Decline>
    {
        let (launcher, lhs, rhs, out_width) = bind_region_inputs_prepared(tensors, prepared)?;
        let blks = blocks(tensors);
        let roles = tensors.out.roles.count();
        let columns = blks.n;
        let half = tensors
            .out
            .half
            .as_ref()
            .map(|half| bind_region_half_bound(&launcher, half, &blks, out_width).map(Bound::arg))
            .transpose()?;
        let mut product_dims = blks.restated_dims(M, N, roles * columns);
        let column_dimensions = blks.dimensions(N).map(|(dimension, _)| dimension);
        let first_column = product_dims
            .iter()
            .position(|&(dimension, _, _)| column_dimensions.contains(&dimension))
            .expect("restated dims should keep the columns' inside");
        product_dims.insert(first_column, (S, roles, columns));
        let product = build_restated_unbound(&launcher, &product_dims, out_width)?;
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out: MatmulRegionBinding { product, half },
        })
    }

    /// Binds last-arrival partial slots and arrival counters from the caller-owned workspace.
    ///
    /// # Assumptions
    ///
    /// - `workspace.arrivals` holds at least `counters * size_of::<u32>()` bytes for the grid's
    ///   arrival counter count, initialized to `0u32`.
    pub fn bind_last_arrival_prepared<Out: MatmulLanding + MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        prepared: &PreparedLaunch,
        launcher: &Launcher,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        let Some(workspace) = &tensors.workspace else {
            return Breakable::broken(
                "a last-arrival launch has a caller-owned workspace attached",
            );
        };
        let (meta, widths) = extract_contract_meta(prepared)?;
        let partitioning = Partitioning::new(
            prepared.concrete_space().clone(),
            prepared.blueprint().partitioning().levels().to_vec(),
        );
        let output: Vec<Dimension> = match read(tensors, |view| view.blocks()) {
            None => vec![M, N],
            Some(blks) => blks
                .restated_dims(M, N, 1)
                .into_iter()
                .map(|(dimension, _, _)| dimension)
                .collect(),
        };
        let dimensions: Vec<Dimension> = meta
            .distributed_batches
            .iter()
            .copied()
            .chain(output)
            .collect();
        let sum = tensors.problem().sum();
        let slots_shape = partitioning.arrival_slots(&dimensions);
        let counters = partitioning.arrival_counters();
        let required_partials_bytes = slots_shape
            .iter()
            .fold(1u64, |acc, &extent| acc.saturating_mul(extent as u64))
            .saturating_mul(sum.size() as u64);
        if workspace.partials.size_in_used() < required_partials_bytes {
            return Breakable::broken("workspace partials hold every output box's partial");
        }
        let word_bytes = size_of::<u32>() as u64;
        if !workspace
            .arrivals
            .offset_start
            .unwrap_or(0)
            .is_multiple_of(word_bytes)
        {
            return Breakable::broken("workspace arrival counters start on a 4-byte boundary");
        }
        let required_arrivals_bytes = (counters as u64).saturating_mul(word_bytes);
        if workspace.arrivals.size_in_used() < required_arrivals_bytes {
            return Breakable::broken("workspace arrival counters hold every output box's counter");
        }
        let strides = row_major_contiguous_strides(&slots_shape);
        let slots_binding = TensorBinding {
            handle: workspace.partials.clone().binding(),
            strides,
            shape: slots_shape,
            tiling: Tiling::UNTILED,
        };
        Ok(MatmulLastArrivalBinding {
            slots: launcher
                .arg(slots_binding, sum)
                .dimensions(&dimensions)
                .vectorize(widths.out)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)?,
            arrivals: ArrivalCounters::new(workspace.arrivals.clone(), counters),
        })
    }

    pub fn planned_reads<Out>(
        tensors: &MatmulTensors<Out>,
        planned: Option<MatmulBlocks>,
    ) -> [StoredRead; 2] {
        [
            (&tensors.lhs, MatmulOperand::Lhs),
            (&tensors.rhs, MatmulOperand::Rhs),
        ]
        .map(|(operand, input)| {
            match (
                operand.read(),
                planned.and_then(|space| space.packings.get(input)),
            ) {
                (StoredRead::Blocks(_), Some(packing)) => StoredRead::Blocks(packing.operand),
                (read, _) => read,
            }
        })
    }
}

#[cfg(test)]
impl MatmulBinder {
    /// Test-only binding helper that validates operand and output binding using an overridden
    /// launch [`Grid`] (allowing GPU-prepared plans to bind against a CPU test client).
    pub(crate) fn bind_buffer_prepared_with_grid(
        tensors: &MatmulTensors,
        prepared: &PreparedLaunch,
        grid: &cubek_std::routine::Grid,
    ) -> Result<(), Decline> {
        let (meta, widths) = extract_contract_meta(prepared)?;
        if !tensors.is_read_for(meta.rows_kind) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let launcher = grid.launcher(tensors.client(), || {
            (
                prepared.blueprint().partitioning().clone(),
                prepared.concrete_space().clone(),
            )
        })?;
        let (_lhs, _rhs) = bind_inputs_prepared(tensors, &launcher, prepared, meta, widths)?;
        match is_float_pair(tensors) {
            true => {
                bind_out_buffer_float(tensors, &launcher, widths.out, prepared.masks_out(), meta)?;
            }
            false => {
                bind_out_buffer_packed(tensors, &launcher, widths.out)?;
            }
        }
        Ok(())
    }
}

fn build_restated_unbound(
    launcher: &Launcher,
    dims: &[(Dimension, usize, usize)],
    width: usize,
) -> Result<Unbound, Decline> {
    let geometry: Vec<(usize, usize)> = dims
        .iter()
        .map(|&(_, extent, stride)| (extent, stride))
        .collect();
    let dimensions: Vec<Dimension> = dims.iter().map(|&(dimension, _, _)| dimension).collect();
    launcher
        .unbound(&Geometry::new(&geometry))
        .dimensions(&dimensions)
        .vectorize(width)
        .build_spec()
        .or_broken(ADMITTED_PLAN_RUNS)
}

fn extract_contract_meta(
    prepared: &PreparedLaunch,
) -> Result<(&ContractBindMeta, MatmulOperands<usize>), Decline> {
    let Some(meta) = prepared.contract_meta() else {
        return Breakable::broken(CONTRACT_META_REQUIRED);
    };
    let Some([lhs, rhs, out]) = prepared.operand_widths() else {
        return Breakable::broken(CONTRACT_META_REQUIRED);
    };
    Ok((meta, MatmulOperands { lhs, rhs, out }))
}

fn is_float_pair<Out>(tensors: &MatmulTensors<Out>) -> bool {
    matches!(
        (tensors.lhs.read(), tensors.rhs.read()),
        (StoredRead::Float, StoredRead::Float)
    )
}

fn check_masked_where_overhanging(meta: &ContractBindMeta, out: &TileSpec) -> Result<(), Decline> {
    let ok = meta.rows_kind == MatmulRowsKind::Whole || !out.is_checked() || meta.overhangs_output;
    match ok {
        true => Ok(()),
        false => Breakable::broken(MASKED_ONLY_WHERE_OVERHANGING),
    }
}

fn bind_inputs_prepared<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    prepared: &PreparedLaunch,
    meta: &ContractBindMeta,
    widths: MatmulOperands<usize>,
) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
    match (is_float_pair(tensors), meta.fill_engine) {
        (true, CopyEngine::Tma) => {
            let Some(stage) = &meta.stage else {
                return Breakable::broken(STAGE_META_REQUIRED);
            };
            tma::tma_operands(tensors, stage, prepared.blueprint().storage(), meta.orders)
        }
        (true, _) => bind_operands_float(
            tensors,
            launcher,
            tensors.lhs.values(),
            tensors.rhs.values(),
            meta,
            widths,
        ),
        (false, CopyEngine::Tma) => {
            let Some(stage) = &meta.stage else {
                return Breakable::broken(STAGE_META_REQUIRED);
            };
            tma::tma_packed_operands(
                tensors,
                launcher,
                stage,
                prepared.blueprint().storage(),
                meta.orders,
                widths,
                meta.tma_block_scales,
                meta.planned_space,
            )
        }
        (false, _) => bind_packed_inputs_raw(tensors, launcher, meta, widths),
    }
}

fn bind_region_inputs_prepared(
    tensors: &MatmulTensors<MatmulRegionOutput>,
    prepared: &PreparedLaunch,
) -> Result<(Launcher, TileTensorLaunch, TileTensorLaunch, usize), Decline> {
    let (meta, widths) = extract_contract_meta(prepared)?;
    if !prepared.supports_region_handoff() {
        return Breakable::broken(REGION_NOT_STORED_IN_BOX);
    }
    if meta.roles != tensors.out.roles {
        return Breakable::broken(REGION_PREPARED_FOR_OTHER_ROLES);
    }
    let launcher = prepared.launcher(tensors.client())?;
    let (lhs, rhs) = match meta.fill_engine {
        CopyEngine::Tma => {
            let Some(stage) = &meta.stage else {
                return Breakable::broken(STAGE_META_REQUIRED);
            };
            tma::tma_packed_operands(
                tensors,
                &launcher,
                stage,
                prepared.blueprint().storage(),
                meta.orders,
                widths,
                meta.tma_block_scales,
                meta.planned_space,
            )?
        }
        CopyEngine::Units | CopyEngine::AsyncCopy | CopyEngine::LoadMatrix => {
            let (lhs, rhs) = bind_packed_inputs_raw(tensors, &launcher, meta, widths)?;
            let rhs = match meta.streaming_rhs {
                true => rhs.with_streaming(true),
                false => rhs,
            };
            (lhs, rhs)
        }
    };
    Ok((launcher, lhs, rhs, widths.out))
}

fn bind_region_half_bound(
    launcher: &Launcher,
    half: &PlainTensor,
    blks: &MatmulBlocks,
    width: usize,
) -> Result<Bound, Decline> {
    let (half, half_dimensions) = half.restated(blks, M, N, &[]);
    launcher
        .arg(half.binding().clone(), half.elem())
        .dimensions(&half_dimensions)
        .vectorize(width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)
}

fn bind_out_buffer_float(
    tensors: &MatmulTensors,
    launcher: &Launcher,
    out_width: usize,
    masks: bool,
    meta: &ContractBindMeta,
) -> Result<Bound, Decline> {
    let batches = batches_of(tensors, MatmulOperand::Out, batch_dimensions(tensors));
    let out = launcher
        .arg(
            tensors.out.plain().binding().clone(),
            tensors.out.plain().elem(),
        )
        .dimensions(&[M, N])
        .batches(&batches)
        .vectorize(out_width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    let out = match masks && !out.spec().is_checked() {
        true => masked_rows(out).or_broken(ADMITTED_PLAN_RUNS)?,
        false => out,
    };
    let out = output_through_table(tensors, out)?;
    if !masks {
        check_masked_where_overhanging(meta, out.spec())?;
    }
    Ok(out)
}

fn masked_rows(out: Bound) -> Result<Bound, Decline> {
    let masked: Vec<_> = (out.spec().dimensions().iter())
        .map(|&dimension| (dimension == M).then_some(Boundary::Zero))
        .collect();
    out.with_boundaries(&masked)
}

fn bind_out_buffer_packed(
    tensors: &MatmulTensors,
    launcher: &Launcher,
    out_width: usize,
) -> Result<Bound, Decline> {
    let blks = blocks_of(
        tensors,
        MatmulOperand::Out,
        tensors.out.plain(),
        blocks(tensors),
    );
    let batches = batches_of(tensors, MatmulOperand::Out, table_batches(tensors));
    let (out, out_dimensions) = tensors.out.plain().restated(&blks, M, N, &batches);
    let out = launcher
        .arg(out.binding().clone(), out.elem())
        .dimensions(&out_dimensions)
        .batches(&batches)
        .vectorize(out_width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    output_through_table(tensors, out)
}

fn bind_packed_inputs_raw<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    meta: &ContractBindMeta,
    widths: MatmulOperands<usize>,
) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
    let blks = blocks(tensors);
    let problem = tensors.problem();
    problem
        .check_outer_scales()
        .or_broken(OUTER_SCALES_CHECKED)?;
    let values = |operand: MatmulOperand,
                  tensor: &PlainTensor,
                  [rows, columns]: [Dimension; 2],
                  width: usize| {
        let batches = batches_of(tensors, operand, table_batches(tensors));
        let (tensor, dimensions) =
            restated_input(tensors, operand, tensor, blks, [rows, columns], &batches);
        let lines = match meta.lines.get(operand) {
            MatmulLines::Words => FloatLines::Words,
            MatmulLines::AsStored | MatmulLines::WordsAlongK | MatmulLines::WholeWords => {
                FloatLines::Elements
            }
        };
        float_arg(launcher, &tensor, &dimensions, lines)
            .batches(&batches)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)
            .map(Bound::arg)
    };
    let blocks = |which: MatmulOperand, operand: &StoredTensor, planned, width: usize| {
        let scales = meta.block_scales.get(which);
        let outer = problem.outer_scale(which, meta.outer_scale);
        let paged = match placement(tensors, which) {
            // Each row its own page, so the table picks a row where it lies.
            Some(TablePlacement::RowPages { .. }) => Some(
                operand
                    .clone()
                    .batched(operand.matrix_extent(M), TablePlacement::page_group())?,
            ),
            _ => None,
        };
        let operand = paged.as_ref().unwrap_or(operand);
        match meta.lines.get(which) {
            MatmulLines::WordsAlongK => operand.bind_along_k(launcher, planned, width, outer),
            MatmulLines::WholeWords => operand.bind_whole_words(launcher, planned, width, outer),
            MatmulLines::AsStored | MatmulLines::Words => {
                operand.bind(launcher, planned, width, scales, outer)
            }
        }
    };
    let bind = |which: MatmulOperand,
                operand: &StoredTensor,
                read: StoredRead,
                dimensions: [Dimension; 2],
                width: usize| match read {
        StoredRead::Float => values(which, operand.values(), dimensions, width),
        StoredRead::ScalesAlong(_) => operand.bind_scales_along(
            launcher,
            &blocks_of(tensors, which, operand.values(), blks),
            page_of(tensors, which),
            values(which, operand.values(), dimensions, width)?,
        ),
        StoredRead::Blocks(planned) => blocks(which, operand, planned, width),
    };
    let [lhs_read, rhs_read] = MatmulBinder::planned_reads(tensors, meta.planned_space);
    let lhs = bind(
        MatmulOperand::Lhs,
        &tensors.lhs,
        lhs_read,
        [M, K],
        widths.lhs,
    )?;
    let rhs = bind(
        MatmulOperand::Rhs,
        &tensors.rhs,
        rhs_read,
        [K, N],
        widths.rhs,
    )?;
    let lhs = read_through_table(tensors, MatmulOperand::Lhs, lhs)?;
    let rhs = read_through_table(tensors, MatmulOperand::Rhs, rhs)?;
    Ok((lhs, rhs))
}

fn bind_operands_float<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    meta: &ContractBindMeta,
    widths: MatmulOperands<usize>,
) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
    let batch_dims = batch_dimensions(tensors);
    let lhs_batches = batches_of(tensors, MatmulOperand::Lhs, batch_dims.clone());
    let decoded = meta.decoded_stage;
    let orders = meta.orders;
    let stack_dimensions = tensors
        .table
        .as_ref()
        .and_then(|table| table.index().dimension())
        .map(|(stacked, _)| [stacked, K, N]);
    let rhs_lines = FloatLines::new(meta.lines.rhs, rhs.elem(), decoded);
    let rhs = match meta.lines.rhs {
        MatmulLines::WordsAlongK => &rhs.transposed().across_runs(WHOLE_K, widths.rhs),
        MatmulLines::AsStored | MatmulLines::Words | MatmulLines::WholeWords => rhs,
    };
    let rhs_source = match &stack_dimensions {
        Some(dimensions) => float_arg(launcher, rhs, dimensions, rhs_lines),
        None => float_arg(launcher, rhs, &[K, N], rhs_lines).batches(&batch_dims),
    };
    let lhs_lines = FloatLines::new(meta.lines.lhs, lhs.elem(), decoded);
    let lhs = match placement(tensors, MatmulOperand::Lhs) {
        Some(TablePlacement::RowPages { rows }) => {
            pool_of_rows_arg(launcher, lhs, rows, lhs_lines, widths.lhs)?
        }
        _ => orders
            .lhs
            .applied(float_arg(launcher, lhs, &[M, K], lhs_lines).batches(&lhs_batches))
            .vectorize(widths.lhs)
            .build()?
            .arg(),
    };
    let rhs = orders
        .rhs
        .applied(rhs_source)
        .vectorize(widths.rhs)
        .build()?;
    let lhs = read_through_table(tensors, MatmulOperand::Lhs, lhs)?;
    let rhs = read_through_table(tensors, MatmulOperand::Rhs, rhs.arg())?;
    Ok((lhs, rhs))
}

fn pool_of_rows_arg(
    launcher: &Launcher,
    lhs: &PlainTensor,
    rows: Dimension,
    lines: FloatLines,
    width: usize,
) -> Result<TileTensorLaunch, Decline> {
    let dimensions = [TablePlacement::page_group(), rows, K];
    Ok(float_arg(launcher, &lhs.pool_of_rows(), &dimensions, lines)
        .vectorize(width)
        .build()?
        .arg())
}

/// The blocks of a `K` no scale splits.
const WHOLE_K: usize = 1;

/// What the lines a float operand is bound in hold.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FloatLines {
    /// Its elements.
    Elements,
    /// The words its elements lie in, which the kernel decodes them out of.
    Words,
}

impl FloatLines {
    /// The lines `stated` asks of an operand of `element` whose stage holds `decoded`.
    fn new(stated: MatmulLines, element: ElemType, decoded: Option<ElemType>) -> Self {
        let converted = decoded.is_some_and(|decoded| decoded != element);
        match (stated, converted) {
            (MatmulLines::AsStored, false) => Self::Elements,
            _ => Self::Words,
        }
    }
}

fn float_arg<'a>(
    launcher: &'a Launcher,
    tensor: &PlainTensor,
    dimensions: &'a [Dimension],
    lines: FloatLines,
) -> Arg<'a, Labelled> {
    match (tensor.elem(), lines) {
        (ElemType::Float(kind), FloatLines::Words) => launcher
            .arg(tensor.binding().clone(), ElemType::UInt(UIntKind::U32))
            .dimensions(dimensions)
            .packed(kind),
        _ => launcher
            .arg(tensor.binding().clone(), tensor.elem())
            .dimensions(dimensions),
    }
}

fn read_through_table<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    bound: TileTensorLaunch,
) -> Result<TileTensorLaunch, Decline> {
    match table_placing(tensors, operand) {
        Some((table, indexing)) => bound
            .indexed_covering(table, indexing)
            .or_broken(ADMITTED_PLAN_RUNS),
        None => Ok(bound),
    }
}

fn output_through_table<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    out: Bound,
) -> Result<Bound, Decline> {
    match table_placing(tensors, MatmulOperand::Out) {
        Some((table, indexing)) => out.indexed(table, indexing).or_broken(ADMITTED_PLAN_RUNS),
        None => Ok(out),
    }
}

fn table_placing<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<(TileTensorLaunch, Indexing)> {
    let table = tensors.table.as_ref()?;
    let placement = placement(tensors, operand)?;
    let tensor = table.buffer(placement.buffer());
    let launch = TileTensorLaunch::new(
        tensor.binding().clone().into_tensor_arg(),
        tensor.elem(),
        1,
        TileSpec::direct(&placement.keys(table_batches(tensors))),
    );
    Some((launch, placement.indexing()))
}

fn placement<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<TablePlacement> {
    *tensors.problem().placements().get_ref(operand)
}

fn batches_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    batches: Vec<Dimension>,
) -> Vec<Dimension> {
    match placement(tensors, operand) {
        Some(TablePlacement::RowRuns { .. } | TablePlacement::RowPages { .. }) => Vec::new(),
        Some(TablePlacement::SlabPerEntry | TablePlacement::RunsOfK) | None => batches,
    }
}

fn restated_input<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    tensor: &PlainTensor,
    blks: MatmulBlocks,
    [rows, columns]: [Dimension; 2],
    batches: &[Dimension],
) -> (PlainTensor, Vec<Dimension>) {
    match placement(tensors, operand) {
        Some(TablePlacement::RowPages { .. }) => {
            tensor.restated_pool(&blks, [rows, columns], TablePlacement::page_group())
        }
        _ => tensor.restated(
            &blocks_of(tensors, operand, tensor, blks),
            rows,
            columns,
            batches,
        ),
    }
}

/// The dimension the pages of a pool of one-row pages lie along, none for an operand read
/// otherwise.
fn page_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<Dimension> {
    match placement(tensors, operand) {
        Some(TablePlacement::RowPages { .. }) => Some(TablePlacement::page_group()),
        _ => None,
    }
}

/// `blks` over the rows `tensor` stores, where a table places groups of them.
fn blocks_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    tensor: &PlainTensor,
    blks: MatmulBlocks,
) -> MatmulBlocks {
    match placement(tensors, operand) {
        Some(TablePlacement::RowRuns { .. } | TablePlacement::RowPages { .. }) => MatmulBlocks {
            m: tensor.shape()[0],
            ..blks
        },
        _ => blks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        HypercubeLastArrivalMatmulRoutineSettings, MatmulWorkspace, MatmulWorkspaceBytes,
        MatmulWorkspaceCapacity, UnitRegistersMatmulRoutineSettings,
    };
    use cubecl::ir::FloatKind;
    use cubecl::std::tensor::TensorHandle;
    use cubek_compose::WorkspacePolicy;
    use cubek_microkernel::matmul::MatmulRowsKind;
    use cubek_std::Hardware;
    use cubek_std::sink::SinkContract;
    use cubek_test_utils::client;

    fn zeros(shape: &[usize]) -> StoredTensor {
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            ElemType::Float(FloatKind::F32),
        )))
    }

    #[test]
    fn bind_sink_binds_float_sink_operands() {
        let client = client();
        let hw = Hardware::from_client(&client);
        let sink = MatmulTensors::sink(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float sink tensors");
        let contract = SinkContract {
            requires_uniform_control_flow: true,
            requires_whole_planes: false,
            ..SinkContract::default()
        };
        let prepared = PreparedLaunch::prepare_composable_with_contract(
            &hw,
            &sink.problem(),
            &UnitRegistersMatmulRoutineSettings::DEFAULT.scope_settings(),
            WorkspacePolicy::Absent,
            Some(&contract),
        )
        .expect("unit registers prepares small sink");

        let binding = MatmulBinder::bind_sink_prepared(&sink, &prepared);

        assert!(binding.is_ok());
    }

    #[test]
    fn bind_last_arrival_declines_without_workspace() {
        let client = client();
        let hw = Hardware::from_client(&client);
        let tensors = MatmulTensors::new(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float tensors");
        let prepared = PreparedLaunch::prepare_composable(
            &hw,
            &tensors.problem(),
            &UnitRegistersMatmulRoutineSettings::DEFAULT.scope_settings(),
        )
        .expect("unit registers prepares small product");
        let binding = MatmulBinder::bind_buffer_prepared(&tensors, &prepared)
            .expect("buffer operands bind cleanly");

        let err =
            MatmulBinder::bind_last_arrival_prepared(&tensors, &prepared, &binding.launcher).err();

        assert!(matches!(err, Some(Decline::Broken { .. })));
    }

    fn prepare_last_arrival_for_bind(
        tensors: &MatmulTensors,
    ) -> Option<(PreparedLaunch, MatmulWorkspaceBytes)> {
        use cubecl::features::MmaConfig;
        use cubek_std::devices;

        let f16 = ElemType::Float(FloatKind::F16);
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let problem = tensors
            .problem()
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT.scope_settings();
        let prepared = PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &problem,
            &settings,
            WorkspacePolicy::Unbounded,
        )
        .ok()?;
        let layout = prepared.workspace_layout()?;
        Some((
            prepared,
            MatmulWorkspaceBytes {
                partials_bytes: layout.partials_bytes as u64,
                arrivals_bytes: layout.arrivals_bytes as u64,
            },
        ))
    }

    fn client_launcher(client: &cubecl::client::Client) -> Launcher {
        let hw = Hardware::from_client(client);
        let tensors = MatmulTensors::new(
            client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float tensors");
        let prepared = PreparedLaunch::prepare_composable(
            &hw,
            &tensors.problem(),
            &UnitRegistersMatmulRoutineSettings::DEFAULT.scope_settings(),
        )
        .expect("unit registers prepares small product");
        prepared.launcher(client).expect("grid launcher builds")
    }

    fn zeros_f16(shape: &[usize]) -> StoredTensor {
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            ElemType::Float(FloatKind::F16),
        )))
    }

    fn bind_last_arrival_with_arrivals(
        make_arrivals: impl FnOnce(&cubecl::client::Client, u64) -> cubecl::server::Handle,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        let client = client();
        let probe = MatmulTensors::new(
            &client,
            zeros_f16(&[64, 128]),
            zeros_f16(&[128, 64]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense f16 tensors");
        let (prepared, required) =
            prepare_last_arrival_for_bind(&probe).expect("last-arrival prepares f16 product");
        let tensors = probe.with_workspace(MatmulWorkspace {
            partials: client.empty(required.partials_bytes as usize),
            arrivals: make_arrivals(&client, required.arrivals_bytes),
        });
        let launcher = client_launcher(&client);
        MatmulBinder::bind_last_arrival_prepared(&tensors, &prepared, &launcher)
    }

    #[test]
    fn bind_last_arrival_declines_broken_when_arrivals_too_short() {
        let err = bind_last_arrival_with_arrivals(|client, _| client.empty(0)).err();

        assert!(
            matches!(
                err,
                Some(Decline::Broken {
                    condition: "workspace arrival counters hold every output box's counter",
                    ..
                })
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn bind_last_arrival_declines_broken_when_arrivals_misaligned() {
        let err = bind_last_arrival_with_arrivals(|client, arrivals_bytes| {
            client
                .empty((arrivals_bytes as usize).max(1024))
                .offset_start(2)
        })
        .err();

        assert!(
            matches!(
                err,
                Some(Decline::Broken {
                    condition: "workspace arrival counters start on a 4-byte boundary",
                    ..
                })
            ),
            "got {err:?}"
        );
    }
}
